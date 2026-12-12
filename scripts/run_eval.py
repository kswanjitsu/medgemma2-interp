"""Run one model on step 1 tasks. Safe to stop and rerun: finished items are skipped.

python scripts/run_eval.py --model medgemma --n 5 --tag smoke
"""
import argparse
import json
import time

from mgi.paths import RESULTS, setup

setup()
import torch

from mgi.models import load
from mgi.tasks import TASKS, grade, load_items


@torch.inference_mode()
def generate(model, tok, prompts, max_new_tokens, thinking):
    chats = [[{"role": "user", "content": p}] for p in prompts]
    text = tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: enc[k].to(model.get_input_embeddings().weight.device if model.get_input_embeddings().weight.device.type != "meta" else "cuda:0")
           for k in ("input_ids", "attention_mask")}
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, top_p=None, top_k=None, temperature=None)
    new = out[:, enc["input_ids"].shape[1]:]
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos if isinstance(eos, list) else [eos], device=new.device)
    done = torch.isin(new, eos).any(1).tolist()
    return list(zip(tok.batch_decode(new, skip_special_tokens=True), done))


def generate_safe(model, tok, prompts, max_new_tokens, thinking):
    """Same as generate, but if the card runs out of memory it redoes the batch in two halves."""
    try:
        return generate(model, tok, prompts, max_new_tokens, thinking)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(prompts) // 2
    print(f"out of memory at batch {len(prompts)}, splitting it in two", flush=True)
    return [x for part in (prompts[:half], prompts[half:]) for x in generate_safe(model, tok, part, max_new_tokens, thinking)]


def run_items(model, tok, items, path, a, label, grader=grade):
    """Answer the items and append each result to path. The caller drops items that are already done."""
    items = sorted(items, key=lambda x: len(x["prompt"]))  # similar lengths together, less padding
    start = time.time()
    with path.open("a", encoding="utf-8") as f:
        for i in range(0, len(items), a.batch):
            chunk = items[i:i + a.batch]
            for item, (text, finished) in zip(chunk, generate_safe(model, tok, [x["prompt"] for x in chunk], a.max_new_tokens, a.thinking)):
                ok, status = grader(item, text)
                f.write(json.dumps({"id": item["id"], "cluster": item["cluster"], "correct": ok, "status": status,
                                    "finished": finished, "output": text}) + "\n")
            f.flush()
            n = i + len(chunk)
            print(f"{label}: {n}/{len(items)}, {(time.time() - start) / n:.1f} s per item", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--gpu", help="override the card, for example 3090")
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--tag", default="step1")
    a = p.parse_args()

    out_dir = RESULTS / a.tag / a.model
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {"n": a.n, "batch": a.batch, "max_new_tokens": a.max_new_tokens, "thinking": a.thinking}
    cfg = out_dir / "settings.json"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise SystemExit(f"{out_dir} was made with different settings. Use a new --tag.")
    cfg.write_text(json.dumps(settings))

    model, tok = load(a.model, a.gpu)
    print(f"{a.model} revision {getattr(model.config, '_commit_hash', None)}", flush=True)
    for task in a.tasks:
        path = out_dir / f"{task}.jsonl"
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
        items = [x for x in load_items(task, a.n) if x["id"] not in done]
        run_items(model, tok, items, path, a, f"{a.model} {task}")


if __name__ == "__main__":
    main()
