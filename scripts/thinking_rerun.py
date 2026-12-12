"""OSF update 8, part 1: does the MedCalc result hold with thinking on and the model card's sampling?

inputs  copy what a run needs into data/update8: the 300 step 1 question ids and both models' saved H1 formulas
run     one model answers the same 300 questions, in batches, each question with its own fixed seed:
          plain          both models (H5)
          with_gemma     Gemma only, Gemma's saved formula in front (H6)
          with_medgemma  Gemma only, MedGemma's saved formula in front (H6)
          greedy         both models, first 20 plain questions, greedy decoding, 8,192 tokens (exploratory)
report  scores, H5 and H6 with 95% intervals, and the descriptive and exploratory tables

job_update8.sh runs it on Hugging Face Jobs, run_update8.ps1 on this PC. Stop and rerun any time: finished items are skipped.

Which card does what is fixed: a model's questions keep the step 1 order, part i of n takes every nth question
starting at the ith, and batches are consecutive groups from that list. Seeds belong to questions, not to batches.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import mgi.paths
from mgi.paths import RESULTS, ROOT

if os.environ.get("MGI_HF_HOME"):  # a rented Linux machine has no D drive: this names where models and datasets go there
    os.environ["HF_HOME"] = os.environ["MGI_HF_HOME"]
    mgi.paths.setup = lambda: None  # formula_check calls it on import
mgi.paths.setup()
import formula_check as fc
from mgi.stats import paired_gap
from mgi.tasks import grade, medcalc_items

MODELS = ("gemma", "medgemma")
REVISIONS = {"gemma": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "medgemma": "394ee9f08c07a240872abc64a7b63e0bb8cbc13b"}
MEDCALC = ("nsk7153/MedCalc-Bench-Verified", "58fc3de568bfc53a68f32327e58f60dc6eaa17f8")
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}  # the model card's settings
GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
MAX_NEW, MAX_GREEDY, N_GREEDY = 16384, 8192, 20
WITHIN = (2048, 4096, 8192)
OPEN, CLOSE = "<|channel>", "<channel|>"  # the chat template wraps thinking in these
INPUTS = ROOT / "data" / "update8"
OUT = RESULTS / "update8"


def seed_of(item_id):
    """The MedCalc row number. The same for both models and every run."""
    return int(item_id.split("-")[1])


def split_answer(raw):
    """(thinking, answer) from text decoded with special tokens kept. Thinking that never closes leaves no answer."""
    if CLOSE in raw:
        thinking, answer = raw.rsplit(CLOSE, 1)
        return thinking.replace(OPEN, "").replace(CLOSE, "").removeprefix("thought\n").strip(), answer.strip()
    if OPEN in raw:
        return raw.replace(OPEN, "").removeprefix("thought\n").strip(), ""
    return "", raw.strip()


def is_loop(text, finished):
    """Toksöz and Işık (arXiv 2612.12130): cut off, and the last 100 characters appear at least 4 times in the last 4,000."""
    return not finished and len(text) >= 100 and text[-4000:].count(text[-100:]) >= 4


def score(item, raw, finished, tokens):
    """One result row. A cut off answer is wrong whatever it says."""
    thinking, answer = split_answer(raw)
    ok, status = grade(item, answer)
    if not finished:
        ok, status = False, "cut_off"
    return {"id": item["id"], "cluster": item["cluster"], "seed": seed_of(item["id"]), "correct": ok, "status": status,
            "finished": finished, "tokens": tokens, "loop": is_loop(raw, finished), "thinking": thinking, "output": answer}


def check_config(model):
    """The sampling settings must match the model's own generation_config.json."""
    got = {k: getattr(model.generation_config, k, None) for k in SAMPLING}
    if got != SAMPLING:
        raise SystemExit(f"generation_config.json has {got}, expected {SAMPLING}.")
    return got


def load_model(key, gpu, index=0):
    """Like mgi.models.load, but at a fixed revision, and the embedding table always stays in RAM,
    which leaves the card's memory for long answers."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    from mgi.models import find_gpus, place_single
    from mgi.paths import load_yaml

    repo = load_yaml("models.yaml")[key]["repo"]
    cards = find_gpus(gpu)
    if len(cards) <= index:
        raise SystemExit(f"No GPU number {index} matching '{gpu}'.")
    model = AutoModelForMultimodalLM.from_pretrained(repo, revision=REVISIONS[key], dtype=torch.bfloat16)
    return place_single(model, f"cuda:{cards[index]}"), AutoTokenizer.from_pretrained(repo, revision=REVISIONS[key], padding_side="left")


def sampler(seeds, device):
    """The card's sampling, with one random stream per row so an answer's draws do not depend on the rest of its batch.
    It filters the scores the way generate() does (temperature, then top-k, then top-p), draws one token per row,
    and hands generate() scores that leave only that token."""
    import torch
    from transformers import LogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    class Seeded(LogitsProcessor):
        gens = [torch.Generator(device).manual_seed(s) for s in seeds]
        warp = [TemperatureLogitsWarper(SAMPLING["temperature"]), TopKLogitsWarper(SAMPLING["top_k"]), TopPLogitsWarper(SAMPLING["top_p"])]

        def __call__(self, ids, scores):
            for w in self.warp:
                scores = w(ids, scores)
            probs = scores.float().softmax(-1)
            pick = torch.stack([torch.multinomial(p, 1, generator=g) for p, g in zip(probs, self.gens)])
            return torch.full_like(scores, float("-inf")).scatter(1, pick, 0.0)

    return Seeded()


def answer_batch(model, tok, prompts, seeds, greedy):
    """(raw text with special tokens, finished, new tokens) for each prompt."""
    import torch
    from transformers import LogitsProcessorList

    chats = [[{"role": "user", "content": p}] for p in prompts]
    text = tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.lm_head.weight.device)
    extra = {} if greedy else {"logits_processor": LogitsProcessorList([sampler(seeds, enc["input_ids"].device)])}
    with torch.inference_mode():
        out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                             max_new_tokens=MAX_GREEDY if greedy else MAX_NEW, **GREEDY, **extra)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    rows = []
    for new in out[:, enc["input_ids"].shape[1]:].tolist():
        stop = next((i for i, t in enumerate(new) if t in eos), None)
        new = new if stop is None else new[:stop]
        rows.append((tok.decode(new, skip_special_tokens=False), stop is not None, len(new)))
    return rows


def answer_safe(model, tok, prompts, seeds, greedy, splits):
    """Same as answer_batch, but a batch that runs out of memory is redone in two halves with the same seeds.
    Every time that happens the batch size is added to `splits`."""
    import torch

    try:
        return answer_batch(model, tok, prompts, seeds, greedy)
    except torch.cuda.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()
    h = len(prompts) // 2
    splits.append(len(prompts))
    print(f"out of memory at batch {len(prompts)}, splitting it in two", flush=True)
    return answer_safe(model, tok, prompts[:h], seeds[:h], greedy, splits) + answer_safe(model, tok, prompts[h:], seeds[h:], greedy, splits)


def medcalc():
    from datasets import load_dataset

    d = load_dataset(MEDCALC[0], revision=MEDCALC[1])
    return list(d["test"]), list(d["one_shot"])


def make_inputs():
    """Run once on this PC. Only ids and formulas are copied, no answers."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    (INPUTS / "ids.json").write_text(json.dumps(sorted(fc.step1("gemma"), key=seed_of)), encoding="utf-8")
    for m in MODELS:
        rows = fc.read(fc.OUT / f"{m}_recall.jsonl")
        said = {k: v["output"] for k, v in sorted(rows.items(), key=lambda x: int(x[0]))}
        (INPUTS / f"{m}_formulas.json").write_text(json.dumps(said, indent=1), encoding="utf-8")
    print("Wrote", INPUTS)


def jobs(model_name, out):
    """(file, items, greedy) for each run this model does. Formulas are the ones saved for H1."""
    ids, (test, shots) = set(json.loads((INPUTS / "ids.json").read_text(encoding="utf-8"))), medcalc()
    plain = medcalc_items(test, shots, len(ids), "direct")
    if {x["id"] for x in plain} != ids:
        raise SystemExit("These are not the same questions as step 1.")
    todo = [(out / f"{model_name}_plain.jsonl", plain, False)]
    if model_name == "gemma":
        for source in MODELS:
            said = json.loads((INPUTS / f"{source}_formulas.json").read_text(encoding="utf-8"))
            todo.append((out / f"gemma_with_{source}.jsonl", fc.apply_items(test, shots, said, ids), False))
    return todo + [(out / f"{model_name}_greedy.jsonl", plain[:N_GREEDY], True)]


def machine(device):
    """What ran this, for the record."""
    import torch
    import transformers

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True)
        driver = smi.stdout.split("\n")[0].strip()
    except OSError:
        driver = None
    return {"gpu": torch.cuda.get_device_name(device), "driver": driver, "image": os.environ.get("MGI_IMAGE"),
            "flavor": os.environ.get("MGI_FLAVOR"), "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "python": sys.version.split()[0], "system": platform.platform()}


def run(a):
    import torch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = jobs(a.model, out)
    model, tok = load_model(a.model, a.gpu, a.gpu_index)
    device = model.lm_head.weight.device
    part, parts = a.part
    mark = f".{part}of{parts}" if parts > 1 else ""
    settings = {"generation_config": check_config(model), "eos_token_id": model.generation_config.eos_token_id,
                "revision": REVISIONS[a.model], "medcalc": MEDCALC[1], "max_new_tokens": MAX_NEW, "max_new_tokens_greedy": MAX_GREEDY,
                "thinking": True, "batch": a.batch, "part": f"{part}/{parts}", "limit": a.limit, "pad": a.pad, **machine(device)}
    cfg, log = out / f"{a.model}_settings{mark}.json", out / f"{a.model}_batches{mark}.txt"
    if cfg.exists() and json.loads(cfg.read_text()) != settings:
        raise SystemExit(f"{out} was made with different settings. Use another --out.")
    cfg.write_text(json.dumps(settings, indent=1))
    print(a.model, json.dumps(settings), flush=True)

    def mirror(*paths):  # a bucket is safest with whole file copies
        if a.mirror:
            Path(a.mirror).mkdir(parents=True, exist_ok=True)
            for p in paths:
                shutil.copyfile(p, Path(a.mirror) / p.name)

    mirror(cfg)
    for path, items, greedy in todo:
        path = path.with_suffix(f"{mark}.jsonl")  # each part writes its own file
        done = fc.read(path)
        items = [x for x in items[:a.limit][part::parts] if x["id"] not in done]
        for i in range(0, len(items), a.batch):
            chunk, start, splits = items[i:i + a.batch], time.time(), []
            fill = (chunk * a.batch)[:a.batch] if a.pad else chunk  # dry run: repeats fill the batch so memory is tested at full size
            torch.cuda.reset_peak_memory_stats(device)  # so peak_gb is this batch's own peak
            got = answer_safe(model, tok, [x["prompt"] for x in fill], [seed_of(x["id"]) for x in fill], greedy, splits)
            rows = [score(x, *g) for x, g in zip(chunk, got)]
            secs, steps = time.time() - start, max(g[2] for g in got)
            note = {"run": path.stem, "ids": [r["id"] for r in rows], "rows": len(fill), "tokens": [r["tokens"] for r in rows], "steps": steps,
                    "seconds": round(secs), "steps_per_second": round(steps / secs, 2),
                    "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 1), "out_of_memory_splits": splits}
            with path.open("a", encoding="utf-8") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(note) + "\n")
            mirror(path, log)
            print(f"{i + len(chunk)}/{len(items)} {json.dumps(note)}", flush=True)


def line(name, rows):
    r = list(rows.values())
    return (f"{name:<28}{len(r):>5}{100 * np.mean([x['correct'] for x in r]):>9.1f}{sum(not x['finished'] for x in r):>11}"
            f"{sum(x['finished'] and x['status'] != 'ok' for x in r):>12}{sum(x['loop'] for x in r):>7}{np.median([x['tokens'] for x in r]):>15.0f}")


def gap(label, lo, hi):
    """Accuracy of hi minus lo on the same questions, 95% interval from resampling calculators."""
    ids = sorted(lo)
    if set(hi) != set(ids):
        raise SystemExit(f"{label}: the two runs do not hold the same questions.")
    g, a, b = paired_gap([lo[i]["correct"] for i in ids], [hi[i]["correct"] for i in ids], [lo[i]["cluster"] for i in ids], level=0.95)
    return f"{label:<52}{g:>+6.1f}   [{a:+.1f}, {b:+.1f}]"


def report(a):
    out = Path(a.out)
    if "dry_run" in out.parts:
        raise SystemExit("Dry run output is kept but never scored.")
    runs = {}
    for p in sorted(out.glob("*.jsonl")):  # this folder only, never a folder inside it. A run split over cards comes back together here
        runs.setdefault(p.name.split(".")[0], {}).update(fc.read(p))
    names = ["gemma_plain", "medgemma_plain", "gemma_with_gemma", "gemma_with_medgemma"]
    want = len(json.loads((INPUTS / "ids.json").read_text(encoding="utf-8")))
    short = [k for k in names if len(runs.get(k, {})) != want] + [k for k in ("gemma_greedy", "medgemma_greedy") if len(runs.get(k, {})) != N_GREEDY]
    if short:
        raise SystemExit(f"Not finished: {', '.join(short)}")
    head = f"{'':<28}{'n':>5}{'% right':>9}{'cut off':>11}{'unreadable':>12}{'loops':>7}{'median tokens':>15}"
    text = ["Thinking on, temperature 1.0, top-p 0.95, top-k 64, up to 16,384 new tokens. Cut off and unreadable answers count as wrong.", head]
    text += [line(k, runs[k]) for k in names]
    text += ["\nRegistered. Differences in points, 95% interval, 10,000 resamples of calculators",
             gap("H5: MedGemma minus Gemma, plain", runs["gemma_plain"], runs["medgemma_plain"]),
             gap("H6: Gemma, MedGemma's formulas minus its own", runs["gemma_with_gemma"], runs["gemma_with_medgemma"]),
             "Each is supported if its interval is above zero.",
             "\nDescriptive. Plain, % right when only answers that finished within the limit count",
             f"{'':<28}" + "".join(f"{f'{w:,} tokens':>16}" for w in WITHIN)]
    for m in MODELS:
        r = runs[f"{m}_plain"].values()
        text.append(f"{m:<28}" + "".join(f"{100 * np.mean([x['correct'] and x['tokens'] <= w for x in r]):>16.1f}" for w in WITHIN))
    text += [f"\nExploratory. First {N_GREEDY} plain questions. Greedy decoding with up to {MAX_GREEDY:,} tokens, "
             f"against sampling (up to {MAX_NEW:,}) on the same questions", head]
    for m in MODELS:
        greedy = runs[f"{m}_greedy"]
        text += [line(f"{m} greedy", greedy), line(f"{m} sampled", {i: runs[f"{m}_plain"][i] for i in greedy})]
    text.append("A loop is a cut off answer whose last 100 characters appear at least 4 times in its last 4,000 (thinking included).")
    notes = [json.loads(x) for p in sorted(out.glob("*_batches*.txt")) for x in p.read_text(encoding="utf-8").splitlines()]
    text.append(f"\nBatches: {len(notes)}. Batches split after running out of memory: {sum(bool(b['out_of_memory_splits']) for b in notes)}.")
    text = "\n".join(text)
    (out / "report.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["inputs", "run", "report"])
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--gpu", default="NVIDIA", help="part of the card's name, for example 3090")
    p.add_argument("--gpu-index", type=int, default=0, help="which of the matching cards")
    p.add_argument("--part", default="0/1", type=lambda x: tuple(map(int, x.split("/"))), help="1/2 does every second question, starting at the second")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--limit", type=int, help="only the first questions of each run, for a dry run")
    p.add_argument("--pad", action="store_true", help="dry run: fill each batch with repeats")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--mirror", help="copy the output files here after every batch")
    a = p.parse_args()
    if a.stage == "inputs":
        return make_inputs()
    if a.stage == "report":
        return report(a)
    if not a.model:
        p.error("--model is needed")
    if (a.limit or a.pad) and "dry_run" not in Path(a.out).parts:
        p.error("--limit and --pad are for dry runs: give an --out inside a dry_run folder")
    run(a)


if __name__ == "__main__":
    main()
