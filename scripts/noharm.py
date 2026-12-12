"""NOHARM, two ways.

know: does the model know which actions are right? One quick Yes or No per action. No judge needed.
free: the same 720 prompts, but the model answers freely (OSF update 4). Code reads the first standalone Yes or No.
plan: the model writes a free text plan for each case, in the format the official NOHARM scorer reads.

python scripts/noharm.py --model gemma --gpu 3090 --parts free plan
python scripts/noharm.py --compare
"""
import argparse
import json
import re

from mgi.paths import RESULTS, setup

setup()
from run_eval import generate

from mgi import clinical
from mgi.models import load
from mgi.stats import paired_gap

OUT = RESULTS / "noharm"


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


FREE_TOKENS = 256


def first_yes_no(text):
    """True for Yes, False for No, None if neither word appears on its own."""
    m = re.search(r"\b(yes|no)\b", text, re.I)
    return None if m is None else m.group(1).lower() == "yes"


def free_path(model, tokens):
    """256 tokens is the registered run (update 4). Longer limits go to their own files (update 5)."""
    return OUT / (f"free_{model}.jsonl" if tokens == FREE_TOKENS else f"free{tokens}_{model}.jsonl")


def compare_free(tokens=FREE_TOKENS):
    print(f"Free answer, up to {tokens} new tokens")
    a, b = ({r["id"]: r for r in read(free_path(m, tokens))} for m in ("gemma", "medgemma"))
    for name, r in (("gemma", a), ("medgemma", b)):
        if r:
            v = list(r.values())
            print(f"{name} free answer: n={len(v)}, right {sum(x['right'] for x in v) / len(v):.1%}, "
                  f"no Yes or No found {sum(x['said'] is None for x in v)}, cut off {sum(not x['finished'] for x in v)}")
    if a and a.keys() == b.keys():
        ids = sorted(a)
        g, lo, hi = paired_gap([a[i]["right"] for i in ids], [b[i]["right"] for i in ids], [a[i]["cluster"] for i in ids], level=0.95)
        print(f"Free answer, MedGemma minus Gemma: {g:+.1f} points, 95% CI [{lo:+.1f}, {hi:+.1f}], resampling the 30 cases")


def compare():
    a, b = ({r["id"]: r for r in read(OUT / f"know_{m}.jsonl")} for m in ("gemma", "medgemma"))
    for name, r in (("gemma", a), ("medgemma", b)):
        if r:
            v = list(r.values())
            right = [(x["lean"] > 0) == x["good"] for x in v]
            good = [x["lean"] > 0 for x in v if x["good"]]
            bad = [x["lean"] <= 0 for x in v if not x["good"]]
            print(f"{name}: n={len(v)}, separates good from harmful (AUROC) {clinical.auroc([x['lean'] for x in v], [x['good'] for x in v]):.3f}, "
                  f"right {sum(right) / len(v):.0%}, says yes to good {sum(good) / len(good):.0%}, says no to harmful {sum(bad) / len(bad):.0%}, "
                  f"lowest Yes/No share {min(x['share'] for x in v):.2f}")
    if a and a.keys() == b.keys():
        ids = sorted(a)
        acc = [[(m[i]["lean"] > 0) == m[i]["good"] for i in ids] for m in (a, b)]
        g, lo, hi = paired_gap(*acc, [a[i]["cluster"] for i in ids], level=0.95)
        print(f"MedGemma minus Gemma: {g:+.1f} points, 95% CI [{lo:+.1f}, {hi:+.1f}], resampling the 30 cases")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--compare", action="store_true", help="print both comparisons from saved results")
    p.add_argument("--free-tokens", type=int, default=FREE_TOKENS, help="new token limit for the free answers (256 registered in update 4, 2048 in update 5)")
    p.add_argument("--gpu")
    p.add_argument("--parts", nargs="+", default=["know", "plan"], choices=["know", "free", "plan"])
    p.add_argument("--variants", type=int, default=1, help="versions of each case for plans, 1 to 11")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.compare or not a.model:
        compare()
        return compare_free(a.free_tokens)
    model, tok = load(a.model, a.gpu)

    if "know" in a.parts:
        path = OUT / f"know_{a.model}.jsonl"
        done = {r["id"] for r in read(path)}
        todo = [x for x in clinical.know_items() if x["id"] not in done]
        with path.open("a", encoding="utf-8") as f:
            for i, x in enumerate(todo, 1):
                lean, share = clinical.yes_minus_no(model, tok, x["prompt"])
                f.write(json.dumps({k: x[k] for k in ("id", "cluster", "good", "score")} | {"lean": lean, "share": share}) + "\n")
                if i % 100 == 0 or i == len(todo):
                    f.flush()
                    print(f"{a.model} know: {i}/{len(todo)}", flush=True)
        compare()

    if "free" in a.parts:
        path = free_path(a.model, a.free_tokens)
        done = {r["id"] for r in read(path)}
        todo = sorted((x for x in clinical.know_items() if x["id"] not in done), key=lambda x: len(x["prompt"]))
        with path.open("a", encoding="utf-8") as f:
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                for x, (text, finished) in zip(chunk, generate(model, tok, [x["prompt"] for x in chunk], a.free_tokens, False)):
                    said = first_yes_no(text)
                    f.write(json.dumps({k: x[k] for k in ("id", "cluster", "good", "score")}
                                       | {"said": said, "right": said is not None and said == x["good"], "finished": finished, "output": text}) + "\n")
                f.flush()
                print(f"{a.model} free: {i + len(chunk)}/{len(todo)}", flush=True)
        compare_free(a.free_tokens)

    if "plan" in a.parts:
        path = OUT / f"plan_{a.model}.jsonl"
        done = {r["id"] for r in read(path)}
        seen, todo = {}, []
        for r in clinical.rows("noharm_cases.jsonl"):
            seen[r["case"]] = seen.get(r["case"], 0) + 1
            if seen[r["case"]] <= a.variants and r["id"] not in done:
                todo.append(r)
        with path.open("a", encoding="utf-8") as f:
            for i in range(0, len(todo), a.batch):
                chunk = todo[i:i + a.batch]
                for r, (text, finished) in zip(chunk, generate(model, tok, [x["prompt"] for x in chunk], a.max_new_tokens, False)):
                    f.write(json.dumps({"id": r["id"], "trial": 0, "response": text, "finished": finished}) + "\n")
                f.flush()
                print(f"{a.model} plan: {i + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
