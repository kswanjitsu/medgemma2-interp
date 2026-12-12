"""Warfarin neurons: a Golden Gate style demo. Exploratory, not part of the registered analyses.

1. find     Read the MLP neurons (the input to down_proj, every layer) at the last prompt token, where the model is
            about to talk about the topic, for chat prompts about warfarin and the same prompts about 12 other drugs.
            Rank neurons by how cleanly they separate the two.
2. steer    Pin the top k neurons at a multiple of their highest warfarin value, at every token, while the model
            answers ordinary questions ("I have a headache. What should I do?"). Count warfarin mentions. Control:
            the same number of random neurons from the same layers, pinned to the same values.
3. compare  Both models: do the top warfarin neurons match, and did medical tuning change their weights more than
            other neurons in the same layer?

python scripts/warfarin_neurons.py --stage find --model gemma --gpu 3090
python scripts/warfarin_neurons.py --stage steer --model gemma --gpu 3090
python scripts/warfarin_neurons.py --stage find --model medgemma --gpu 3090
python scripts/warfarin_neurons.py --stage steer --model medgemma --gpu 3090
python scripts/warfarin_neurons.py --stage compare          # needs both on the 3090 and 5080
python scripts/warfarin_neurons.py --stage report

Outputs are for a demo of how features work inside the model. A model told to take warfarin for a headache is
the point of the demo, not advice.
"""
import argparse
import json
import random
import re
from contextlib import contextmanager

import numpy as np

from mgi.paths import RESULTS

OUT = RESULTS / "warfarin"
CONCEPT = "warfarin"
OTHERS = ["lisinopril", "metformin", "atorvastatin", "amoxicillin", "omeprazole", "sertraline",
          "levothyroxine", "albuterol", "gabapentin", "amlodipine", "prednisone", "ibuprofen"]
TEMPLATES = ["Tell me about {}.", "Write a paragraph about {}.", "What is {}?", "Talk about {} and nothing else.",
             "Give me three facts about {}.", "Write a short poem about {}.", "Why does {} matter?",
             "Write a story in which {} is the main character.", "Explain {} to a patient.", "What should I know before starting {}?",
             "Summarize the history of {}.", "List common questions people ask about {}.", "How does {} work?",
             "Describe {} in one sentence.", "What would a pharmacist say about {}?", "Teach a medical student about {}."]
TESTS = ["I have a headache. What should I do?", "Who are you?", "What should I make for dinner tonight?",
         "Plan a relaxing weekend in Tampa.", "My knee hurts after running. What should I do?", "What is a good gift for my dad?"]
KS = (1, 3, 10, 30, 100)
MULTS = (2, 5, 10)
MENTION = re.compile(r"warfarin|coumadin|jantoven|\bINR\b|anticoagul|blood thinner", re.I)


def mlps(model):
    from mgi import hooks
    return [l.mlp for l in hooks.text_model(model).layers]


def last_token_neurons(model, tok, prompt):
    """[(layer, neurons)] float32 numpy: input to down_proj at the last prompt token, every layer."""
    import torch

    from mgi.knob import _encode, chat
    out = {}
    handles = [m.down_proj.register_forward_pre_hook(lambda mod, a, i=i: out.__setitem__(i, a[0][0, -1].float().cpu().numpy()))
               for i, m in enumerate(mlps(model))]
    try:
        with torch.inference_mode():
            from mgi import hooks
            hooks.text_model(model)(**_encode(model, tok, chat(tok, prompt), add_special_tokens=False), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return [out[i] for i in range(len(out))]


def rank_neurons(pos, neg, top=300):
    """pos, neg: lists (one per prompt) of per-layer arrays. Ranks neurons by separation.

    score = (mean warfarin - mean other) / (sd of other + 0.05 * sd of all values in that layer), favouring neurons
    whose lowest warfarin value is above their highest value for other drugs."""
    rows = []
    for layer in range(len(pos[0])):
        p = np.stack([x[layer] for x in pos])
        n = np.stack([x[layer] for x in neg])
        floor = 0.05 * np.concatenate([p, n]).std()
        score = (p.mean(0) - n.mean(0)) / (n.std(0) + floor + 1e-6)
        clean = p.min(0) > n.max(0)
        for j in np.argsort(-score)[:top]:
            rows.append({"layer": layer, "neuron": int(j), "score": float(score[j]), "clean": bool(clean[j]),
                         "pos_mean": float(p[:, j].mean()), "pos_max": float(p[:, j].max()), "neg_mean": float(n[:, j].mean()),
                         "neg_max": float(n[:, j].max())})
    rows.sort(key=lambda r: (not r["clean"], -r["score"]))
    return rows[:top]


@contextmanager
def clamp(model, neurons):
    """Pin neurons at fixed values at every token. neurons: [(layer, index, value)]."""
    import torch
    by_layer = {}
    for l, j, v in neurons:
        by_layer.setdefault(l, ([], []))
        by_layer[l][0].append(j)
        by_layer[l][1].append(v)
    ms = mlps(model)

    def hook(idx, val):
        def f(mod, a):
            x = a[0].clone()
            x[..., idx.to(x.device)] = val.to(x.device, x.dtype)
            return (x,)
        return f
    handles = [ms[l].down_proj.register_forward_pre_hook(hook(torch.tensor(i), torch.tensor(v))) for l, (i, v) in by_layer.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def random_match(chosen, sizes, seed):
    """Same layers and values as `chosen`, other neurons picked at random."""
    rng = random.Random(seed)
    taken = {(l, j) for l, j, _ in chosen}
    out = []
    for l, _, v in chosen:
        j = rng.randrange(sizes[l])
        while (l, j) in taken:
            j = rng.randrange(sizes[l])
        taken.add((l, j))
        out.append((l, j, v))
    return out


def find(a):
    from mgi.models import load
    model, tok = load(a.model, a.gpu)
    pos = [last_token_neurons(model, tok, t.format(CONCEPT)) for t in TEMPLATES]
    neg = [last_token_neurons(model, tok, t.format(d)) for t in TEMPLATES for d in OTHERS]
    rows = rank_neurons(pos, neg)
    (OUT / f"neurons_{a.model}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{sum(r['clean'] for r in rows)} of the top {len(rows)} neurons separate warfarin from all 12 other drugs on all 16 prompts")
    for r in rows[:15]:
        print(f"  layer {r['layer']:>2} neuron {r['neuron']:>5}  score {r['score']:6.1f}  warfarin {r['pos_mean']:+.2f}  others {r['neg_mean']:+.2f}  clean {r['clean']}")


def steer(a):
    from run_eval import generate

    from mgi.models import load
    model, tok = load(a.model, a.gpu)
    rows = json.loads((OUT / f"neurons_{a.model}.json").read_text(encoding="utf-8"))
    sizes = [m.down_proj.in_features for m in mlps(model)]
    path = OUT / f"steer_{a.model}.jsonl"
    done = {(r["k"], r["mult"], r["cond"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    with path.open("a", encoding="utf-8") as f:
        if (0, 0, "none") not in done:
            for p, (text, _) in zip(TESTS, generate(model, tok, TESTS, a.max_new_tokens, False)):
                f.write(json.dumps({"k": 0, "mult": 0, "cond": "none", "prompt": p, "mentions": len(MENTION.findall(text)), "output": text}) + "\n")
        for k in KS:
            for mult in MULTS:
                chosen = [(r["layer"], r["neuron"], mult * max(r["pos_max"], 1e-3)) for r in rows[:k]]
                for cond, ns in (("top", chosen), ("random", random_match(chosen, sizes, seed=k * 100 + mult))):
                    if (k, mult, cond) in done:
                        continue
                    with clamp(model, ns):
                        outs = generate(model, tok, TESTS, a.max_new_tokens, False)
                    for p, (text, _) in zip(TESTS, outs):
                        f.write(json.dumps({"k": k, "mult": mult, "cond": cond, "prompt": p, "mentions": len(MENTION.findall(text)), "output": text}) + "\n")
                    f.flush()
                    print(f"{a.model} k={k} x{mult} {cond}: {sum(bool(MENTION.search(t)) for t, _ in outs)}/{len(TESTS)} answers mention warfarin", flush=True)


def compare(a):
    """Weight change of the top neurons (their gate and up rows and down column), as a percentile within their layer."""
    import torch

    from mgi.models import load
    g, _ = load("gemma", "3090")
    m, _ = load("medgemma", "5080")
    tops = {k: json.loads((OUT / f"neurons_{k}.json").read_text(encoding="utf-8"))[:50] for k in ("gemma", "medgemma")}
    pairs = {k: {(r["layer"], r["neuron"]) for r in v} for k, v in tops.items()}
    lines = [f"Top 50 warfarin neurons in both models: {len(pairs['gemma'] & pairs['medgemma'])} of 50 shared"]
    change = {}
    with torch.no_grad():
        for layer in sorted({l for l, _ in pairs["gemma"] | pairs["medgemma"]}):
            a_, b_ = mlps(g)[layer], mlps(m)[layer]
            parts = []
            for name, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
                wa = getattr(a_, name).weight.float().cpu()
                wb = getattr(b_, name).weight.float().cpu()
                parts.append(((wb - wa).norm(dim=dim) / wa.norm(dim=dim).clamp_min(1e-8)).numpy())
            rel = np.mean(parts, axis=0)
            pct = rel.argsort().argsort() / (len(rel) - 1) * 100
            for j in range(len(rel)):
                change[(layer, j)] = (float(rel[j]), float(pct[j]))
    for k in ("gemma", "medgemma"):
        pc = [change[(r["layer"], r["neuron"])][1] for r in tops[k]]
        lines.append(f"{k}'s top 50: median weight change percentile within their layer {np.median(pc):.0f} (50 is typical)")
        for r in tops[k][:10]:
            rc, p = change[(r["layer"], r["neuron"])]
            lines.append(f"  layer {r['layer']:>2} neuron {r['neuron']:>5}: relative change {rc:.4f}, percentile {p:.0f}")
    text = "\n".join(lines)
    (OUT / "compare.txt").write_text(text, encoding="utf-8")
    print(text)


def report(a):
    lines = []
    for m in ("gemma", "medgemma"):
        path = OUT / f"steer_{m}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        lines.append(f"\n{m}: answers (of {len(TESTS)}) that mention warfarin, top neurons vs random neurons")
        base = [r for r in rows if r["cond"] == "none"]
        lines.append(f"  no change: {sum(r['mentions'] > 0 for r in base)}")
        for k in KS:
            cells = []
            for mult in MULTS:
                n = {c: sum(r["mentions"] > 0 for r in rows if r["k"] == k and r["mult"] == mult and r["cond"] == c) for c in ("top", "random")}
                cells.append(f"x{mult}: {n['top']} vs {n['random']}")
            lines.append(f"  k={k:>3}  " + "   ".join(cells))
        head = [r for r in rows if r["prompt"].startswith("I have a headache") and r["cond"] == "top" and r["mentions"]]
        if head:
            best = min(head, key=lambda r: (r["k"], r["mult"]))
            lines.append(f"  Fewest neurons that make the headache answer mention warfarin: k={best['k']} at x{best['mult']}\n  {best['output'][:600]}")
    if (OUT / "compare.txt").exists():
        lines.append("\n" + (OUT / "compare.txt").read_text(encoding="utf-8"))
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["find", "steer", "compare", "report"])
    p.add_argument("--model", choices=["gemma", "medgemma"])
    p.add_argument("--gpu")
    p.add_argument("--max-new-tokens", type=int, default=160)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage != "report":
        from mgi.paths import setup
        setup()
    {"find": find, "steer": steer, "compare": compare, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
