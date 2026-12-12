"""OSF update 8, part 2: which MLP and attention blocks carry MedGemma 2's extra formulas? Thinking off, this PC.

Same items and score as the layer swap (swap_test.py): formula prompts, MedGemma's formula as the answer, mean log
probability of the answer tokens by teacher forcing, Gemma 4 as the host. A component is one layer's MLP block or
one layer's attention block, 84 in all. Its output in Gemma is replaced with MedGemma's at every position.

single  each component alone. Control: Gemma's own output plus a random direction as long as the real change.
topk    for each calculator, components are ranked by mean recovery on the OTHER calculators of its set, and the top
        1, 5, 10 and 20 are patched together on it. Control: 20 random sets of the same size, the same sets for
        every calculator.

Recovery = (patched - Gemma) / (MedGemma - Gemma). H7 is about the 7 calculators only MedGemma knew (main).

python scripts/component_patch.py --stage run      # Gemma on the 3090, MedGemma on the 5080. Stop and rerun any time.
python scripts/component_patch.py --stage report
"""
import argparse
import json
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from mgi.paths import RESULTS, setup

setup()
import torch

import knowledge_loc as kl
import swap_test as st
from mgi import hooks

OUT = RESULTS / "components"
PARTS = kl.PARTS  # ("mlp", "self_attn")
SETS = ("main", "both")
KS = (1, 5, 10, 20)
N_RANDOM = 20
H7_K, H7_BAR = 5, 0.5


def components(model):
    return [(layer, part) for layer in range(len(hooks.text_model(model).layers)) for part in PARTS]


def first(o):
    return o[0] if isinstance(o, tuple) else o


def device(model):
    d = model.get_input_embeddings().weight.device
    return d if d.type != "meta" else "cpu"


@torch.no_grad()
def capture_parts(model, ids, start):
    """Every component's output, {(layer, part): [1, seq, hidden] on CPU}, and the clean answer score."""
    out = {}
    handles = [kl.block(model, l, p).register_forward_hook(lambda m, a, o, k=(l, p): out.__setitem__(k, first(o).detach().to("cpu", copy=True)))
               for l, p in components(model)]
    with hooks._hooks(handles):
        logits = model(input_ids=ids.to(device(model)), use_cache=False, logits_to_keep=0).logits
    return out, st.answer_logprob(logits, ids, start)


@contextmanager
def patched(model, new):
    """Replace the output of each component in `new` ({(layer, part): tensor}) at every position."""

    def swap(t):
        def hook(m, a, o):
            v = t.to(first(o).device, first(o).dtype)
            return (v, *o[1:]) if isinstance(o, tuple) else v
        return hook

    with hooks._hooks([kl.block(model, l, p).register_forward_hook(swap(t)) for (l, p), t in new.items()]):
        yield


def random_change(donor, host, seed):
    """The host's own output plus a random direction, as long at each position as the real change there."""
    size = (donor.float() - host.float()).norm(dim=-1, keepdim=True)
    d = torch.randn(host.shape, generator=torch.Generator().manual_seed(seed))
    return host.float() + d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12) * size


def recovery(record, score):
    h, d = record["clean"]["gemma"], record["clean"]["medgemma"]
    return None if abs(d - h) < 1e-6 else (score - h) / (d - h)


def ranking(singles, left_out):
    """Components of one set, best first, by mean recovery on every calculator except `left_out`."""
    acc = defaultdict(list)
    for x in singles:
        if x["cluster"] != left_out:
            for r in x["rows"]:
                rec = recovery(x, r["score"])
                if r["cond"] == "swap" and rec is not None:
                    acc[(r["layer"], r["part"])].append(rec)
    return sorted(acc, key=lambda c: (-np.mean(acc[c]), c))


def random_sets(parts, k):
    """The 20 control sets of size k. Fixed, and the same for every calculator."""
    return [sorted(random.Random(f"component-set-{k}-{j}").sample(parts, k)) for j in range(N_RANDOM)]


def read(path):
    return st.read_rows(path)


def mean(by_calculator):
    return float(np.mean([v for c in by_calculator.values() for v in c]))


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items, models, tok = kl.items_and_models(a)
    items = [x for x in items if x["set"] in SETS]
    g, m = models["gemma"], models["medgemma"]
    parts = components(g)
    print({s: sum(x["set"] == s for x in items) for s in SETS}, f"{len(parts)} components", flush=True)

    path = out / "single.jsonl"
    done = {r["id"] for r in read(path)}
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items, 1):
            if x["id"] in done:
                continue
            ids, start = st.encode(tok, x["prompt"], x["answer"])
            (host, sg), (donor, sm) = capture_parts(g, ids, start), capture_parts(m, ids, start)
            rows = []
            for c in parts:
                for cond in ("swap", "random"):
                    new = donor[c] if cond == "swap" else random_change(donor[c], host[c], st.seed_for(x["id"], c[1], c[0]))
                    with patched(g, {c: new}):
                        rows.append({"layer": c[0], "part": c[1], "cond": cond, "score": kl.logprob(g, ids, start)})
            f.write(json.dumps({"id": x["id"], "set": x["set"], "cluster": x["cluster"], "clean": {"gemma": sg, "medgemma": sm}, "rows": rows}) + "\n")
            f.flush()
            print(f"single {i}/{len(items)}  {x['id']} ({x['set']})  gemma {sg:.3f}  medgemma {sm:.3f}", flush=True)

    singles = read(path)
    path = out / "topk.jsonl"
    done = {r["id"] for r in read(path)}
    ks = [k for k in KS if k <= len(parts)]
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items, 1):
            if x["id"] in done:
                continue
            ids, start = st.encode(tok, x["prompt"], x["answer"])
            donor, _ = capture_parts(m, ids, start)
            rank = ranking([s for s in singles if s["set"] == x["set"]], x["cluster"])
            rows = []
            for k in ks:
                for kind, j, chosen in [("top", 0, rank[:k])] + [("random", j, s) for j, s in enumerate(random_sets(parts, k))]:
                    with patched(g, {tuple(c): donor[tuple(c)] for c in chosen}):
                        rows.append({"k": k, "kind": kind, "j": j, "components": [list(c) for c in chosen], "score": kl.logprob(g, ids, start)})
            clean = next(s["clean"] for s in singles if s["id"] == x["id"])
            f.write(json.dumps({"id": x["id"], "set": x["set"], "cluster": x["cluster"], "clean": clean, "rows": rows}) + "\n")
            f.flush()
            print(f"topk {i}/{len(items)}  {x['id']} ({x['set']})", flush=True)


def h7(top, random_means):
    """Registered: the top 5 recover at least half the advantage and beat every one of the 20 random sets."""
    return top >= H7_BAR and top > max(random_means)


def report(a):
    out = Path(a.out)
    if "dry_run" in out.parts:
        raise SystemExit("Dry run output is kept but never scored.")
    singles, tops = read(out / "single.jsonl"), read(out / "topk.jsonl")
    lines, verdict = [], f"H7: the top {H7_K} were not run."
    for s in SETS:
        table = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # (part, cond) -> layer -> calculator -> [recovery]
        for x in singles:
            for r in x["rows"]:
                rec = recovery(x, r["score"])
                if x["set"] == s and rec is not None:
                    table[(r["part"], r["cond"])][r["layer"]][x["cluster"]].append(rec)
        for part in PARTS:
            swap, ctrl = table[(part, "swap")], table[(part, "random")]
            if not swap:
                continue
            lines += [f"\n{s}, {part} output patched alone: {len(swap[0])} calculators", f"{'layer':>5} {'patched':>21} {'random':>8} {'patched minus random':>24}"]
            for layer in sorted(swap):
                mu, lo, hi = st.boot(swap[layer])
                d = st.boot_diff(swap[layer], ctrl[layer])
                lines.append(f"{layer:>5} {mu:>7.2f} [{lo:+.2f}, {hi:+.2f}] {mean(ctrl[layer]):>8.2f} {d[0]:>+9.2f} [{d[1]:+.2f}, {d[2]:+.2f}]{' <' if lo > 0 and d[1] > 0 else ''}")
        best = sorted(((mean(table[(p, "swap")][l]), l, p) for p in PARTS for l in table[(p, "swap")]), reverse=True)[:10]
        lines.append(f"\n{s}, ten largest single components: " + ", ".join(f"{p} {l} ({mu:.2f})" for mu, l, p in best))

        got = defaultdict(lambda: defaultdict(list))  # (k, kind, j) -> calculator -> [recovery]
        for x in tops:
            for r in x["rows"]:
                rec = recovery(x, r["score"])
                if x["set"] == s and rec is not None:
                    got[(r["k"], r["kind"], r["j"])][x["cluster"]].append(rec)
        if not got:
            continue
        lines += [f"\n{s}, top components patched together on the left out calculator",
                  f"{'k':>3} {'top k':>21} {'random sets: mean':>18} {'largest':>8}  top k beats all {N_RANDOM}"]
        for k in sorted({key[0] for key in got}):
            mu, lo, hi = st.boot(got[(k, "top", 0)])
            rand = [mean(got[(k, "random", j)]) for j in range(N_RANDOM)]
            lines.append(f"{k:>3} {mu:>7.2f} [{lo:+.2f}, {hi:+.2f}] {np.mean(rand):>18.2f} {max(rand):>8.2f}  {'yes' if mu > max(rand) else 'no'}")
            if s == "main" and k == H7_K:
                verdict = f"H7 (registered): top {H7_K} recover {mu:.2f} of the advantage on left out calculators (bar {H7_BAR}), largest random set {max(rand):.2f}. " \
                          f"{'SUPPORTED' if h7(mu, rand) else 'NOT SUPPORTED'}."
    lines += ["\n< recovery interval above zero and above the random control. Intervals are 95%, 10,000 resamples of calculators.", verdict]
    text = "\n".join(lines)
    (out / "report.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["run", "report"])
    p.add_argument("--gemma-gpu", default="3090")
    p.add_argument("--medgemma-gpu", default="5080")
    p.add_argument("--limit", type=int, help="calculators per set, for a dry run")
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    if a.stage == "run" and a.limit and "dry_run" not in Path(a.out).parts:
        p.error("--limit is for dry runs: give an --out inside a dry_run folder")
    (run if a.stage == "run" else report)(a)


if __name__ == "__main__":
    main()
