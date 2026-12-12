"""Where do MedGemma 2's extra formulas live? (OSF update 6, part A.)

Two tests on the formula items from the layer swap (swap_test.py), all scored the same way: mean log probability of
the answer text, by teacher forcing, with Gemma 4 as the host.

weight   For one layer at a time, Gemma's MLP (or attention) weights are replaced with MedGemma's, every tensor in
         that block. Control: the same block with random noise of the same size added instead, tensor by tensor.
         Layer -1 means every layer's block at once, the ceiling for that part.
question MedGemma's residual stream replaces Gemma's at the question tokens only (the words that name the
         calculation), layer by layer. Control: a random change of the same size at the same tokens.

Recovery = (changed - Gemma) / (MedGemma - Gemma), per item, averaged with calculators resampled.

python scripts/knowledge_loc.py --stage run       # 3090 for Gemma, 5080 for MedGemma
python scripts/knowledge_loc.py --stage report
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from mgi.paths import RESULTS, setup

setup()
import torch

import swap_test as st
from mgi import hooks

OUT = RESULTS / "knowledge"
PARTS = ("mlp", "self_attn")
SETS = ("main", "both", "gemma_only", "patient")


def block(model, layer, part):
    return getattr(hooks.text_model(model).layers[layer], part)


@torch.no_grad()
def logprob(model, ids, start):
    device = model.get_input_embeddings().weight.device
    device = device if device.type != "meta" else "cpu"
    logits = model(input_ids=ids.to(device), use_cache=False, logits_to_keep=0).logits
    return st.answer_logprob(logits, ids, start)


class WeightSwap:
    """Put the donor's weights (or noise of the same size) into the host's blocks, and put them back after."""

    def __init__(self, host, donor, layers, part, cond, seed=0):
        self.pairs = [(hp, dp) for l in layers for (_, hp), (_, dp) in
                      zip(block(host, l, part).named_parameters(), block(donor, l, part).named_parameters())]
        self.cond, self.seed, self.saved = cond, seed, []

    @torch.no_grad()
    def __enter__(self):
        g = torch.Generator().manual_seed(self.seed)
        for hp, dp in self.pairs:
            self.saved.append(hp.data.cpu().clone())  # on CPU: the all layer MLP backup is 6 GiB
            d = dp.data.to(hp.device, hp.dtype)
            if self.cond == "swap":
                hp.data.copy_(d)
            else:
                size = (d.float() - hp.data.float()).norm()
                noise = torch.randn(hp.shape, generator=g)
                hp.data.add_((noise / noise.norm().clamp_min(1e-12) * size.cpu()).to(hp.device, hp.dtype))
        return self

    @torch.no_grad()
    def __exit__(self, *exc):
        for (hp, _), old in zip(self.pairs, self.saved):
            hp.data.copy_(old)
        self.saved = []


def span(tok, head, text):
    """Token positions in the encoded head that overlap `text`, by character offsets."""
    a = head.find(text)
    if a < 0:
        raise ValueError("text not found in prompt")
    b = a + len(text)
    offs = tok(head, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return torch.tensor([i for i, (s, e) in enumerate(offs) if s < b and e > a and e > s])


@torch.no_grad()
def patch_positions(model, ids, start, layer, cond, donor, host, positions, seed):
    """Swap (or a same size random change) after `layer` at `positions` only."""
    device = model.get_input_embeddings().weight.device
    device = device if device.type != "meta" else "cpu"
    if cond == "swap":
        ctx = hooks.patch(model, layer, donor, positions)
    else:
        size = (donor.float() - host.float()).norm(dim=-1, keepdim=True)
        d = torch.randn(host.shape, generator=torch.Generator().manual_seed(seed))
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12) * size
        keep = torch.zeros(host.shape[1], dtype=torch.bool)
        keep[positions] = True
        ctx = hooks.steer(model, layer, d * keep.view(1, -1, 1))
    with ctx:
        logits = model(input_ids=ids.to(device), use_cache=False, logits_to_keep=0).logits
    return st.answer_logprob(logits, ids, start)


def items_and_models(a):
    from mgi.models import load

    import formula_check as fc
    from mgi.tasks import medcalc_items
    test, shots = fc.medcalc()
    plain = fc.step1("medgemma")
    cards = fc.recall_items(test, shots, set(plain))
    patients = {x["id"]: x for x in medcalc_items(test, shots, len(plain), "direct")}
    recall = {m: fc.read(fc.OUT / f"{m}_recall.jsonl") for m in st.MODELS}
    grades = json.loads((fc.OUT / "formula_grades.json").read_text(encoding="utf-8"))
    items = st.build_items(cards, recall, plain, patients, grades, fc.sides)
    questions = {f"formula-{c['id']}": c["question"] for c in cards}
    for x in items:
        x["question"] = questions.get(x["id"])
    if a.limit:
        items = [x for s in SETS for x in [y for y in items if y["set"] == s][:a.limit]]
    models = {m: load(m, g)[0] for m, g in (("gemma", a.gemma_gpu), ("medgemma", a.medgemma_gpu))}
    from transformers import AutoTokenizer
    from mgi.paths import load_yaml
    tok = AutoTokenizer.from_pretrained(load_yaml("models.yaml")["gemma"]["repo"])
    return items, models, tok


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items, models, tok = items_and_models(a)
    g, m = models["gemma"], models["medgemma"]
    n_layers = len(hooks.text_model(g).layers)
    print({s: sum(x["set"] == s for x in items) for s in SETS}, flush=True)
    path = OUT / "rows.jsonl"
    done = {r["id"] for r in st.read_rows(path)}
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items, 1):
            if x["id"] in done:
                continue
            ids, start = st.encode(tok, x["prompt"], x["answer"])
            clean = {"gemma": logprob(g, ids, start), "medgemma": logprob(m, ids, start)}
            rows = []
            for part in PARTS:
                for layer in [-1, *range(n_layers)]:
                    for cond in ("swap", "random"):
                        with WeightSwap(g, m, range(n_layers) if layer < 0 else [layer], part, cond, st.seed_for(x["id"], part, layer)):
                            s = logprob(g, ids, start)
                        rows.append({"kind": "weight", "part": part, "layer": layer, "cond": cond, "score": s})
            if x.get("question"):
                head = tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                pos = span(tok, head, x["question"])
                _, ag = st.score(g, ids, start)
                _, am = st.score(m, ids, start)
                for layer in range(n_layers):
                    for cond in ("swap", "random"):
                        s = patch_positions(g, ids, start, layer, cond, am[layer], ag[layer], pos, st.seed_for(x["id"], "question", layer))
                        rows.append({"kind": "question", "part": "residual", "layer": layer, "cond": cond, "score": s})
            f.write(json.dumps({"id": x["id"], "set": x["set"], "cluster": x["cluster"], "clean": clean, "rows": rows}) + "\n")
            f.flush()
            print(f"{i}/{len(items)}  {x['id']} ({x['set']})  gemma {clean['gemma']:.3f}  medgemma {clean['medgemma']:.3f}", flush=True)


def recoveries(records):
    """{(set, kind, part, cond): {layer: {cluster: [recovery]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for x in records:
        h, d = x["clean"]["gemma"], x["clean"]["medgemma"]
        if abs(d - h) < 1e-6:
            continue
        for r in x["rows"]:
            out[(x["set"], r["kind"], r["part"], r["cond"])][r["layer"]][x["cluster"]].append((r["score"] - h) / (d - h))
    return out


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def weight_change_by_layer(part):
    """Relative weight change MedGemma vs Gemma instruct for one part, by layer, from update 4's weight CSV."""
    from act_diff import where
    path = RESULTS / "weight_diff_gemma_vs_medgemma.csv"
    if not path.exists():
        return {}
    acc = defaultdict(lambda: [0.0, 0])
    name = {"mlp": "mlp", "self_attn": "attention"}[part]
    for r in csv.DictReader(path.open()):
        layer, p = where(r["tensor"])
        if layer is not None and p == name:
            acc[layer][0] += float(r["relative_change"]) * int(r["params"])
            acc[layer][1] += int(r["params"])
    return {l: s / n for l, (s, n) in acc.items()}


def report(a):
    records = st.read_rows(OUT / "rows.jsonl")
    table = recoveries(records)
    lines, out = [], []
    for s in SETS:
        for kind, parts in (("weight", PARTS), ("question", ("residual",))):
            for part in parts:
                swap, ctrl = table.get((s, kind, part, "swap")), table.get((s, kind, part, "random"))
                if not swap:
                    continue
                n = sum(len(v) for v in next(iter(swap.values())).values())
                lines.append(f"\n{s}, {kind} {part}: Gemma host, {n} items on {len(next(iter(swap.values())))} calculators")
                lines.append(f"{'layer':>5} {'swap':>21} {'random':>8} {'swap minus random':>24}")
                hits, means = [], {}
                for layer in sorted(swap):
                    mu, lo, hi = st.boot(swap[layer])
                    c = st.boot(ctrl[layer])[0]
                    d = st.boot_diff(swap[layer], ctrl[layer])
                    means[layer] = mu
                    mark = " <" if lo > 0 and d[1] > 0 else ""
                    if mark and layer >= 0:
                        hits.append(layer)
                    lines.append(f"{'all' if layer < 0 else layer:>5} {mu:>7.2f} [{lo:+.2f}, {hi:+.2f}] {c:>8.2f} {d[0]:>+9.2f} [{d[1]:+.2f}, {d[2]:+.2f}]{mark}")
                    out.append({"set": s, "kind": kind, "part": part, "layer": layer, "swap": mu, "low": lo, "high": hi, "random": c,
                                "minus_random": d[0], "minus_random_low": d[1], "minus_random_high": d[2]})
                single = [means[l] for l in sorted(means) if l >= 0]
                lines.append(f"Layers where recovery is above zero and above the random control: {hits or 'none'}. "
                             f"Largest single layer: {int(np.argmax(single))} ({max(single):.2f}). Sum over single layers: {sum(single):.2f}.")
                if kind == "weight":
                    wc = weight_change_by_layer(part)
                    common = [l for l in sorted(means) if l >= 0 and l in wc]
                    if len(common) > 2:
                        lines.append(f"Spearman correlation of recovery with weight change by layer: {spearman([means[l] for l in common], [wc[l] for l in common]):+.2f}")
    lines.append("\n< recovery interval above zero and swap beats the random control (interval of the difference above zero).")
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    with (OUT / "recovery.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["run", "report"])
    p.add_argument("--gemma-gpu", default="3090")
    p.add_argument("--medgemma-gpu", default="5080")
    p.add_argument("--limit", type=int, help="items per set, for a dry run")
    a = p.parse_args()
    (run if a.stage == "run" else report)(a)


if __name__ == "__main__":
    main()
