"""Exploratory: look straight at MedGemma minus Gemma at layer 19, with no dictionary in between.

Same 2,000 held out sequences, same per model scaling and same dropped tokens as the crosscoder of update 7.
Not registered. Nothing here was planned before the crosscoder results were seen.

a. How big the difference is next to the activation, for PubMed and for web text.
b. The 50 tokens per source where the difference is largest, in context.
c. PCA of the differences: variance explained by the top 20 components, and the tokens at both ends of the top 5.
d. The same size measure on the formula prompts: 7 formulas only MedGemma knew minus 11 both knew.

python scripts/diff_look.py
"""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from mgi.paths import RESULTS, setup

OUT = RESULTS / "diff_look"
TOP, COMPONENTS, SHOWN, ENDS = 50, 20, 5, 10


def sizes(x):
    """x: [tokens, 2, hidden], scaled. Returns MedGemma minus Gemma, its norm as a share of Gemma's norm, and the cosine
    between the two models, per token."""
    diff = x[:, 1] - x[:, 0]
    return diff, diff.norm(dim=-1) / x[:, 0].norm(dim=-1), torch.cosine_similarity(x[:, 0], x[:, 1], dim=-1)


def pca(diffs, dev, chunk=100_000):
    """Mean, variances (largest first) and directions of the rows of `diffs` (float16, in RAM), summed up on the card."""
    d = diffs.shape[1]
    total, outer = torch.zeros(d, dtype=torch.float64, device=dev), torch.zeros(d, d, dtype=torch.float64, device=dev)
    for i in range(0, len(diffs), chunk):
        c = diffs[i:i + chunk].to(dev, torch.float64)
        total, outer = total + c.sum(0), outer + c.T @ c
    mean = total / len(diffs)
    var, vec = torch.linalg.eigh(outer / len(diffs) - torch.outer(mean, mean))
    return mean, var.flip(0), vec.flip(1)


def context(tok, flat, t, seq):
    """The token at flat position t between double brackets, with 20 tokens before and 5 after from its own sequence."""
    lo, hi = max(t - 20, t // seq * seq + 1), min(t + 6, (t // seq + 1) * seq)
    return f"{tok.decode(flat[lo:t])!r} [[{tok.decode(flat[t:t + 1])}]] {tok.decode(flat[t + 1:hi])!r}"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("--holdout", type=int)
    a = p.parse_args()
    setup()
    import crosscoder as cc
    from mgi.knob import chat
    OUT.mkdir(parents=True, exist_ok=True)
    models, tok, pool = cc.load_pair()
    dev = models[0].get_input_embeddings().weight.device
    ck = torch.load(cc.weights_dir() / f"{a.tag}_seed0.pt", map_location=dev)
    scale, limit = ck["scale"], ck["limit"]

    def read(ids):
        """Scaled activations of both models and the kept positions, exactly as the crosscoder's analyze stage reads them."""
        x = cc.pair_acts(models, torch.tensor([ids]), pool, dev)[0]
        keep = (x.norm(dim=-1) <= limit).all(1)
        return x[keep] * scale[:, None], keep.nonzero()[:, 0] + 1

    seqs = cc.background(cc.stream(tok, set().union(*map(cc.grams, cc.benchmark_texts())), Counter()))
    hold = [next(seqs) for _ in range(a.holdout or cc.HOLDOUT)]
    flat = torch.tensor([ids for _, ids in hold]).flatten()
    diffs = torch.empty(len(hold) * (cc.SEQ - 1), ck["d"], dtype=torch.float16)
    norm, rel, cos, where, source, seq_rel, n = [], [], [], [], [], [], 0
    for i, (s, ids) in enumerate(hold):
        x, pos = read(ids)
        d, r, c = sizes(x)
        diffs[n:n + len(d)] = d.to("cpu", torch.float16)
        n += len(d)
        norm.append(d.norm(dim=-1).cpu()), rel.append(r.cpu()), cos.append(c.cpu()), where.append((i * cc.SEQ + pos).cpu())
        source.append(torch.full((len(d),), s)), seq_rel.append(r.mean().item())
    diffs = diffs[:n]
    norm, rel, cos, where, source = (torch.cat(v) for v in (norm, rel, cos, where, source))
    seq_rel, seq_source = np.array(seq_rel), np.array([s for s, _ in hold])
    names = list(cc.SOURCES)  # source 0 is web, source 1 is PubMed

    lines = [f"MedGemma minus Gemma at layer {cc.LAYER}, {len(hold)} held out sequences, {n} tokens. Exploratory, not registered.",
             f"Each model is scaled as in the crosscoder (constants {[round(v, 3) for v in scale.tolist()]}), so the average token norm is {ck['d'] ** 0.5:.1f} in both.",
             "\na. Size of the difference: norm of the difference divided by Gemma's norm, per token"]
    res = {"tokens": n, "size": {}}
    for s, name in enumerate(names):
        m = source == s
        res["size"][name] = {"mean": rel[m].mean().item(), "median": rel[m].median().item(), "cosine": cos[m].mean().item(), "norm": norm[m].mean().item()}
        v = res["size"][name]
        lines.append(f"  {name:<7} mean {v['mean']:.3f}, median {v['median']:.3f}, mean cosine between the models {v['cosine']:.3f}, mean difference norm {v['norm']:.1f}")
    res["size"]["pubmed_minus_web"] = cc.mean_gap(seq_rel[seq_source == 1], seq_rel[seq_source == 0])
    g = res["size"]["pubmed_minus_web"]
    lines.append(f"  PubMed minus web, mean share per sequence: {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] (95% interval, resampling sequences)")

    lines.append(f"\nb. The {TOP} tokens per source with the largest difference. Columns: difference norm, share of Gemma's norm, position in its sequence, context")
    res["largest"] = {}
    for s, name in enumerate(names):
        top = norm.masked_fill(source != s, -1).topk(TOP).indices
        res["largest"][name] = Counter(tok.decode(flat[where[j]:where[j] + 1]) for j in top).most_common(10)
        lines.append(f"  {name}: most common tokens among the {TOP}: {res['largest'][name]}")
        lines += [f"    {norm[j]:6.1f} {rel[j]:5.2f} {int(where[j]) % cc.SEQ:5d}  {context(tok, flat, int(where[j]), cc.SEQ)}" for j in top]

    mean, var, vec = pca(diffs, dev)
    part = (var / var.sum()).cpu()
    offset = (mean.pow(2).sum() / (mean.pow(2).sum() + var.sum())).item()
    res["pca"] = {"variance_explained": part[:COMPONENTS].tolist(), "constant_offset_share": offset, "ends": []}
    lines += [f"\nc. PCA of the differences. A constant offset (the mean difference) holds {offset:.1%} of the squared difference norm. The rest is the variance split below.",
              "  Variance explained by components 1 to 20: " + " ".join(f"{v:.3f}" for v in part[:COMPONENTS].tolist()),
              f"  Top 5 together {part[:5].sum():.1%}, top 20 together {part[:COMPONENTS].sum():.1%}. Components needed for half the variance: {int((part.cumsum(0) < 0.5).sum()) + 1} of {len(part)}."]
    proj = torch.cat([(diffs[i:i + 100_000].to(dev, torch.float64) - mean) @ vec[:, :SHOWN] for i in range(0, n, 100_000)]).cpu()
    for c in range(SHOWN):
        by_source = [proj[source == s, c].mean().item() for s in range(len(names))]
        lines.append(f"  Component {c + 1} ({part[c]:.1%} of variance). Mean score on web {by_source[0]:+.2f}, on PubMed {by_source[1]:+.2f}. The sign of a component is arbitrary.")
        for label, top in (("high end", proj[:, c].topk(ENDS).indices), ("low end", (-proj[:, c]).topk(ENDS).indices)):
            lines.append(f"   {label}:")
            lines += [f"    {proj[j, c]:+7.1f} {names[int(source[j])]:<6} {context(tok, flat, int(where[j]), cc.SEQ)}" for j in top]
            res["pca"]["ends"].append({"component": c + 1, "end": label, "tokens": [tok.decode(flat[where[j]:where[j] + 1]) for j in top]})

    shares = {"main": [], "both": []}
    for item in cc.formula_items():
        x, _ = read(tok(chat(tok, item["prompt"]), add_special_tokens=False)["input_ids"])
        shares[item["set"]].append(sizes(x)[1].mean().item())
    res["formulas"] = {**shares, "gap": cc.mean_gap(np.array(shares["main"]), np.array(shares["both"]))}
    g = res["formulas"]["gap"]
    lines += ["\nd. Formula prompts: mean size of the difference (same measure as in a) over the tokens of each prompt",
              f"  {len(shares['main'])} formulas only MedGemma knew: mean {np.mean(shares['main']):.3f}. {len(shares['both'])} both knew: mean {np.mean(shares['both']):.3f}.",
              f"  Difference {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] (95% interval, resampling calculators)"]

    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "backslashreplace").decode())


if __name__ == "__main__":
    main()
