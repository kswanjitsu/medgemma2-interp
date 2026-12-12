"""Draws Figures 3 and 4 of the MedGemma 2 paper (OSF update 8).

python make_paper_figures_3_4.py [results_dir] [out_dir]
results_dir defaults to ../../results relative to this file (the repo's results folder).
Figure 3 uses the numbers printed by the registered update 8 report (results/logs/update8_report.log).
Figure 4 reads results/components/single.jsonl and topk.jsonl.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
results = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1] / "results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
GREY, BLUE, ORANGE = "#7a7a7a", "#0b5fa5", "#c2571a"


def letter(ax, s, dx):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def figure3():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 3.0), gridspec_kw={"wspace": 0.36, "width_ratios": [1.2, 1]})
    names = ["Gemma 4\nplain", "MedGemma 2\nplain", "Gemma 4\nits own formulas", "Gemma 4\nMedGemma 2's formulas"]
    vals = [38.7, 55.3, 30.7, 48.3]; cols = [GREY, BLUE, GREY, GREY]; ys = [3.6, 2.6, 1.0, 0.0]
    for y, v, c in zip(ys, vals, cols):
        a.plot([0, v], [y, y], color="#bbbbbb", lw=1.2, zorder=1)
        a.scatter([v], [y], s=34, color=c, zorder=3)
        a.text(v + 1.6, y, f"{v:.1f}", ha="left", va="center", fontsize=7, color="#333333")

    def bracket(y0, y1, x, text):
        a.plot([x - 1.2, x, x, x - 1.2], [y0, y0, y1, y1], color="#555555", lw=0.8)
        a.text(x + 1.4, (y0 + y1) / 2, text, ha="left", va="center", fontsize=7, color="#333333")

    bracket(3.6, 2.6, 66, "+16.7\n(7.5 to 26.1)")
    bracket(1.0, 0.0, 66, "+17.7\n(8.1 to 27.8)")
    a.set_yticks(ys); a.set_yticklabels(names); a.set_ylim(-0.6, 4.2); a.set_xlim(0, 88); a.set_xticks([0, 20, 40, 60])
    a.set_xlabel("Correct (%)"); a.set_title("With thinking on, the lead and the\nformula effect both hold")
    a.axhline(1.8, color="#dddddd", lw=0.8, zorder=0)
    budgets = [2048, 4096, 8192, 16384]
    b.plot(budgets, [38.7] * 4, color=GREY, lw=1.6, marker="o", ms=5)
    b.plot(budgets, [6.3, 19.0, 47.0, 55.3], color=BLUE, lw=1.6, marker="o", ms=5)
    b.set_xscale("log", base=2); b.set_xticks(budgets); b.set_xticklabels(["2k", "4k", "8k", "16k"]); b.minorticks_off()
    b.set_xlim(1700, 40000); b.set_ylim(0, 74); b.set_yticks([0, 20, 40, 60])
    b.set_xlabel("Answer finished within (new tokens)"); b.set_ylabel("Correct (%)")
    b.set_title("MedGemma 2's lead needs\nlong answers")
    b.text(18400, 55.3, "MedGemma 2", color=BLUE, fontsize=8, va="center"); b.text(18400, 38.7, "Gemma 4", color="#555555", fontsize=8, va="center")
    b.text(1900, 63, "median tokens per answer:\nMedGemma 2 6,432, Gemma 4 1,212", fontsize=7, color="#333333", va="bottom")
    letter(a, "a", -0.42); letter(b, "b", -0.24)
    fig.savefig(out / "fig3_thinking_on.png")
    return fig


def rec(x, score):
    h, d = x["clean"]["gemma"], x["clean"]["medgemma"]
    return (score - h) / (d - h)


def boot(mat, rng):
    """Mean over calculators (rows) with a 95% interval from 10,000 resamples of calculators."""
    mat = np.asarray(mat, float); n = mat.shape[0]
    bs = mat[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    return mat.mean(axis=0), np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def figure4():
    rng = np.random.default_rng(0)
    src = results / "components"
    singles = [x for x in map(json.loads, open(src / "single.jsonl")) if x["set"] == "main"]
    tops = [x for x in map(json.loads, open(src / "topk.jsonl")) if x["set"] == "main"]
    layers = list(range(42))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.9, 3.0), gridspec_kw={"wspace": 0.34, "width_ratios": [1.3, 1]})
    a.axvspan(23.5, 41.5, color="#f1f1f1", zorder=0)
    a.axhline(0, color="#999999", lw=0.6)
    for part, col in (("mlp", BLUE), ("self_attn", ORANGE)):
        get = lambda cond: np.array([[next(rec(x, r["score"]) for r in x["rows"] if r["layer"] == l and r["part"] == part and r["cond"] == cond)
                                      for l in layers] for x in singles])
        m, lo, hi = boot(get("swap"), rng)
        a.fill_between(layers, 100 * lo, 100 * hi, color=col, alpha=0.18, lw=0)
        a.plot(layers, 100 * m, color=col, lw=1.4, marker="o", ms=2.5)
        a.plot(layers, 100 * get("random").mean(axis=0), color=col, lw=0.9, ls=":")
    a.set_xlim(-1, 42); a.set_ylim(-28, 96); a.set_yticks([-20, 0, 20, 40, 60, 80]); a.set_xticks([0, 10, 20, 30, 40])
    a.set_xlabel("Layer whose output was replaced"); a.set_ylabel("Advantage restored (%)")
    a.set_title("Many single MLP outputs restore\nmuch of the advantage")
    a.text(0, 88, "MLP output", color=BLUE, fontsize=8, va="center"); a.text(0, 78, "Attention output", color=ORANGE, fontsize=8, va="center")
    a.text(0, 64, "dotted: random direction\nof the same length", color="#555555", fontsize=7, va="center")
    a.text(32.5, 86, "layers 24 to 41 reuse\nkeys and values", fontsize=7, color="#666666", ha="center", va="center")
    jit = np.linspace(-0.16, 0.16, 20)
    for p, k in enumerate([1, 5, 10, 20]):
        top = np.array([[next(rec(x, r["score"]) for r in x["rows"] if r["k"] == k and r["kind"] == "top")] for x in tops])
        m, lo, hi = boot(top, rng)
        rand = np.array([[next(rec(x, r["score"]) for r in x["rows"] if r["k"] == k and r["kind"] == "random" and r["j"] == j)
                          for j in range(20)] for x in tops]).mean(axis=0)
        b.scatter(p + 0.14 + jit, 100 * rand, s=9, color="#b5b5b5", zorder=2, lw=0)
        b.plot([p - 0.06, p + 0.34], [100 * np.median(rand)] * 2, color="#555555", lw=1.4, zorder=3)
        b.errorbar([p - 0.22], [100 * m[0]], yerr=[[100 * (m[0] - lo[0])], [100 * (hi[0] - m[0])]], fmt="o", color=BLUE, ms=5, lw=1.2, zorder=4)
    b.axhline(50, color="#999999", lw=0.6, ls="--"); b.text(3.62, 50, "50%\nbar", fontsize=7, color="#666666", va="center", ha="left")
    b.set_xticks([0, 1, 2, 3]); b.set_xticklabels(["1", "5", "10", "20"]); b.set_xlim(-0.6, 4.2); b.set_ylim(-50, 100); b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("Number of components patched together"); b.set_ylabel("Advantage restored (%)")
    b.set_title("The top components beat random\nsets by a narrow margin")
    b.text(-0.5, -34, "top k (ranked with the\ncalculator left out)", color=BLUE, fontsize=7, va="center")
    b.text(2.25, -34, "20 random sets of k\n(line: median)", color="#555555", fontsize=7, va="center")
    letter(a, "a", -0.15); letter(b, "b", -0.2)
    fig.savefig(out / "fig4_component_patching.png")
    return fig


if __name__ == "__main__":
    figure3(); figure4(); plt.close("all")
