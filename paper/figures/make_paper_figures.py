"""Draws Figures 1 and 2 of the MedGemma 2 paper.

python make_paper_figures.py [results_dir] [out_dir]
results_dir defaults to ../../results relative to this file (the repo's results folder).
Figure 1 uses the registered and step 1 numbers reported in the paper; Figure 2 reads
results/swap/recovery.csv and results/knowledge/recovery.csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
results = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1] / "results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
GREY, BLUE, LIGHT, ORANGE = "#7a7a7a", "#0b5fa5", "#7aa6c9", "#c2571a"


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def figure1():
    cond = ["Plain", "Worked\nexample", "GSM8K", "MedQA"]
    gem, med = [35.3, 82.7, 92.3, 75.7], [50.3, 79.7, 94.0, 79.0]
    gap = ["+15.0\n(5.3 to 25.3)", "-3.0\n(-8.3 to 2.0)", "+1.7\n(-1.3 to 4.7)", "+3.3\n(-2.0 to 8.7)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.42, "width_ratios": [1.25, 1]})
    for i in range(4):
        a.plot([i, i], [gem[i], med[i]], color="#bbbbbb", lw=1.2, zorder=1)
        a.text(i, max(gem[i], med[i]) + 5, gap[i], ha="center", va="bottom", fontsize=7, color="#333333")
    a.scatter(range(4), gem, s=28, color=GREY, zorder=3)
    a.scatter(range(4), med, s=28, color=BLUE, zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels(cond); a.set_xlim(-0.6, 3.6); a.set_ylim(0, 118); a.set_yticks([0, 25, 50, 75, 100])
    a.set_ylabel("Correct (%)"); a.set_title("The lead closes with a worked example")
    a.text(-0.45, 14, "MedGemma 2", color=BLUE, fontsize=8, va="center"); a.text(-0.45, 5, "Gemma 4", color="#555555", fontsize=8, va="center")
    a.axvline(1.5, color="#dddddd", lw=0.8, zorder=0)
    a.text(0.5, -0.25, "clinical calculation", transform=a.get_xaxis_transform(), ha="center", fontsize=7, color="#666666")
    a.text(2.5, -0.25, "controls", transform=a.get_xaxis_transform(), ha="center", fontsize=7, color="#666666")
    b.plot([0, 1], [32.3, 49.7], color=GREY, lw=1.6, marker="o", ms=5); b.plot([0, 1], [33.7, 49.3], color=BLUE, lw=1.6, marker="o", ms=5)
    b.set_xticks([0, 1]); b.set_xticklabels(["Gemma 4's\nformulas", "MedGemma 2's\nformulas"]); b.set_xlim(-0.45, 1.75); b.set_ylim(0, 70); b.set_yticks([0, 20, 40, 60])
    b.set_ylabel("Correct (%)"); b.set_title("With the same formulas the models tie")
    b.text(1.08, 51.5, "MedGemma 2 answering", color=BLUE, fontsize=7, va="center"); b.text(1.08, 46.5, "Gemma 4 answering", color="#555555", fontsize=7, va="center")
    b.text(0.5, 60, "Gemma 4: +17 points\n(95% CI 7.1 to 28.4)", ha="center", va="bottom", fontsize=7, color="#333333")
    letter(a, "a", -0.2); letter(b, "b", -0.26)
    fig.savefig(out / "fig1_gap_and_formula_swap.png"); plt.close(fig)


def figure2():
    sw = pd.read_csv(results / "swap" / "recovery.csv"); kn = pd.read_csv(results / "knowledge" / "recovery.csv")
    main = sw[(sw.set == "main") & (sw.host == "gemma")].sort_values("layer"); both = sw[(sw.set == "both") & (sw.host == "gemma")].sort_values("layer")
    w = kn[(kn.set == "main") & (kn.kind == "weight")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.40})
    a.axhline(0, color="#cccccc", lw=0.6, zorder=0); a.axhline(1, color="#cccccc", lw=0.6, zorder=0); a.axvspan(22.5, 41.5, color="#f2f2f2", zorder=-1, lw=0)
    a.fill_between(main.layer, main.low, main.high, color=BLUE, alpha=0.18, lw=0)
    a.plot(both.layer, both.swap, color=LIGHT, lw=1.2, marker="o", ms=2); a.plot(main.layer, main.swap, color=BLUE, lw=1.6, marker="o", ms=2.5)
    a.plot(main.layer, main.generic, color="#8a8a8a", lw=1.1, ls="--")
    a.set_xlabel("Layer patched"); a.set_ylabel("Share of advantage recovered"); a.set_xlim(-1, 42); a.set_ylim(-0.14, 1.42)
    a.set_xticks([0, 10, 20, 30, 41]); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a.set_title("Recovery builds over layers 10 to 21")
    a.text(0, 1.33, "Formulas only MedGemma 2 knew", color=BLUE, fontsize=8, va="center"); a.text(0, 1.21, "Formulas both models knew", color="#4f84ad", fontsize=8, va="center")
    a.text(0, 1.09, "Generic shift control", color="#666666", fontsize=8, va="center")
    total = {}
    for part, c in (("mlp", BLUE), ("self_attn", ORANGE)):
        d = w[(w.part == part) & (w.layer >= 0)].sort_values("layer"); total[part] = w[(w.part == part) & (w.layer == -1)].swap.iloc[0]
        b.fill_between(d.layer, d.low, d.high, color=c, alpha=0.18, lw=0); b.plot(d.layer, d["random"], color=c, lw=0.9, ls=":"); b.plot(d.layer, d.swap, color=c, lw=1.4, marker="o", ms=2.2)
    b.axhline(0, color="#cccccc", lw=0.6, zorder=0); b.set_xlabel("Layer whose weights were swapped"); b.set_ylabel("Share of advantage recovered")
    b.set_xlim(-1, 42); b.set_xticks([0, 10, 20, 30, 41]); b.set_ylim(-0.145, 0.21); b.set_yticks([-0.1, 0, 0.1]); b.set_title("No single layer of weights carries it")
    b.text(0, 0.192, f"MLP weights (all layers at once: {total['mlp']:.2f})", color=BLUE, fontsize=8, va="center")
    b.text(0, 0.166, f"Attention weights (all at once: {total['self_attn']:.2f})", color=ORANGE, fontsize=8, va="center")
    b.text(0, 0.140, "Dotted: random noise of the same size", color="#666666", fontsize=7, va="center")
    letter(a, "a", -0.24); letter(b, "b", -0.24)
    fig.savefig(out / "fig2_recovery_by_layer.png"); plt.close(fig)


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    figure1(); figure2()
    print("wrote", out / "fig1_gap_and_formula_swap.png", "and", out / "fig2_recovery_by_layer.png")
