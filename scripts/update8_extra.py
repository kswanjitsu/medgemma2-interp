"""Exploratory, not registered: three more paired differences from the saved update 8 answers. No model runs.

Reads the answers the registered report read and uses its gap function unchanged (95% interval, 10,000 resamples
of calculators). Written after the registered results were seen.

python scripts/update8_extra.py --out D:\\medgemma-interp\\results\\update8
"""
import argparse
from pathlib import Path

import thinking_rerun as t

GAPS = [("(a) Gemma, MedGemma's formulas minus plain", "gemma_plain", "gemma_with_medgemma"),
        ("(b) MedGemma plain minus Gemma, MedGemma's formulas", "gemma_with_medgemma", "medgemma_plain"),
        ("(c) Gemma, own formulas minus plain", "gemma_plain", "gemma_with_gemma")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(t.OUT))
    out = Path(p.parse_args().out)
    if "dry_run" in out.parts:
        raise SystemExit("Dry run output is kept but never scored.")
    runs = {}
    for f in sorted(out.glob("*.jsonl")):  # as in the registered report: this folder only, parts of a run joined
        runs.setdefault(f.name.split(".")[0], {}).update(t.fc.read(f))
    text = ["EXPLORATORY, NOT REGISTERED. Chosen after the registered update 8 results were seen. No correction for multiple comparisons.",
            "Thinking on, the 300 MedCalc questions of update 8. Differences in points, 95% interval, 10,000 resamples of calculators.",
            "% right: " + ", ".join(f"{k} {100 * sum(x['correct'] for x in runs[k].values()) / len(runs[k]):.1f}"
                                    for k in ("gemma_plain", "gemma_with_gemma", "gemma_with_medgemma", "medgemma_plain")), ""]
    text += [t.gap(label, runs[lo], runs[hi]) for label, lo, hi in GAPS]
    text = "\n".join(text)
    (out / "exploratory_gaps.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
