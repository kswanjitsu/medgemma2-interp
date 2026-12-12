"""Compare the two models and apply the gate written in PLAN.md."""
import argparse
import json

from mgi.paths import RESULTS
from mgi.stats import paired_gap
from mgi.tasks import TASKS


def read(path):
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="step1")
    p.add_argument("--base", default="gemma")
    p.add_argument("--tuned", default="medgemma")
    a = p.parse_args()
    root = RESULTS / a.tag
    cfgs = [json.loads((root / m / "settings.json").read_text()) for m in (a.base, a.tuned)]
    if cfgs[0] != cfgs[1]:
        raise SystemExit("The two models were run with different settings.")

    gate, complete = {}, True
    print(f"{'task':<24}{'n':>5}{a.base:>13}{a.tuned:>15}{'gap':>8}   97.5% CI         unreadable / cut off")
    for task in TASKS:
        paths = [root / m / f"{task}.jsonl" for m in (a.base, a.tuned)]
        if not all(x.exists() for x in paths):
            continue
        x, y = map(read, paths)
        if not x or x.keys() != y.keys():
            print(f"{task:<24} runs do not match yet ({len(x)} vs {len(y)} items)")
            complete = False
            continue
        ids = sorted(x)
        g, lo, hi = paired_gap([x[i]["correct"] for i in ids], [y[i]["correct"] for i in ids], [x[i]["cluster"] for i in ids])
        acc = [100 * sum(m[i]["correct"] for i in ids) / len(ids) for m in (x, y)]
        bad = [sum(m[i]["status"] != "ok" for i in ids) for m in (x, y)]
        cut = [sum(not m[i]["finished"] for i in ids) for m in (x, y)]
        print(f"{task:<24}{len(ids):>5}{acc[0]:>13.1f}{acc[1]:>15.1f}{g:>+8.1f}   [{lo:+.1f}, {hi:+.1f}]   {bad[0]},{bad[1]} / {cut[0]},{cut[1]}")
        if task in ("medcalc_direct", "medcalc_calculator"):
            clean = max(bad + cut) <= 0.1 * len(ids)
            if not clean:
                print("  Over 10% unreadable or cut off. This row does not count toward the gate.")
            gate[task] = (lo > 5, len(ids) >= 300 and clean)

    # PLAN.md: one clean row above 5 is enough to pass. Stopping needs both rows clean and neither above 5.
    if any(ok and clean for ok, clean in gate.values()):
        print("\nGate: PASS. Go to step 2.")
    elif len(gate) < 2 or not complete or not all(clean for _, clean in gate.values()):
        print("\nGate: not decided. Needs clean runs of the MedCalc gate tasks with at least 300 items.")
    else:
        print("\nGate: STOP. The gap did not reproduce. See PLAN.md.")


if __name__ == "__main__":
    main()
