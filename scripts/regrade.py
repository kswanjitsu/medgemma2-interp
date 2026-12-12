"""Grade saved answers again with the current grader. No model is run and the original files are not changed.

python scripts/regrade.py --tag step1      writes results/step1_regraded
"""
import argparse
import json
import os
import shutil
from pathlib import Path

from mgi.paths import RESULTS, load_yaml, setup

setup()
from mgi.tasks import TASKS, grade, load_items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="step1")
    a = p.parse_args()
    src, dst = RESULTS / a.tag, RESULTS / f"{a.tag}_regraded"
    models = [m for m in ("gemma", "medgemma") if (src / m).exists()]
    for m in models:
        (dst / m).mkdir(parents=True, exist_ok=True)
        shutil.copy(src / m / "settings.json", dst / m)
        cache = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + load_yaml("models.yaml")[m]["repo"].replace("/", "--"))
        ref = cache / "refs" / "main"
        print(f"{m} revision: {ref.read_text().strip() if ref.exists() else 'not found'}")
    for task in TASKS:
        for m in models:
            path = src / m / f"{task}.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            items = {x["id"]: x for x in load_items(task, len(rows))}
            gained = lost = 0
            for r in rows:
                old = r["correct"]
                r["correct"], r["status"] = grade(items[r["id"]], r["output"])
                gained += r["correct"] and not old
                lost += old and not r["correct"]
            (dst / m / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            print(f"{m} {task}: {gained} newly right, {lost} newly wrong")


if __name__ == "__main__":
    main()
