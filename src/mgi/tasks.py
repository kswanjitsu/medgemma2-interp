"""Step 1 tasks. Each item: id, cluster (for the bootstrap), prompt, and what is needed to grade it."""
import math
import random
import re
from collections import defaultdict

from . import calc

FINAL = "End with one line in exactly this form:\nFinal answer: <answer>"
CODE = (
    "Do not do the arithmetic yourself. Write one ```python block that computes the value with plain "
    "assignments, arithmetic and if statements, and stores the result in a variable named `answer`. "
    "Do not define functions. The block will be run for you."
)


def stratified(rows, key, n, seed=0):
    """Take turns across groups so no calculator dominates."""
    groups, rng = defaultdict(list), random.Random(seed)
    for r in rows:
        groups[r[key]].append(r)
    for g in groups.values():
        rng.shuffle(g)
    order, out = sorted(groups), []
    while len(out) < n and any(groups.values()):
        for k in order:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def medcalc_items(test, one_shot, n, condition):
    # Date and gestational age answers are left out: they need their own grader and the calculator is numbers only.
    rows = [r for r in test if str(r["Output Type"]).strip().lower() in ("decimal", "integer")]
    shots = {str(r["Calculator ID"]): r for r in one_shot}
    items = []
    for r in stratified(rows, "Calculator ID", n):
        cid, parts = str(r["Calculator ID"]), []
        if condition == "worked_example":
            s = shots[cid]
            if s["Patient Note"] == r["Patient Note"]:
                raise ValueError(f"Worked example leaks test item {r['Row Number']}")
            parts.append(
                f"Here is a solved example for a different patient.\n\nNote: {s['Patient Note']}\n\n"
                f"Question: {s['Question']}\n\nSolution: {s['Ground Truth Explanation']}\n"
                f"Final answer: {s['Ground Truth Answer']}\n\nNow solve this one.\n"
            )
        parts.append(f"Patient note: {r['Patient Note']}\n\nQuestion: {r['Question']}\n")
        parts.append(CODE if condition == "calculator" else f"Work step by step. {FINAL}")
        items.append({
            "id": f"medcalc-{r['Row Number']}", "cluster": cid, "prompt": "\n".join(parts),
            "grader": "code" if condition == "calculator" else "number",
            "low": float(r["Lower Limit"]), "high": float(r["Upper Limit"]),
        })
    return items


def gsm8k_items(rows, n):
    items = []
    for i, r in enumerate(list(rows)[:n]):
        gold = float(r["answer"].split("####")[1].replace(",", ""))
        items.append({"id": f"gsm8k-{i}", "cluster": str(i), "prompt": f"{r['question']}\n\nWork step by step. {FINAL}",
                      "grader": "number", "low": gold, "high": gold})
    return items


def medqa_items(rows, n):
    items = []
    for i, r in enumerate(list(rows)[:n]):
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(r["options"].items()))
        items.append({"id": f"medqa-{i}", "cluster": str(i),
                      "prompt": f"{r['question']}\n\n{opts}\n\nWork step by step, then answer with one letter. {FINAL}",
                      "grader": "letter", "gold": r["answer_idx"]})
    return items


def load_items(task, n):
    from datasets import load_dataset

    if task.startswith("medcalc_"):
        d = load_dataset("nsk7153/MedCalc-Bench-Verified")
        return medcalc_items(d["test"], d["one_shot"], n, task.removeprefix("medcalc_"))
    if task == "gsm8k":
        return gsm8k_items(load_dataset("openai/gsm8k", "main", split="test"), n)
    if task == "medqa":
        return medqa_items(load_dataset("GBaker/MedQA-USMLE-4-options", split="test"), n)
    raise SystemExit(f"Unknown task {task}")


TASKS = ["medcalc_direct", "medcalc_worked_example", "medcalc_calculator", "gsm8k", "medqa"]


def _final(text):
    hits = re.findall(r"final answer\W*?:\s*(.+)", text, flags=re.I)
    return hits[-1].replace("*", "").strip() if hits else None


def parse_number(text):
    """First number after the last 'Final answer:'. If the line has an '=', use the right side."""
    line = _final(text)
    if line is None:
        return None
    m = re.search(r"-?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", line.split("=")[-1].replace("\u2212", "-"))
    return float(m.group().replace(",", "")) if m else None


def grade(item, text):
    """Return (correct, status). Status separates wrong answers from unreadable ones."""
    if item["grader"] == "letter":
        line = _final(text)
        m = re.match(r"\W*(?:answer>\W*)?([A-D])\b", line or "")  # MedGemma often writes <answer>D</answer>
        return (m.group(1) == item["gold"], "ok") if m else (False, "no_answer")
    if item["grader"] == "code":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
        if not blocks:
            return False, "no_code"
        try:
            value = calc.run(blocks[-1])
        except calc.CalcError as err:
            return False, f"code_error: {err}"
    else:
        value = parse_number(text)
        if value is None:
            return False, "no_answer"
    low, high = sorted((item["low"], item["high"]))
    eps = 1e-6 * max(1.0, abs(low), abs(high))
    return (math.isfinite(value) and low - eps <= value <= high + eps), "ok"
