"""Does each model know the formula when no patient is attached, and does swapping formulas move the score?

1. recall  each model writes the formula for every calculator in the step 1 questions, with no patient
2. apply   both models redo the same 300 patients, given Gemma's formulas, then given MedGemma's
3. report  scores, and grade.html where Karl marks each formula right or wrong without knowing who wrote it

run_formula.ps1 runs all three. Stop and rerun any time: finished items are skipped.
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np

from mgi.paths import RESULTS, setup

setup()
from mgi.stats import paired_gap
from mgi.tasks import FINAL, medcalc_items

OUT = RESULTS / "formula"
MODELS = ("gemma", "medgemma")


def recall_items(test, one_shot, ids):
    """One prompt per calculator. The question text never includes the patient note."""
    questions, names = defaultdict(Counter), {}
    for r in test:
        if f"medcalc-{r['Row Number']}" in ids:
            cid = str(r["Calculator ID"])
            questions[cid][r["Question"]] += 1
            names[cid] = r.get("Calculator Name") or f"Calculator {cid}"
    shots = {str(r["Calculator ID"]): r for r in one_shot}
    return [{
        "id": cid, "cluster": cid, "name": names[cid], "question": q.most_common(1)[0][0],
        "reference": shots[cid]["Ground Truth Explanation"],
        "prompt": f"A clinician will ask you this about a patient:\n\n{q.most_common(1)[0][0]}\n\n"
                  "There is no patient yet, so do not calculate anything. Write the complete formula or scoring rule you would "
                  "use. Include every variable with its units, every constant, and the points for each item if it is a score. "
                  "Write only the formula or rule.",
    } for cid, q in sorted(questions.items(), key=lambda x: int(x[0]))]


def apply_items(test, one_shot, formulas, ids):
    """The step 1 plain prompt with a formula placed in front. Only the formula differs between runs."""
    items = [x for x in medcalc_items(test, one_shot, len(ids), "direct")]
    if {x["id"] for x in items} != ids:
        raise SystemExit("These are not the same questions as step 1.")
    for x in items:
        x["prompt"] = f"Use this formula or scoring rule.\n\n{formulas[x['cluster']].strip()}\n\n{x['prompt']}"
    assert all(x["prompt"].endswith(FINAL) for x in items)
    return items


def read(path):
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def step1(model, task="medcalc_direct"):
    for tag in ("step1_regraded", "step1"):
        rows = read(RESULTS / tag / model / f"{task}.jsonl")
        if rows:
            return rows
    raise SystemExit("Run step 1 first.")


def medcalc():
    from datasets import load_dataset

    d = load_dataset("nsk7153/MedCalc-Bench-Verified")
    return list(d["test"]), list(d["one_shot"])


def run(a):
    from mgi.models import load
    from run_eval import run_items

    OUT.mkdir(parents=True, exist_ok=True)
    ids, (test, shots) = set(step1("gemma")), medcalc()
    cards = recall_items(test, shots, ids)
    jobs = []
    if a.stage == "recall":
        jobs = [(OUT / f"{a.model}_recall.jsonl", cards, f"{a.model} writes formulas", lambda item, text: (None, "ok"))]
    else:
        for source in MODELS:
            said = read(OUT / f"{source}_recall.jsonl")
            if set(said) != {x["id"] for x in cards}:
                raise SystemExit(f"{source} has not finished writing its formulas.")
            items = apply_items(test, shots, {k: v["output"] for k, v in said.items()}, ids)
            jobs.append((OUT / f"{a.model}_with_{source}.jsonl", items, f"{a.model} using {source} formulas", None))
    todo = []
    for path, items, label, grader in jobs:
        done = read(path)
        items = [x for x in items if x["id"] not in done][:a.limit]
        if items:
            todo.append((path, items, label, grader))
    if not todo:
        return print(f"{a.model} {a.stage}: already done")
    model, tok = load(a.model, a.gpu)
    for path, items, label, grader in todo:
        run_items(model, tok, items, path, a, label, **({"grader": grader} if grader else {}))


def table(runs):
    """runs: name -> {id: row}. All runs must hold the same questions."""
    ids = sorted(runs["gemma plain"])
    if any(set(r) != set(ids) for r in runs.values()):
        raise SystemExit("Some runs are not finished.")
    ok = {k: np.array([r[i]["correct"] for i in ids], float) for k, r in runs.items()}
    clusters = [runs["gemma plain"][i]["cluster"] for i in ids]
    out = [f"{'':<34}{'% right':>8}{'unreadable':>12}{'cut off':>9}"]
    for k, r in runs.items():
        out.append(f"{k:<34}{100 * ok[k].mean():>8.1f}{sum(x['status'] != 'ok' for x in r.values()):>12}{sum(not x['finished'] for x in r.values()):>9}")
    out.append("\nDifferences in points, 95% interval")
    for label, lo, hi in (
        ("MAIN: Gemma, MedGemma's formulas vs its own", "gemma + gemma formulas", "gemma + medgemma formulas"),
        ("MedGemma, its own formulas vs Gemma's", "medgemma + gemma formulas", "medgemma + medgemma formulas"),
        ("Gemma, writing its formula first vs plain", "gemma plain", "gemma + gemma formulas"),
        ("MedGemma, writing its formula first vs plain", "medgemma plain", "medgemma + medgemma formulas"),
        ("MedGemma vs Gemma, both using MedGemma's", "gemma + medgemma formulas", "medgemma + medgemma formulas"),
    ):
        g, a, b = paired_gap(ok[lo], ok[hi], clusters, level=0.95)
        out.append(f"{label:<48}{g:>+6.1f}   [{a:+.1f}, {b:+.1f}]")
    return "\n".join(out)


def by_grade(grades, key, plain):
    """Karl's marks against the step 1 plain scores."""
    out = ["\nPlain score, split by whether the model wrote the right formula with no patient"]
    for m in MODELS:
        marks = {c: grades.get(c, {}).get(next(s for s in "AB" if key[c][s] == m)) for c in key}
        for mark in ("right", "wrong", "unsure"):
            cs = {c for c, v in marks.items() if v == mark}
            rows = [r for r in plain[m].values() if r["cluster"] in cs]
            if rows:
                out.append(f"{m:<10}{mark:<8}{len(cs):>3} calculators   {100 * sum(r['correct'] for r in rows) / len(rows):5.1f}% right on {len(rows)} patients")
        if None in marks.values():
            out.append(f"{m:<10}not marked yet: {sum(v is None for v in marks.values())}")
    return "\n".join(out)


def sides(cid):
    flip = random.Random(f"formula-blind-{cid}").random() < 0.5
    return {"A": MODELS[flip], "B": MODELS[not flip]}


def page():
    """Writes grade.html. Needs only the formulas, so it works while the patients are still running."""
    said = {m: read(OUT / f"{m}_recall.jsonl") for m in MODELS}
    cards = recall_items(*medcalc(), set(step1("gemma")))
    key = {c["id"]: sides(c["id"]) for c in cards}
    data = [{"id": c["id"], "name": c["name"], "question": c["question"], "reference": c["reference"],
             **{s: said[key[c["id"]][s]][c["id"]]["output"] for s in "AB"}} for c in cards]
    (OUT / "grade.html").write_text(PAGE.replace("DATA", json.dumps(data).replace("</", "<\\/"), 1), encoding="utf-8")
    return key


def report():
    runs = {f"{m} plain": step1(m) for m in MODELS}
    runs |= {f"{m} + {s} formulas": read(OUT / f"{m}_with_{s}.jsonl") for m in MODELS for s in MODELS}
    runs |= {f"{m} worked example": step1(m, "medcalc_worked_example") for m in MODELS}
    text = table(runs)
    key = page()
    grades = OUT / "formula_grades.json"
    if grades.exists():
        text += "\n" + by_grade(json.loads(grades.read_text(encoding="utf-8")), key, {m: runs[f"{m} plain"] for m in MODELS})
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    if not grades.exists():
        print(f"\nNext: open {OUT / 'grade.html'}, mark the formulas, and save formula_grades.json in {OUT}. Then rerun the report.")


PAGE = r"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Formula check</title>
<link rel=stylesheet href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"><script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script><script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--ink:#1c2226;--mute:#5d6870;--line:#d9dee2;--acc:#0b6b5e}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--card:#1d2326;--ink:#e6eaec;--mute:#9aa6ad;--line:#333c41;--acc:#5cc9b5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1500px;margin:auto;padding:16px}
h1{font-size:1.3rem;margin:0}h2{font-size:1.05rem;margin:0 0 8px}p{margin:6px 0;color:var(--mute);max-width:90ch}.top,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.texts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
.scroll{white-space:pre-wrap;overflow:auto;height:46vh;overflow-wrap:anywhere;margin-bottom:10px}@media(max-width:900px){.texts{grid-template-columns:minmax(0,1fr)}.scroll{height:auto;max-height:56vh}}
textarea{font:inherit;width:100%;min-height:4.5em;margin-top:10px;padding:8px;resize:vertical;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}select,button{font:inherit;padding:6px 12px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;cursor:pointer;max-width:100%}button[aria-pressed=true],.main{background:var(--acc);color:var(--card);border-color:var(--acc)}</style></head><body><main>
<div class=top><h1>Formula check</h1><button id=prev>Back</button><select id=v aria-label=Calculator></select><button id=next>Next</button><span id=n></span><button class=main id=save>Download my marks</button></div>
<p>Right means a clinician who followed it exactly would get the right answer to the question. A wrong constant, unit or point value makes it wrong. Models are hidden and swap sides. The reference is MedCalc's worked answer for another patient. If you think the reference is wrong, go with your own judgment. Work saves in this browser as you go.</p>
<p id=q style="color:var(--ink)"></p>
<div class=texts><div class=box><h2>Reference</h2><div class=scroll id=r></div></div><div class=box><h2>Formula A</h2><div class=scroll id=A></div><div class=row id=mA></div><textarea id=cA aria-label='Why, formula A' placeholder='Why? (optional)'></textarea></div><div class=box><h2>Formula B</h2><div class=scroll id=B></div><div class=row id=mB></div><textarea id=cB aria-label='Why, formula B' placeholder='Why? (optional)'></textarea></div></div></main><script>
const D=DATA,K='formula-marks-v1',$=i=>document.getElementById(i);let S={};try{S=JSON.parse(localStorage.getItem(K))||{}}catch{}
D.forEach(d=>{S[d.id]??={};$('v').append(new Option(d.name,d.id))});
function count(){$('n').textContent=D.filter(d=>S[d.id].A&&S[d.id].B).length+' of '+D.length+' done'}
function show(i,t){$(i).textContent=t.replace(/\*\*/g,'').replace(/^#+ /gm,'');$(i).scrollTop=0;if(window.renderMathInElement)try{renderMathInElement($(i),{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false},{left:'\\(',right:'\\)',display:false},{left:'\\[',right:'\\]',display:true}],throwOnError:false})}catch{}}
function marks(d,s){$('m'+s).replaceChildren(...['right','wrong','unsure'].map(x=>{const b=document.createElement('button');b.textContent=x[0].toUpperCase()+x.slice(1);b.setAttribute('aria-pressed',S[d.id][s]===x);b.onclick=()=>{S[d.id][s]=x;try{localStorage.setItem(K,JSON.stringify(S))}catch{}marks(d,s);count()};return b}))}
function draw(){const d=D[$('v').selectedIndex];$('q').textContent=d.question;show('r',d.reference);for(const s of'AB'){show(s,d[s]);marks(d,s);$('c'+s).value=S[d.id]['why'+s]||''}count()}
function go(k){$('v').selectedIndex=Math.min(D.length-1,Math.max(0,$('v').selectedIndex+k));draw()}
for(const s of'AB')$('c'+s).oninput=e=>{S[D[$('v').selectedIndex].id]['why'+s]=e.target.value;try{localStorage.setItem(K,JSON.stringify(S))}catch{}};$('v').onchange=draw;$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(S,null,1)],{type:'application/json'}));a.download='formula_grades.json';a.click()};
addEventListener('load',draw);draw()</script></body></html>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["recall", "apply", "page", "report"])
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--gpu")
    p.add_argument("--limit", type=int, help="only this many items per run, for a quick test")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    a = p.parse_args()
    a.thinking = False
    if a.stage == "page":
        page()
        return print("Open", OUT / "grade.html")
    if a.stage == "report":
        return report()
    if not a.model:
        p.error("--model is needed")
    run(a)


if __name__ == "__main__":
    main()
