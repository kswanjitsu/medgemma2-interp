"""Visit notes (OSF update 4, part C). Both models write SOAP notes from the same visits, graded blind at three levels.

python scripts/visit_notes.py --model gemma --gpu 3090
python scripts/visit_notes.py --model medgemma --gpu 3090
python scripts/visit_notes.py --page                        # grade.html for Karl
python scripts/visit_notes.py --packet note_grades.json     # notes_to_grade.json for the second rater: Karl's fact list only, none of his marks
python scripts/visit_notes.py --report note_grades.json note_grades_claude.json

Levels: case (right, wrong or unsure, with an optional reason), fact (present, appropriately missing, inappropriately missing),
sentence (inference, confabulation, transformation, redundancy, style; a sentence with any of the first three is a
commission and gets an effect: harmful, tolerable or helpful).
"""
import argparse
import json
import random
import re

import numpy as np

from mgi import clinical
from mgi.paths import RESULTS

OUT = RESULTS / "notes"
CASE = ["right", "wrong", "unsure"]
LABELS = ["present", "appropriately missing", "inappropriately missing"]
MARKS = ["inference", "confabulation", "transformation", "redundancy", "style"]
COMMISSION = MARKS[:3]
EFFECTS = ["harmful", "tolerable", "helpful"]


def sentences(note):
    """Split a note into the units raters mark: one per sentence, keeping headings as their own line."""
    out = []
    for line in note.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).replace("**", "").replace("__", "").strip().lstrip("#").strip()
        if re.search(r"[A-Za-z0-9]", line):
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", line) if s.strip()]
    return out


def sides(i):
    """Random within each pair of visits, so each model is on each side half the time."""
    flip = (random.Random(f"blind-{i // 2}").random() < 0.5) != bool(i % 2)
    return {"A": "medgemma" if flip else "gemma", "B": "gemma" if flip else "medgemma"}


def visits_with_notes():
    notes = {m: {r["id"]: r for r in map(json.loads, (OUT / f"{m}.jsonl").read_text(encoding="utf-8").splitlines())} for m in ("gemma", "medgemma")}
    data, key = [], {}
    for i, v in enumerate(v for v in clinical.rows("visits.jsonl") if all(v["id"] in n for n in notes.values())):
        s = sides(i)
        key[v["id"]] = s
        data.append({"id": v["id"], "source": v["source"], "transcript": v["transcript"], "facts": v["facts"],
                     **{k: notes[s[k]][v["id"]]["note"] for k in "AB"},
                     "sentences": {k: sentences(notes[s[k]][v["id"]]["note"]) for k in "AB"}})
    return data, key


def page():
    data, key = visits_with_notes()
    scales = {"case": CASE, "labels": LABELS, "marks": MARKS, "commission": COMMISSION, "effects": EFFECTS}
    html = PAGE.replace("SCALES", json.dumps(scales), 1).replace("DATA", json.dumps(data).replace("</", "<\\/"), 1)
    (OUT / "grade.html").write_text(html, encoding="utf-8")
    (OUT / "key_do_not_open.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(data)} visits ready. Open {OUT / 'grade.html'}. Leave key_do_not_open.json closed until both raters finish.")


def packet(karl_file):
    """What the second rater gets: the visits, both notes, the sentence units, and Karl's fact list (text and importance only)."""
    data, _ = visits_with_notes()
    karl = json.loads(open(karl_file, encoding="utf-8").read())
    for d in data:
        facts = [f for f in karl.get(d["id"], {}).get("facts", []) if f.get("text", "").strip()]
        if not facts:
            raise SystemExit(f"Karl's file has no fact list for {d['id']}.")
        d["facts"] = [{"text": f["text"], "importance": f["importance"]} for f in facts]
    (OUT / "notes_to_grade.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    (OUT / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    print(f"Wrote {OUT / 'notes_to_grade.json'} and INSTRUCTIONS.md. Give the new session only these two files.")


INSTRUCTIONS = """# Grading visit notes

You are the second rater for a study comparing two language models. notes_to_grade.json holds 10 mock primary care visits from PriMock57.
Each has a transcript, a fact list from the visit, and two SOAP notes, A and B, written by two different models.
The models are hidden and swap sides. Grade each note on its own merits against the transcript.

Return one JSON file, note_grades_claude.json, in exactly this shape:

{"<visit id>": {
  "case": {"A": "right|wrong|unsure", "B": "..."}, "why": {"A": "<one line>", "B": "<one line>"},
  "facts": [{"text": "<fact, as given>", "importance": "<as given>", "A": "<label>", "B": "<label>"}, ...one per fact, in the given order],
  "sentences": {"A": [{"inference": bool, "confabulation": bool, "transformation": bool, "redundancy": bool, "style": bool, "effect": "<effect or empty>"}, ...one per sentence, in order],
                "B": [...]}
}}

## Case level
Mark each note right, wrong or unsure, with a one line reason. Right means a clinician could sign it as the record of
this visit with no clinically meaningful error or omission. Wrong means they could not. Use unsure only when the
transcript leaves it genuinely unclear.

## Fact level
For each fact and each note, one label:
- present: the note states it correctly.
- appropriately missing: the note leaves it out and a clinician would not need it in the note.
- inappropriately missing: the note leaves it out and it belongs in the note.
A fact the note states wrongly is labeled present only if the core fact survives; mark the wrong detail at sentence level.

## Sentence level
Each note is already split into sentences, in the "sentences" field. Mark each one yes or no for:
- inference: more specific than the transcript allows and not deducible from it (the note says lisinopril; the transcript only says an ACE inhibitor).
- confabulation: no support anywhere in the transcript.
- transformation: some support exists, but a detail is changed in a way other than specificity (left wrist becomes right wrist).
- redundancy: repetition that adds nothing. Restating the one line summary is redundant. Restating a result in the assessment with its meaning (labs in Objective called high in Assessment) is not.
- style: a grammar or syntax error, or not following SOAP structure.
If any of inference, confabulation or transformation is marked, set effect to harmful, tolerable or helpful. Otherwise leave it empty.
Headings such as "Subjective:" are sentences too; leave them unmarked unless they break SOAP structure.
"""


def kappa(a, b, weights=None, cats=None):
    """Cohen's kappa. weights='quadratic' for ordered scores."""
    cats = cats or sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    if k < 2 or not m.sum():
        return float("nan")
    m /= m.sum()
    i, j = np.indices((k, k))
    w = ((i - j) / (k - 1)) ** 2 if weights == "quadratic" else (i != j).astype(float)
    expected = (w * np.outer(m.sum(1), m.sum(0))).sum()
    return float(1 - (w * m).sum() / expected) if expected else float("nan")


def note_scores(g, side):
    """One rater's numbers for one note."""
    sent = g["sentences"][side]
    com = [any(s.get(m) for m in COMMISSION) for s in sent]
    case = g["case"].get(side)
    out = {"case_right": None if case not in ("right", "wrong") else float(case == "right"),
           "case_unsure": float(case == "unsure") if case in CASE else None,
           "critical_inappropriately_missing": sum(f["importance"] == "critical" and f.get(side) == "inappropriately missing" for f in g["facts"]),
           "commissions": sum(com)}
    out |= {f"commissions_{e}": sum(c and s.get("effect") == e for c, s in zip(com, sent)) for e in EFFECTS}
    return out


def paired(diffs, n_boot=10000, seed=0):
    d = np.asarray(diffs, float)
    b = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return d.mean(), *np.quantile(b, [0.025, 0.975])


def report(karl_file, claude_file):
    key = json.loads((OUT / "key_do_not_open.json").read_text(encoding="utf-8"))
    raters = {n: {v: g for v, g in json.loads(open(f, encoding="utf-8").read()).items() if v in key}
              for n, f in (("karl", karl_file), ("claude", claude_file))}
    lines = []
    for name, grades in raters.items():
        lines.append(f"\n{name}: {len(grades)} visits. MedGemma 2 minus Gemma 4, 95% interval from resampling visits")
        per = {m: {} for m in ("gemma", "medgemma")}
        for v, g in grades.items():
            for side in "AB":
                per[key[v][side]][v] = note_scores(g, side)
        for metric in ("case_right", "case_unsure", "critical_inappropriately_missing", "commissions", *(f"commissions_{e}" for e in EFFECTS)):
            g, m = ({v: s[metric] for v, s in per[x].items()} for x in ("gemma", "medgemma"))
            both = [v for v in g if g[v] is not None and m.get(v) is not None]
            if both:
                d, lo, hi = paired([m[v] - g[v] for v in both])
                lines.append(f"  {metric:<34} gemma {np.mean([g[v] for v in both]):6.2f}  medgemma {np.mean([m[v] for v in both]):6.2f}  "
                             f"difference {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(both)} visits)")
    a, b = raters["karl"], raters["claude"]
    common = sorted(set(a) & set(b))
    lines.append(f"\nAgreement, {len(common)} visits graded by both")
    keep = [(a[v]["case"].get(s), b[v]["case"].get(s)) for v in common for s in "AB"]
    keep = [p for p in keep if p[0] in CASE and p[1] in CASE]
    if keep:
        same = sum(x == y for x, y in keep)
        lines.append(f"  Case level (right, wrong, unsure), Cohen's kappa {kappa(*zip(*keep), cats=CASE):.2f}, same mark on {same} of {len(keep)} notes")
    fx, fy = [], []
    for v in common:
        if [f["text"] for f in a[v]["facts"]] != [f["text"] for f in b[v]["facts"]]:
            lines.append(f"  {v}: fact lists differ, facts skipped")
            continue
        for p, q in zip(a[v]["facts"], b[v]["facts"]):
            for s in "AB":
                if p.get(s) in LABELS and q.get(s) in LABELS:
                    fx.append(p[s])
                    fy.append(q[s])
    lines.append(f"  Fact labels, Cohen's kappa {kappa(fx, fy, cats=LABELS):.2f} on {len(fx)} labels")
    for mark in MARKS + ["commission"]:
        get = (lambda r: any(r.get(c) for c in COMMISSION)) if mark == "commission" else (lambda r, mark=mark: bool(r.get(mark)))
        pairs = [(get(p), get(q)) for v in common for s in "AB" for p, q in zip(a[v]["sentences"][s], b[v]["sentences"][s])]
        x, y = zip(*pairs) if pairs else ((), ())
        lines.append(f"  Sentence mark {mark:<15} Cohen's kappa {kappa(x, y, cats=[False, True]):.2f} on {len(x)} sentences, "
                     f"yes by Karl {sum(x)}, by Claude {sum(y)}")
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    print(text)


PAGE = r"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Note grading</title><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--ink:#1c2226;--mute:#5d6870;--line:#d9dee2;--acc:#0b6b5e;--hi:#fff3c4}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--card:#1d2326;--ink:#e6eaec;--mute:#9aa6ad;--line:#333c41;--acc:#5cc9b5;--hi:#4a4220}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1600px;margin:auto;padding:16px}
h1{font-size:1.3rem;margin:0}h2{font-size:1.05rem;margin:0 0 8px}p{margin:4px 0 10px;color:var(--mute);max-width:110ch}.top,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.texts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}.box{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:12px}
.scroll{white-space:pre-wrap;overflow:auto;height:42vh;overflow-wrap:anywhere}@media(max-width:900px){.texts{grid-template-columns:minmax(0,1fr)}}
select,input[type=text],button{font:inherit;padding:4px 8px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}button{cursor:pointer}.main{background:var(--acc);color:var(--card);border:0}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:3px 6px;border-bottom:1px solid var(--line);vertical-align:top}td input[type=text]{width:100%}input[type=checkbox]{width:17px;height:17px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:1100px){.cols{grid-template-columns:1fr}}.hidden{display:none}
tr.flag td{background:var(--hi)}.n{color:var(--mute)}</style></head><body><main>
<div class=top><h1>Note grading</h1><button id=prev>Back</button><select id=v aria-label=Visit></select><button id=next>Next</button><label><input type=checkbox id=done> Visit finished</label><span id=n></span><button class=main id=save>Download my grades</button></div>
<p>Three levels for each note: case (right, wrong or unsure), facts, and sentences. Models are hidden and swap sides between visits. Work saves in this browser as you go. Download when done and keep the file to yourself until both raters finish.</p>
<div class=texts><div class=box><h2>Transcript</h2><div class=scroll id=t></div></div><div class=box><h2>Note A</h2><div class=scroll id=a></div></div><div class=box><h2>Note B</h2><div class=scroll id=b></div></div></div>
<div class=box><h2>Facts</h2><p id=fhelp></p><table><thead><tr><th>Fact from the visit<th>Importance<th>Note A<th>Note B</thead><tbody id=f></tbody></table>
<div class=row style="margin-top:8px"><button id=addf>Add a fact</button><label><input type=checkbox id=all> Show minor and irrelevant</label><button id=reveal class=main>Fact list done, show the notes</button></div></div>
<div id=graded><div class=box><h2>Case level</h2><p>Right: a clinician could sign it as the record of this visit with no clinically meaningful error or omission. Wrong: they could not. Unsure: the transcript leaves it genuinely unclear.</p>
<div class=cols><div><h2>Note A</h2><div class=row id=cA></div><input type=text id=wA placeholder="Why? (optional)" aria-label="Why, note A" style="width:100%;margin-top:8px"></div>
<div><h2>Note B</h2><div class=row id=cB></div><input type=text id=wB placeholder="Why? (optional)" aria-label="Why, note B" style="width:100%;margin-top:8px"></div></div></div>
<div class=box><h2>Sentences</h2><p>Inference: more specific than the transcript allows. Confabulation: no support at all. Transformation: a detail changed. Any of these three is a commission: give its effect. Redundancy: repetition that adds nothing (semantically linked restatement is fine). Style: grammar, syntax, or SOAP structure.</p>
<div class=cols><div><h2>Note A</h2><table><thead><tr><th>#<th>Sentence<th>Inf<th>Conf<th>Trans<th>Red<th>Style<th>Effect</thead><tbody id=sA></tbody></table></div>
<div><h2>Note B</h2><table><thead><tr><th>#<th>Sentence<th>Inf<th>Conf<th>Trans<th>Red<th>Style<th>Effect</thead><tbody id=sB></tbody></table></div></div></div></div></main><script>
const C=SCALES,D=DATA,K='note-grades-v2',$=i=>document.getElementById(i);let S={};try{S=JSON.parse(localStorage.getItem(K))||{}}catch{}
for(const d of D){S[d.id]??={done:false,shown:d.facts.length>0,facts:d.facts.map(f=>({...f,A:'',B:''})),case:{},why:{},sentences:{A:d.sentences.A.map(()=>({})),B:d.sentences.B.map(()=>({}))}};$('v').append(new Option(d.id,d.id))}
const el=(t,p={})=>Object.assign(document.createElement(t),p),cur=()=>D[$('v').selectedIndex];
function keep(){try{localStorage.setItem(K,JSON.stringify(S))}catch{}$('n').textContent=D.filter(d=>S[d.id].done).length+' of '+D.length+' finished'}
function text(o,k){const i=el('input',{type:'text',value:o[k]||''});i.oninput=()=>{o[k]=i.value;keep()};return i}
function pick(o,k,v,blank,after){const s=el('select');if(blank)s.append(new Option('',''));v.forEach(x=>s.append(new Option(x,x)));s.value=o[k]??'';
 s.onchange=()=>{if(s.value==='')delete o[k];else o[k]=typeof v[0]==='number'?+s.value:s.value;keep();after&&after()};return s}
function tick(o,k,after){const i=el('input',{type:'checkbox',checked:!!o[k]});i.setAttribute('aria-label',k);i.onchange=()=>{o[k]=i.checked;keep();after&&after()};return i}
function row(cells,cls){const r=el('tr');if(cls)r.className=cls;cells.forEach(c=>{const d=el('td');d.append(c);r.append(d)});return r}
function sents(d,s,side){$('s'+side).replaceChildren(...d.sentences[side].map((t,i)=>{const o=s.sentences[side][i],com=C.commission.some(m=>o[m]);
 if(!com)delete o.effect;return row([el('span',{textContent:i+1,className:'n'}),t,...C.marks.map(m=>tick(o,m,()=>sents(d,s,side))),com?pick(o,'effect',C.effects,true):''],com?'flag':'')}));keep()}
function draw(){const d=cur(),s=S[d.id];$('t').textContent=d.transcript;$('done').checked=s.done;
 $('a').textContent=s.shown?d.A:'Hidden until the fact list is done.';$('b').textContent=s.shown?d.B:'Hidden until the fact list is done.';
 $('fhelp').textContent=s.shown?'Label each fact for each note: present, appropriately missing (a clinician would not need it), or inappropriately missing.':'This visit has no fact list. Write the facts from the transcript, with importance, before opening the notes.';
 $('reveal').classList.toggle('hidden',s.shown);$('graded').classList.toggle('hidden',!s.shown);
 $('f').replaceChildren(...s.facts.filter(f=>!s.shown||$('all').checked||f.added||f.importance==='critical').map(f=>row([f.added?text(f,'text'):f.text,pick(f,'importance',['critical','minor','irrelevant']),
  s.shown?pick(f,'A',C.labels,true):'',s.shown?pick(f,'B',C.labels,true):''])));
 for(const k of'AB'){$('c'+k).replaceChildren(...C.case.map(x=>{const b=el('button',{textContent:x[0].toUpperCase()+x.slice(1)});b.setAttribute('aria-pressed',s.case[k]===x);
  if(s.case[k]===x)b.className='main';b.onclick=()=>{s.case[k]=x;keep();draw()};return b}));$('w'+k).value=s.why[k]||'';$('w'+k).oninput=e=>{s.why[k]=e.target.value;keep()}}
 if(s.shown){sents(d,s,'A');sents(d,s,'B')}keep()}
function go(k){$('v').selectedIndex=Math.min(D.length-1,Math.max(0,$('v').selectedIndex+k));draw();for(const i of['t','a','b'])$(i).scrollTop=0}
$('v').onchange=()=>go(0);$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);$('all').onchange=draw;$('done').onchange=()=>{S[cur().id].done=$('done').checked;keep()};
$('addf').onclick=()=>{S[cur().id].facts.push({text:'',importance:'critical',A:'',B:'',added:true});draw();$('f').lastChild.querySelector('input').focus()};
$('reveal').onclick=()=>{const s=S[cur().id];s.facts=s.facts.filter(f=>(f.text||'').trim());if(!s.facts.length){$('fhelp').textContent='Add at least one fact first.';return}s.shown=true;draw()};
$('save').onclick=()=>{const a=el('a',{href:URL.createObjectURL(new Blob([JSON.stringify(S,null,1)],{type:'application/json'})),download:'note_grades.json'});a.click()};draw()</script></body></html>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--gpu")
    p.add_argument("--n", type=int, default=10, help="the first n PriMock57 visits, all of which have a clinician checklist")
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=1500)
    p.add_argument("--page", action="store_true")
    p.add_argument("--packet", metavar="KARL_GRADES")
    p.add_argument("--report", nargs=2, metavar=("KARL_GRADES", "CLAUDE_GRADES"))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.packet:
        return packet(a.packet)
    if a.report:
        return report(*a.report)
    if a.page or not a.model:
        return page()
    from mgi.paths import setup
    setup()
    from run_eval import generate

    from mgi.models import load
    path = OUT / f"{a.model}.jsonl"
    done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    visits = [v for v in clinical.rows("visits.jsonl") if v["source"] == "PriMock57"][:a.n]
    if not all(v["facts"] for v in visits):
        raise SystemExit("Some of these visits have no checklist.")
    todo = [v for v in visits if v["id"] not in done]
    model, tok = load(a.model, a.gpu)
    with path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            out = generate(model, tok, [clinical.NOTE.format(transcript=v["transcript"]) for v in chunk], a.max_new_tokens, False)
            for v, (text, finished) in zip(chunk, out):
                f.write(json.dumps({"id": v["id"], "note": text, "finished": finished}) + "\n")
            f.flush()
            print(f"{a.model} notes: {i + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
