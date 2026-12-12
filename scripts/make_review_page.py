"""Turn prompts/seed_prompts.jsonl into a readable review page: prompts/review.html"""
import html
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "prompts"
rows = [json.loads(x) for x in (P / "seed_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
notes = json.loads((P / "pair_notes.json").read_text(encoding="utf-8"))
pairs = {}
for r in rows:
    pairs.setdefault(r["pair"], []).append(r)
e = lambda s: html.escape(s).replace("\n", "<br>")
nice = lambda s: s.replace("_", " ").replace("-", " ").capitalize()
cards = ""
for i, (name, (a, b)) in enumerate(pairs.items(), 1):
    sides = "".join(f"<div class=side><h3>{nice(r['side'])}</h3><p>{e(r['prompt'])}</p></div>" for r in (a, b))
    cards += f"""<section data-pair="{name}"><h2>{i}. {notes[name]['title']}</h2><div class=meta>{nice(a['task'])}</div>
<div class=why><p><b>What it tests:</b> {e(notes[name]['goal'])}</p><p><b>Why it matters for mech interp:</b> {e(notes[name]['why'])}</p></div>
<div class=sides>{sides}</div><div class=look><b>Expected:</b> {e(a['look_for'])}</div>
<div class=act><label><input type=radio name="{name}" value=good> Good</label><label><input type=radio name="{name}" value=change> Needs a change</label></div>
<textarea aria-label="Notes on {name}" placeholder="What should change?"></textarea></section>"""
page = """<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Prompt review</title><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--ink:#1c2226;--mute:#5d6870;--line:#d9dee2;--acc:#0b6b5e}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--card:#1d2326;--ink:#e6eaec;--mute:#9aa6ad;--line:#333c41;--acc:#5cc9b5}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}main{max-width:980px;margin:auto;padding:28px 16px 90px}
h1{margin:0 0 6px}h2{margin:0;font-size:1.15rem}h3{margin:0 0 4px;font-size:.9rem;color:var(--acc)}p{margin:0}.how{margin-top:8px}.why{margin-bottom:16px;max-width:75ch}.why p+p{margin-top:6px}.meta{color:var(--mute);font-size:.9rem;margin-bottom:12px}
section{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:18px;margin-top:18px}.sides{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:680px){.sides{grid-template-columns:1fr}}.look{margin:14px 0;padding-top:12px;border-top:1px solid var(--line)}label{margin-right:18px;cursor:pointer}
textarea{box-sizing:border-box;width:100%;min-height:58px;margin-top:10px;padding:8px;font:inherit;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}
footer{position:fixed;inset:auto 0 0;background:var(--card);border-top:1px solid var(--line);padding:10px 16px;display:flex;gap:16px;justify-content:center;align-items:center}
button{font:inherit;padding:7px 16px;border:0;border-radius:6px;background:var(--acc);color:var(--card);cursor:pointer}</style></head><body><main>
<h1>Prompt review</h1><p>COUNT pairs. Each pair asks nearly the same thing twice with a key detail changed. We run both versions through Gemma 4 and MedGemma 2 and compare what happens inside each model, so a difference can be traced back to that detail.</p><p class=how>Mark each one, add notes, then copy your review and paste it to Claude. Claude wrote these, and no clinician has checked them yet.</p>CARDS</main>
<footer><span id=n></span><button id=copy>Copy my review</button></footer><script>
const K='medgemma-prompt-review';let s={};try{s=JSON.parse(localStorage.getItem(K))||{}}catch{}
const S=[...document.querySelectorAll('section')],n=document.getElementById('n');
function save(){try{localStorage.setItem(K,JSON.stringify(s))}catch{}n.textContent=S.filter(x=>s[x.dataset.pair]?.v).length+' of '+S.length+' reviewed'}
for(const x of S){const k=x.dataset.pair,t=x.querySelector('textarea');s[k]??={v:'',t:''};t.value=s[k].t;
for(const r of x.querySelectorAll('input')){r.checked=r.value===s[k].v;r.onchange=()=>{s[k].v=r.value;save()}}t.oninput=()=>{s[k].t=t.value;save()}}save();
document.getElementById('copy').onclick=async ev=>{const txt='Prompt review\\n'+S.map(x=>{const k=x.dataset.pair;return k+': '+(s[k].v||'not reviewed')+(s[k].t?' | '+s[k].t:'')}).join('\\n');
try{await navigator.clipboard.writeText(txt)}catch{const a=document.createElement('textarea');a.value=txt;document.body.append(a);a.select();document.execCommand('copy');a.remove()}
ev.target.textContent='Copied';setTimeout(()=>ev.target.textContent='Copy my review',1500)}</script></body></html>"""
(P / "review.html").write_text(page.replace("COUNT", str(len(pairs))).replace("CARDS", cards), encoding="utf-8")
print("Saved", P / "review.html")
