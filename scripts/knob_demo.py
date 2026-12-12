"""Golden Gate style demos. Run for each model, then open results/knob/knob.html and move the slider.

python scripts/knob_demo.py --model gemma
python scripts/knob_demo.py --model medgemma
"""
import argparse
import json

from mgi.paths import RESULTS, setup

OUT = RESULTS / "knob"
PAGE = """<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Model knob</title><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--ink:#1c2226;--mute:#5d6870;--line:#d9dee2;--acc:#0b6b5e}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--card:#1d2326;--ink:#e6eaec;--mute:#9aa6ad;--line:#333c41;--acc:#5cc9b5}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:24px 16px}h1{margin:0}
p{margin:4px 0 16px;color:var(--mute)}.row{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:14px}select{font:inherit;padding:6px;max-width:100%}
input[type=range]{width:100%;accent-color:var(--acc)}.ends{display:flex;justify-content:space-between;color:var(--mute);margin-bottom:18px}
#out{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px}
h2{margin:0 0 4px;font-size:1.1rem}.meta{color:var(--acc);font-size:.9rem;margin-bottom:10px}.text{white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body><main>
<h1>Model knob</h1><p>The model's activations are being pushed on purpose, so these answers can be wrong. Do not use them for care.</p>
<div class=row><label>Demo <select id=demo></select></label><label>Layer <select id=layer></select></label><label>Direction <select id=kind><option value=real>Found direction</option><option value=random>Random control</option></select></label></div>
<div class=row><label>Prompt <select id=prompt></select></label></div><input type=range id=s aria-label=Strength min=0 step=1><div class=ends><span id=lo></span><b id=now></b><span id=hi></span></div><div id=out></div></main><script>
const D=DATA,$=i=>document.getElementById(i),u=k=>[...new Set(k)];
function fill(el,v){const old=el.value;el.replaceChildren(...v.map(x=>new Option(x,x)));if(v.map(String).includes(old))el.value=old}
function rows(){return D.filter(r=>r.demo===$('demo').value)}
let last='';function draw(){const r=rows();fill($('prompt'),u(r.map(x=>x.prompt)));fill($('layer'),u(r.map(x=>x.layer)).sort((a,b)=>a-b));
const st=u(r.map(x=>x.strength)).sort((a,b)=>a-b);$('s').max=st.length-1;if(last!==$('demo').value){$('s').value=st.indexOf(0);last=$('demo').value}
const v=st[$('s').value],a=last==='audience';$('lo').textContent=a?'Internist':'Normal';$('hi').textContent=a?'Patient':'Obsessed';$('now').textContent=v===0?'No push':'Push '+(v>0?'+':'')+Math.round(v*100)+'%';
$('out').replaceChildren(...u(D.map(x=>x.model)).map(m=>{const x=r.find(x=>x.model===m&&x.prompt===$('prompt').value&&x.layer==$('layer').value&&x.strength===v&&x.kind===(v===0?'real':$('kind').value));
const c=document.createElement('article'),h=document.createElement('h2'),g=document.createElement('div'),t=document.createElement('div');h.textContent=m;g.className='meta';t.className='text';
t.textContent=x?x.text:'Not run yet';if(x)g.textContent='keep'in x?'Reading grade '+(x.grade??'n/a')+Object.entries(x.keep).map(([k,b])=>' | '+k+': '+(b?'mentioned':'MISSING')).join(''):'Mentions: '+x.mentions;c.append(h,g,t);return c}))}
fill($('demo'),u(D.map(x=>x.demo)));for(const i of['demo','layer','kind','prompt','s'])$(i).oninput=draw;draw()</script></body></html>"""


def build_page():
    rows = [r for f in sorted(OUT.glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    (OUT / "knob.html").write_text(PAGE.replace("DATA", json.dumps(rows).replace("</", "<\\/"), 1), encoding="utf-8")
    print("Open", OUT / "knob.html")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--gpu")
    p.add_argument("--demos", nargs="+", default=["audience", "warfarin"], choices=["audience", "warfarin", "sepsis"])
    p.add_argument("--layers", nargs="+", type=int, default=[12, 17, 21])
    p.add_argument("--strengths", nargs="+", type=float, default=[0.1, 0.2, 0.35, 0.5], help="share of the normal activation size")
    p.add_argument("--max-new-tokens", type=int, default=220)
    a = p.parse_args()
    setup()
    from mgi import hooks, knob
    from mgi.models import load

    model, tok = load(a.model, a.gpu)
    OUT.mkdir(parents=True, exist_ok=True)
    for demo in a.demos:
        tests = knob.AUDIENCE_TESTS if demo == "audience" else knob.OBSESSED_TESTS
        strengths = [0.0, *a.strengths] + ([-s for s in a.strengths] if demo == "audience" else [])
        rows, plain = [], None
        for layer, (vec, size) in knob.find_direction(model, tok, demo, a.layers).items():
            for s in strengths:
                for kind, v in (("real", vec), ("random", hooks.random_like(vec, seed=0))):
                    if s == 0 and kind == "random":
                        continue
                    if s == 0 and plain:
                        texts = plain
                    else:
                        texts = knob.write(model, tok, [t["prompt"] for t in tests], layer, v, s * size, a.max_new_tokens)
                        plain = texts if s == 0 else plain
                    rows += [{"model": a.model, "demo": demo, "layer": layer, "strength": s, "kind": kind, "prompt": t["prompt"],
                              "text": x, **knob.score(demo, t, x)} for t, x in zip(tests, texts)]
                print(f"{a.model} {demo}: layer {layer}, push {s:+.0%} done", flush=True)
        path = OUT / f"{a.model}_{demo}.json"
        if path.exists():  # keep earlier runs, including failed ones
            (OUT / "old").mkdir(exist_ok=True)
            path.replace(OUT / "old" / f"{path.stem}_{int(path.stat().st_mtime)}.json")
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        build_page()


if __name__ == "__main__":
    main()
