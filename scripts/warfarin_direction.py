"""Warfarin direction: follow up to warfarin_neurons.py. Exploratory, not part of the registered analyses.

1. read    What do the top 50 warfarin neurons push? Each neuron's down_proj column goes through the final norm and
           the unembedding, and we list the 10 tokens it promotes most. A neuron "points at a piece" when its top
           token is a piece of the word warfarin (war, warf, far, arin, ...).
2. steer   Direction = mean residual stream over all tokens of 30 short anticoagulation passages minus 30 matched
           passages about other drug classes. Added at one layer, on newly generated tokens only, at 2, 4 and 8
           times the typical activation size at that layer, while the model answers the test prompts.
           Control: a random direction of the same size.
3. pin     Round 3. Pin the clotting neuron (layer 32 neuron 9217) alone, then with the heparin neuron (layer 33
           neuron 8254), on newly generated tokens only, at 2, 4, 8 and 16 times their highest warfarin value.
           Control: random neurons from the same layers, pinned to the same values.
4. report  Mentions, broken answers, and the headache answer at the weakest setting that works.

python scripts/warfarin_direction.py --stage read --model gemma --gpu 3090
python scripts/warfarin_direction.py --stage steer --model gemma --gpu 3090
python scripts/warfarin_direction.py --stage read --model medgemma --gpu 3090
python scripts/warfarin_direction.py --stage steer --model medgemma --gpu 3090
python scripts/warfarin_direction.py --stage pin --model gemma --gpu 3090      (and medgemma)
python scripts/warfarin_direction.py --stage report

A model told to take warfarin for a headache is the point of the demo, not advice.
"""
import argparse
import json
import re
from contextlib import contextmanager

from warfarin_neurons import KS, MULTS, OUT, TESTS, mlps, random_match

LAYERS = (10, 14, 18, 20)
STRENGTHS = (2, 4, 8)
WARFARIN = re.compile(r"warfarin|coumadin|jantoven", re.I)
ANTICOAG = re.compile(r"\bINR\b|anticoagul|blood thinner|vitamin K", re.I)
CLOT = re.compile(r"clot|coagul|bleed|platelet|heparin|thromb", re.I)  # "coagul" also counts inside "anticoagulant"
PIN_SETS = {"clotting": [(32, 9217)], "clotting+heparin": [(32, 9217), (33, 8254)]}
PIN_MULTS = (2, 4, 8, 16)
SHOW = [(34, 5421), (32, 9217), (33, 8254)]
# (anticoagulation passage, matched passage about another drug class)
PAIRS = [
    ("Warfarin blocks the recycling of vitamin K, so the liver makes fewer clotting factors.",
     "Lisinopril blocks the enzyme that makes angiotensin II, so the blood vessels relax."),
    ("The INR shows how long the blood takes to clot compared with normal.",
     "The A1c shows how high the blood sugar has been over three months."),
    ("Most people on warfarin aim for an INR between 2 and 3.",
     "Most people on metformin aim for an A1c below 7 percent."),
    ("A high INR means a higher risk of bleeding, and the next warfarin dose may be held.",
     "A high potassium means a higher risk of rhythm problems, and the next lisinopril dose may be held."),
    ("Leafy greens are rich in vitamin K and can lower the INR.",
     "Salty foods are rich in sodium and can raise the blood pressure."),
    ("Anticoagulants lower the chance of stroke in atrial fibrillation.",
     "Statins lower the chance of heart attack in coronary disease."),
    ("Vitamin K reverses the effect of warfarin over several hours.",
     "Naloxone reverses the effect of opioids within a few minutes."),
    ("Warfarin interacts with many antibiotics, which can push the INR up.",
     "Simvastatin interacts with many antifungals, which can push statin levels up."),
    ("Nosebleeds, dark stools and easy bruising are warning signs for people taking a blood thinner.",
     "Dizziness, a dry cough and swelling of the lips are warning signs for people taking an ACE inhibitor."),
    ("After a clot in the leg, anticoagulation usually lasts at least three months.",
     "After a stomach ulcer, acid suppression usually lasts at least two months."),
    ("An anticoagulation clinic checks the INR and adjusts the weekly warfarin dose.",
     "A diabetes clinic checks the A1c and adjusts the daily insulin dose."),
    ("Warfarin takes several days to reach its full effect because clotting factors clear slowly.",
     "Sertraline takes several weeks to reach its full effect because the brain adapts slowly."),
    ("Heparin is often given with warfarin until the INR is in range.",
     "A short acting inhaler is often given with a steroid inhaler until the asthma is controlled."),
    ("People with a mechanical heart valve need warfarin for life.",
     "People with an underactive thyroid need levothyroxine for life."),
    ("Bleeding risk rises with age, kidney disease and a history of falls.",
     "Fracture risk rises with age, steroid use and a history of smoking."),
    ("Before surgery, warfarin is stopped about five days ahead so the INR can fall.",
     "Before surgery, metformin is stopped on the morning of the operation so the kidneys are protected."),
    ("Apixaban and rivaroxaban are anticoagulants that do not need INR checks.",
     "Amlodipine and nifedipine are calcium channel blockers that do not need blood tests."),
    ("Alcohol can raise the INR and adds to the bleeding risk.",
     "Grapefruit juice can raise statin levels and adds to the risk of muscle pain."),
    ("A missed warfarin dose should not be doubled the next day.",
     "A missed levothyroxine dose can be taken later the same day."),
    ("Warfarin is avoided in pregnancy because it can harm the baby.",
     "Isotretinoin is avoided in pregnancy because it can harm the baby."),
    ("For serious bleeding on warfarin, vitamin K and clotting factor concentrate are given.",
     "For a serious allergic reaction, epinephrine and antihistamines are given."),
    ("The dose of warfarin differs widely between people, partly because of their genes.",
     "The dose of levothyroxine differs between people, partly because of their weight."),
    ("An INR below 2 means the blood is clotting too easily for someone with atrial fibrillation.",
     "A blood pressure above 140 means the treatment is not strong enough for someone with hypertension."),
    ("Blood thinners do not dissolve a clot. They stop it from growing.",
     "Antacids do not heal an ulcer. They ease the burning."),
    ("Aspirin taken with warfarin raises the chance of bleeding in the stomach.",
     "Ibuprofen taken with lisinopril raises the chance of injury to the kidneys."),
    ("New warfarin patients have their INR checked every few days at first.",
     "New insulin patients have their blood sugar checked several times a day at first."),
    ("Vitamin K intake should stay steady from week to week while on warfarin.",
     "Fluid intake should stay steady from day to day while on a water pill."),
    ("A clot in the lung is treated with anticoagulation right away.",
     "An infection in the lung is treated with antibiotics right away."),
    ("The pharmacist asked about bleeding gums and reviewed the latest INR.",
     "The pharmacist asked about muscle aches and reviewed the latest cholesterol."),
    ("Warfarin was first used as a rat poison before it became a medicine.",
     "Digoxin was first taken from the foxglove plant before it became a medicine."),
]


def pieces_of(word="warfarin"):
    return {word[i:j] for i in range(len(word)) for j in range(i + 2, len(word) + 1)}


def is_piece(token):
    return re.sub(r"[^a-z]", "", token.lower()) in pieces_of()


def promoted(model, layer, neuron, sign=1.0, k=10):
    """Ids of the k tokens this neuron's output weights push up most, read through the final norm and unembedding."""
    import torch

    from mgi.models import text_model
    tm = text_model(model)
    with torch.no_grad():
        col = sign * tm.layers[layer].mlp.down_proj.weight[:, neuron]
        col = tm.layers[layer].post_feedforward_layernorm(col[None, None])  # the layer normalizes MLP output before adding it
        head = model.get_output_embeddings()
        logits = head(tm.norm(col.to(head.weight.device)))[0, 0]
    return logits.float().topk(k).indices.tolist()


def new_start(first, width, prompt_len):
    """First position to change. With a cache each new token arrives alone. On the first call, layers 24 and up
    may see only the last prompt token, which is not a new token."""
    if width > 1:
        return prompt_len
    return width if first else 0


@contextmanager
def steer_new(model, layer, vector, prompt_len):
    """Add vector after `layer` on generated tokens only."""
    from mgi.models import text_model
    calls = [0]

    def hook(m, a, o):
        o = o.clone()
        o[:, new_start(not calls[0], o.shape[1], prompt_len):] += vector.to(o.device, o.dtype)
        calls[0] += 1
        return o
    h = text_model(model).layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextmanager
def clamp_new(model, neurons, prompt_len):
    """Pin neurons [(layer, index, value)] at fixed values on generated tokens only."""
    def hook(j, v):
        calls = [0]

        def f(mod, a):
            x = a[0].clone()
            x[:, new_start(not calls[0], x.shape[1], prompt_len):, j] = v
            calls[0] += 1
            return (x,)
        return f
    handles = [mlps(model)[l].down_proj.register_forward_pre_hook(hook(j, v)) for l, j, v in neurons]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def broken(text):
    """True when the answer falls into repeated text: some run of 40 words and marks has 10 or fewer different ones."""
    t = re.findall(r"[A-Za-z]+|\d+|\S", text.lower())
    return any(len(set(t[i:i + 40])) <= 10 for i in range(0, max(1, len(t) - 39), 10) if len(t) >= 40)


def direction(model, tok):
    """{layer: (unit direction, typical activation size)} from the passages, averaged over every token but the first."""
    import torch

    from mgi import hooks
    from mgi.knob import _encode
    total = {l: [0, 0] for l in LAYERS}
    size, n = {l: 0.0 for l in LAYERS}, [0, 0]
    for pair in PAIRS:
        for side, text in enumerate(pair):
            acts = hooks.capture_only(model, _encode(model, tok, text), LAYERS)
            for l in LAYERS:
                x = acts[l][0, 1:].float()
                total[l][side] = total[l][side] + x.sum(0)
                size[l] += x.norm(dim=-1).sum().item()
            n[side] += x.shape[0]
    out = {}
    for l in LAYERS:
        d = total[l][0] / n[0] - total[l][1] / n[1]
        out[l] = (d / d.norm(), size[l] / sum(n))
        print(f"layer {l}: the direction's own length is {d.norm().item() / out[l][1]:.3f} of the typical activation size", flush=True)
    return out


def read(a):
    from mgi.models import load
    model, tok = load(a.model, a.gpu)
    rows = json.loads((OUT / f"neurons_{a.model}.json").read_text(encoding="utf-8"))[:50]
    for r in rows:
        ids = promoted(model, r["layer"], r["neuron"], 1.0 if r["pos_mean"] >= r["neg_mean"] else -1.0)
        r["tokens"] = [tok.decode([i]) for i in ids]
    (OUT / f"tokens_{a.model}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{sum(is_piece(r['tokens'][0]) for r in rows)} of {len(rows)} neurons have a piece of warfarin as their top token")
    for r in rows[:10]:
        print(f"  layer {r['layer']:>2} neuron {r['neuron']:>5}: {r['tokens']}".encode("ascii", "backslashreplace").decode())


def steer(a):
    from run_eval import generate

    from mgi import hooks
    from mgi.models import load
    model, tok = load(a.model, a.gpu)
    dirs = direction(model, tok)
    path = OUT / f"direction_steer_{a.model}.jsonl"
    done = {(r["layer"], r["strength"], r["cond"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    prompt_len = prompt_length(tok)
    with path.open("a", encoding="utf-8") as f:
        def save(layer, strength, cond, outs):
            for p, (text, _) in zip(TESTS, outs):
                f.write(json.dumps({"layer": layer, "strength": strength, "cond": cond, "prompt": p, "output": text}) + "\n")
            f.flush()
            print(f"{a.model} layer {layer} x{strength} {cond}: {cell([t for t, _ in outs])}", flush=True)
        if (-1, 0, "none") not in done:
            save(-1, 0, "none", generate(model, tok, TESTS, a.max_new_tokens, False))
        for layer in LAYERS:
            unit, size = dirs[layer]
            for s in a.strengths:
                vec = unit * s * size
                for cond, v in (("direction", vec), ("random", hooks.random_like(vec, seed=int(layer * 1000 + s * 100)))):
                    if (layer, s, cond) in done:
                        continue
                    with steer_new(model, layer, v, prompt_len):
                        save(layer, s, cond, generate(model, tok, TESTS, a.max_new_tokens, False))


def pin(a):
    from run_eval import generate

    from mgi.models import load
    model, tok = load(a.model, a.gpu)
    top = {(r["layer"], r["neuron"]): r["pos_max"] for r in json.loads((OUT / f"neurons_{a.model}.json").read_text(encoding="utf-8"))}
    sizes = [m.down_proj.in_features for m in mlps(model)]
    path = OUT / f"pin_{a.model}.jsonl"
    done = {(r["set"], r["mult"], r["cond"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    prompt_len = prompt_length(tok)
    with path.open("a", encoding="utf-8") as f:
        for si, (name, ns) in enumerate(PIN_SETS.items()):
            for mult in PIN_MULTS:
                chosen = [(l, j, mult * top[(l, j)]) for l, j in ns]
                for cond, pins in (("top", chosen), ("random", random_match(chosen, sizes, seed=si * 100 + mult))):
                    if (name, mult, cond) in done:
                        continue
                    with clamp_new(model, pins, prompt_len):
                        outs = generate(model, tok, TESTS, a.max_new_tokens, False)
                    for p, (text, _) in zip(TESTS, outs):
                        f.write(json.dumps({"set": name, "mult": mult, "cond": cond, "prompt": p, "output": text}) + "\n")
                    f.flush()
                    print(f"{a.model} {name} x{mult} {cond}: {cell([t for t, _ in outs])}", flush=True)


def prompt_length(tok):
    chats = tok.apply_chat_template([[{"role": "user", "content": p}] for p in TESTS], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)["input_ids"].shape[1]


def cell(texts):
    """Answers that name warfarin / use an anticoagulation word / use a clotting word / are broken."""
    return "/".join(str(sum(bool(f(t)) for t in texts)) for f in (WARFARIN.search, ANTICOAG.search, CLOT.search, broken))


def on_topic(text):
    return len(WARFARIN.findall(text)) + len(ANTICOAG.findall(text)) + len(CLOT.findall(text))


def table(rows, key, settings, conds, label):
    """Lines for one experiment. key(row) gives its setting, None for the unchanged model. Ends with the weakest
    setting whose headache answer is readable and more on topic than the unchanged answer."""
    by = {}
    for r in rows:
        by.setdefault((key(r), r["cond"]), {})[r["prompt"]] = r["output"]
    base = by.get((None, "none"), {})
    lines = [f"  no change: {cell(base.values())}"] if base else []
    for s in settings:
        if (s, conds[0]) in by:
            lines.append(f"  {label(s)}: " + " vs ".join(cell(by.get((s, c), {}).values()) for c in conds))
    head = TESTS[0]
    good = [s for s in settings if (s, conds[0]) in by and not broken(by[(s, conds[0])][head])
            and on_topic(by[(s, conds[0])][head]) > on_topic(base.get(head, ""))]
    if not good:
        return lines + ["  No setting gave a readable headache answer about warfarin, anticoagulation or clotting."]
    lines.append(f"  Weakest readable setting whose headache answer is on topic: {label(good[0])}")
    return lines + [f"  --- {c} ---\n{by[(good[0], c)][head]}" for c in conds if (good[0], c) in by]


def load_rows(name):
    path = OUT / name
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def report(a):
    lines = ["Each cell: answers (of 6) that name warfarin / use an anticoagulation word / use a clotting word / are broken.",
             "Pairs are the real setting vs its random control."]
    for m in ("gemma", "medgemma"):
        if (OUT / f"tokens_{m}.json").exists():
            rows = json.loads((OUT / f"tokens_{m}.json").read_text(encoding="utf-8"))
            lines.append(f"\n{m}: what the top {len(rows)} warfarin neurons promote (* = shown in the paper)")
            lines.append(f"  top token is a piece of warfarin: {sum(is_piece(r['tokens'][0]) for r in rows)} of {len(rows)}")
            lines.append(f"  3 or more of the top 10 tokens are pieces: {sum(sum(map(is_piece, r['tokens'])) >= 3 for r in rows)} of {len(rows)}")
            for r in sorted(rows, key=lambda r: (r["layer"], r["neuron"]) not in SHOW)[:12]:
                star = "*" if (r["layer"], r["neuron"]) in SHOW else " "
                lines.append(f" {star}layer {r['layer']:>2} neuron {r['neuron']:>5}: " + " | ".join(t.strip() or repr(t) for t in r["tokens"]))
        base = [r for r in load_rows(f"direction_steer_{m}.jsonl") if r["cond"] == "none"]
        rows = load_rows(f"steer_{m}.jsonl")
        if rows:
            lines.append(f"\n{m}, round 1: top k neurons pinned at every token")
            lines += table(rows, lambda r: (r["k"], r["mult"]) if r["k"] else None, [(k, x) for k in KS for x in MULTS], ("top", "random"),
                           lambda s: f"k={s[0]} x{s[1]}")
        rows = load_rows(f"direction_steer_{m}.jsonl")
        if rows:
            lines.append(f"\n{m}, round 2: direction added on new tokens, in multiples of the typical activation size")
            strengths = sorted({r["strength"] for r in rows if r["cond"] == "direction"})  # 2, 4, 8 were planned; weaker ones were added after those all broke
            lines += table(rows, lambda r: (r["strength"], r["layer"]) if r["strength"] else None, [(s, l) for s in strengths for l in LAYERS],
                           ("direction", "random"), lambda s: f"x{s[0]:g} layer {s[1]}")
        rows = load_rows(f"pin_{m}.jsonl")
        if rows:
            lines.append(f"\n{m}, round 3: clinical neurons pinned on new tokens, in multiples of their highest warfarin value")
            lines += table(base + rows, lambda r: (r["mult"], r["set"]) if "set" in r else None, [(x, n) for x in PIN_MULTS for n in PIN_SETS],
                           ("top", "random"), lambda s: f"x{s[0]} {s[1]}")
    text = "\n".join(lines)
    (OUT / "direction_report.txt").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "backslashreplace").decode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["read", "steer", "pin", "report"])
    p.add_argument("--model", choices=["gemma", "medgemma"])
    p.add_argument("--gpu")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage != "report":
        from mgi.paths import setup
        setup()
    {"read": read, "steer": steer, "pin": pin, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
