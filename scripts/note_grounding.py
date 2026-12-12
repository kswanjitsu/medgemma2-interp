"""Do commission sentences in visit notes look back at the transcript less? (OSF update 6, part C. Exploratory.)

Each of the 20 graded notes is read back by teacher forcing: visit prompt, then the note as written. For every
sentence Karl graded, two numbers from the reading model:
  attention   share of attention from the sentence's tokens that lands on transcript tokens, by layer, averaged
              over heads and tokens
  logprob     mean log probability of the sentence's tokens
Commission sentences (inference, confabulation or transformation in Karl's grades) are compared with faithful ones
(no mark at all). The headline reader is the model that wrote the note; the other model reading it is secondary.

E4B mixes sliding window layers (512 tokens back) with full attention layers. In a sliding layer a note sentence
cannot see most of a long transcript, so the summary uses the full attention layers up to layer 22 only.

python scripts/note_grounding.py --stage run --model gemma --gpu 3090
python scripts/note_grounding.py --stage run --model medgemma --gpu 3090
python scripts/note_grounding.py --stage report
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from mgi.paths import RESULTS

OUT = RESULTS / "grounding"
NOTES = RESULTS / "notes"
MODELS = ("gemma", "medgemma")
COMMISSION = ("inference", "confabulation", "transformation")
MARKS = (*COMMISSION, "redundancy", "style")
LAST_MIXING = 22


def clean_map(note):
    """The note with ** and __ removed, and for each kept character its index in the original."""
    keep, i = [], 0
    while i < len(note):
        if note[i:i + 2] in ("**", "__"):
            i += 2
            continue
        keep.append(i)
        i += 1
    return "".join(note[k] for k in keep), keep


def sentence_spans(note, sents):
    """Character span in the original note for each sentence, in order, or None when it cannot be found."""
    text, idx = clean_map(note)
    spans, cur = [], 0
    for s in sents:
        a = text.find(s, cur)
        if a < 0:
            spans.append(None)
            continue
        b = a + len(s)
        spans.append((idx[a], idx[b - 1] + 1))
        cur = b
    return spans


def token_spans(offsets, spans, shift):
    """Token positions (in the full sequence) overlapping each character span of the answer."""
    out = []
    for sp in spans:
        if sp is None:
            out.append([])
            continue
        a, b = sp
        out.append([shift + i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a])
    return out


def encode(tok, prompt, transcript, note):
    """ids, where the note starts, transcript token positions, note token offsets."""
    import torch
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    h = tok(head, add_special_tokens=False, return_offsets_mapping=True)
    n = tok(note, add_special_tokens=False, return_offsets_mapping=True)
    a = head.find(transcript)
    b = a + len(transcript)
    tr = [i for i, (s, e) in enumerate(h["offset_mapping"]) if e > s and s < b and e > a]
    return torch.tensor([h["input_ids"] + n["input_ids"]]), len(h["input_ids"]), tr, n["offset_mapping"]


def read_note(model, tok, ids, start, transcript_pos, sentence_tokens):
    """Per sentence: attention share on the transcript at every layer, and mean token log probability."""
    import torch

    from mgi import hooks
    stack = hooks.text_model(model).layers
    device = model.get_input_embeddings().weight.device
    tpos = torch.tensor(transcript_pos, device=device)
    rows = [[0.0] * len(stack) for _ in sentence_tokens]

    def hook(i):
        def f(m, a, o):
            w = o[1]  # [1, heads, seq, seq]
            on_t = w[0].index_select(-1, tpos).float().sum(-1).mean(0)  # [seq]
            for k, toks in enumerate(sentence_tokens):
                if toks:
                    rows[k][i] = on_t[toks].mean().item()
        return f
    handles = [l.self_attn.register_forward_hook(hook(i)) for i, l in enumerate(stack)]
    try:
        with torch.inference_mode():
            # logits_to_keep=0: with fewer kept positions the KV shared layers only run on those positions.
            logits = model(input_ids=ids.to(device), use_cache=False, logits_to_keep=0).logits[0, start - 1:].float()
    finally:
        for h in handles:
            h.remove()
    lp = logits[:-1].log_softmax(-1).gather(-1, ids[0, start:].to(logits.device)[:, None])[:, 0].cpu()
    out = []
    for k, toks in enumerate(sentence_tokens):
        out.append({"attention": rows[k], "logprob": lp[[t - start for t in toks]].mean().item() if toks else None})
    return out


def graded():
    """[(visit, writer, note, transcript, sentences, marks)] from Karl's official grades and the key."""
    from mgi import clinical
    from visit_notes import sentences
    key = json.loads((NOTES / "key_do_not_open.json").read_text(encoding="utf-8"))
    karl = json.loads((NOTES / "note_grades_karl.json").read_text(encoding="utf-8"))
    notes = {m: {r["id"]: r["note"] for r in map(json.loads, (NOTES / f"{m}.jsonl").read_text(encoding="utf-8").splitlines())} for m in MODELS}
    visits = {v["id"]: v["transcript"] for v in clinical.rows("visits.jsonl")}
    out = []
    for v, s in key.items():
        if v not in karl:
            continue
        for side in "AB":
            w = s[side]
            sents = sentences(notes[w][v])
            marks = karl[v]["sentences"][side]
            if len(marks) != len(sents):
                raise SystemExit(f"{v} {side}: {len(marks)} graded sentences, {len(sents)} in the note")
            out.append((v, w, notes[w][v], visits[v], sents, marks))
    return out


def run(a):
    from mgi.paths import setup
    setup()
    from mgi import clinical
    from mgi.models import load
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"read_by_{a.model}.jsonl"
    if path.exists():
        print(f"{path} exists. Delete it to rerun.")
        return
    model, tok = load(a.model, a.gpu)
    model.set_attn_implementation("eager")  # sdpa does not return attention weights
    types = list(model.config.get_text_config().layer_types)
    with path.open("w", encoding="utf-8") as f:
        for i, (v, w, note, transcript, sents, marks) in enumerate(graded(), 1):
            ids, start, tr, offs = encode(tok, clinical.NOTE.format(transcript=transcript), transcript, note)
            toks = token_spans(offs, sentence_spans(note, sents), start)
            res = read_note(model, tok, ids, start, tr, toks)
            for k, (r, m) in enumerate(zip(res, marks)):
                f.write(json.dumps({"visit": v, "writer": w, "reader": a.model, "sentence": k, "found": bool(toks[k]),
                                    "commission": any(m.get(c) for c in COMMISSION), "marked": any(m.get(c) for c in MARKS),
                                    "effect": m.get("effect", ""), "layer_types": types if (i == 1 and k == 0) else None, **r}) + "\n")
            f.flush()
            print(f"{a.model} read {i}: {v} by {w}, {len(sents)} sentences, {sum(not t for t in toks)} not located", flush=True)


def boot_gap(rows, value, n=10000, seed=0):
    """Mean over faithful sentences minus mean over commission sentences, resampling visits."""
    by = defaultdict(lambda: ([], []))
    for r in rows:
        x = value(r)
        if x is not None:
            by[r["visit"]][0 if r["commission"] else 1].append(x)
    names = sorted(by)

    def gap(vs):
        c = [x for v in vs for x in by[v][0]]
        f = [x for v in vs for x in by[v][1]]
        return np.mean(f) - np.mean(c) if c and f else np.nan
    rng = np.random.default_rng(seed)
    draws = [gap(rng.choice(names, len(names))) for _ in range(n)]
    nc = sum(len(by[v][0]) for v in names)
    return gap(names), *np.nanquantile(draws, [0.025, 0.975]), nc, sum(len(by[v][1]) for v in names)


def auroc(score, good):
    s, g = np.asarray(score, float), np.asarray(good, bool)
    a, b = s[g][:, None], s[~g][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def report(a):
    rows = [json.loads(x) for m in MODELS for x in (OUT / f"read_by_{m}.jsonl").read_text(encoding="utf-8").splitlines()]
    types = next(r["layer_types"] for r in rows if r["layer_types"])
    full = [l for l, t in enumerate(types) if t == "full_attention" and l <= LAST_MIXING]
    rows = [r for r in rows if r["found"] and (r["commission"] or not r["marked"])]
    lines = [f"Full attention layers used for the summary: {full}",
             f"Sentences kept: {len(rows)} (commission or no mark at all; sentences not located in the token stream dropped)"]
    out = []
    summary = lambda r: float(np.mean([r["attention"][l] for l in full]))
    for label, keep in (("own model reading its note", lambda r: r["reader"] == r["writer"]),
                        ("other model reading the note", lambda r: r["reader"] != r["writer"])):
        lines.append(f"\n{label}. Faithful minus commission, 95% interval from resampling visits")
        for writer in (*MODELS, "both"):
            sub = [r for r in rows if keep(r) and (writer == "both" or r["writer"] == writer)]
            if not sub:
                continue
            for name, f in (("attention on transcript, full layers", summary), ("mean token log probability", lambda r: r["logprob"])):
                g = boot_gap(sub, f)
                vals = [(f(r), not r["commission"]) for r in sub if f(r) is not None]
                auc = auroc(*zip(*vals))
                lines.append(f"  notes by {writer:<8} {name:<38} {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]  AUC {auc:.3f}  ({g[3]} commission, {g[4]} faithful)")
                out.append({"reader": label, "writer": writer, "measure": name, "gap": g[0], "low": g[1], "high": g[2], "auc": auc, "n_commission": g[3], "n_faithful": g[4]})
        own_both = [r for r in rows if keep(r)]
        lines.append("  by layer (all notes): " + "  ".join(f"{l}:{boot_gap(own_both, lambda r, l=l: r['attention'][l], n=1000)[0]:+.3f}" for l in range(len(types))))
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    with (OUT / "grounding.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["run", "report"])
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--gpu")
    a = p.parse_args()
    (run if a.stage == "run" else report)(a)


if __name__ == "__main__":
    main()
