"""Layer swap (OSF update 4, part A). At which layers does MedGemma 2's state carry the formulas Gemma 4 lacks?

Each model reads a prompt followed by a fixed answer text. The score is the mean log probability of the answer
tokens. Nothing is generated. After one layer, at every position, the host's residual stream is replaced with
the donor's (swap), or has a control change of the same size added (random, generic). Both directions, all layers.

python scripts/swap_test.py --stage run      # both models, 3090 and 5080. Stop and rerun any time.
python scripts/swap_test.py --stage report   # recovery by layer, intervals, controls

Items come from the formula check (formula_grades.json, the official marks):
  main        formula prompts, the calculators where only MedGemma 2 wrote a right formula. Answer: MedGemma's formula
  both        formula prompts where both were right. Answer: MedGemma's formula. Shows how much is wording
  gemma_only  formula prompts where only Gemma 4 was right. Answer: Gemma's formula
  patient     step 1 plain questions from the main calculators that MedGemma 2 got right. Answer: MedGemma's answer
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np

from mgi.paths import RESULTS, setup

setup()
import torch

from mgi import hooks

OUT = RESULTS / "swap"
MODELS = ("gemma", "medgemma")
SETS = {("wrong", "right"): "main", ("right", "right"): "both", ("right", "wrong"): "gemma_only"}
CONDS = ("swap", "random", "generic")
LAST_MIXING = 22  # hooks.last_mixing_layer() for E4B; run() checks it


def read(path):
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def formula_sets(grades, sides):
    """Calculator id -> set name, from the blinded marks. Calculators where neither was right are left out."""
    out = {}
    for cid, m in grades.items():
        s = sides(cid)
        key = tuple(m.get(next(k for k in "AB" if s[k] == model)) for model in MODELS)
        if key in SETS:
            out[cid] = SETS[key]
    return out


def build_items(cards, recall, plain, patients, grades, sides):
    """cards: formula prompts by calculator. recall: model -> {cid: row}. plain: MedGemma's step 1 rows.
    patients: step 1 prompts by question id."""
    sets, items = formula_sets(grades, sides), []
    for c in cards:
        name = sets.get(c["id"])
        if name:
            writer = "gemma" if name == "gemma_only" else "medgemma"
            row = recall[writer][c["id"]]
            if row["finished"]:
                items.append({"id": f"formula-{c['id']}", "set": name, "cluster": c["id"], "prompt": c["prompt"], "answer": row["output"]})
    main = {c for c, s in sets.items() if s == "main"}
    for qid, r in sorted(plain.items()):
        if r["cluster"] in main and r["correct"] and r["finished"]:
            items.append({"id": qid, "set": "patient", "cluster": r["cluster"], "prompt": patients[qid]["prompt"], "answer": r["output"]})
    return items


def encode(tok, prompt, answer):
    """Token ids for chat prompt + answer, and where the answer starts. Tokenized apart so the boundary is exact."""
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = tok(head, add_special_tokens=False)["input_ids"]
    b = tok(answer, add_special_tokens=False)["input_ids"]
    return torch.tensor([a + b]), len(a)


@torch.no_grad()
def score(model, ids, start):
    """Mean log probability of the answer tokens, and every layer's residual stream on CPU."""
    device = model.get_input_embeddings().weight.device
    device = device if device.type != "meta" else "cpu"
    acts, logits = hooks.capture(model, {"input_ids": ids.to(device)}, range(len(hooks.text_model(model).layers)))
    return answer_logprob(logits, ids, start), acts


def answer_logprob(logits, ids, start):
    lp = logits[0, start - 1:-1].float().log_softmax(-1)
    return lp.gather(-1, ids[0, start:].to(lp.device)[:, None]).mean().item()


@torch.no_grad()
def run_layer(model, ids, start, layer, cond, donor, host, generic_dir, seed):
    """One forward pass of the host with a change after `layer`. donor/host: [1, seq, hidden] on CPU."""
    device = model.get_input_embeddings().weight.device
    device = device if device.type != "meta" else "cpu"
    if cond == "swap":
        ctx = hooks.patch(model, layer, donor)
    else:
        size = (donor.float() - host.float()).norm(dim=-1, keepdim=True)  # [1, seq, 1], length of the real change per position
        if cond == "random":
            d = torch.randn(host.shape, generator=torch.Generator().manual_seed(seed))
        else:
            d = generic_dir.view(1, 1, -1).expand(host.shape).clone()
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12) * size
        ctx = hooks.steer(model, layer, d)
    with ctx:
        logits = model(input_ids=ids.to(device), use_cache=False, logits_to_keep=0).logits
    return answer_logprob(logits, ids, start)


def mean_diffs(models, tok, items):
    """Per item, per layer: mean over positions of MedGemma minus Gemma, for the generic control. Also the clean scores."""
    path = OUT / "clean.pt"
    saved = torch.load(path) if path.exists() else {}
    for i, x in enumerate(items, 1):
        if x["id"] in saved:
            continue
        ids, start = encode(tok, x["prompt"], x["answer"])
        (sg, ag), (sm, am) = (score(models[m], ids, start) for m in MODELS)
        saved[x["id"]] = {"gemma": sg, "medgemma": sm, "n": ids.shape[1] - start,
                          "diff": torch.stack([(am[l].float() - ag[l].float())[0].mean(0) for l in sorted(ag)])}
        torch.save(saved, path)
        print(f"clean {i}/{len(items)}  {x['id']}  gemma {sg:.3f}  medgemma {sm:.3f}", flush=True)
    return saved


def generic_direction(clean, items, x, layer):
    """Average MedGemma minus Gemma difference at `layer`, from items of the same kind on other calculators."""
    kind = x["set"] == "patient"
    others = [clean[y["id"]]["diff"][layer] for y in items if (y["set"] == "patient") == kind and y["cluster"] != x["cluster"]]
    return torch.stack(others).mean(0)


def run(a):
    from mgi.models import load

    import formula_check as fc
    from mgi.tasks import medcalc_items

    OUT.mkdir(parents=True, exist_ok=True)
    test, shots = fc.medcalc()
    plain = fc.step1("medgemma")
    cards = fc.recall_items(test, shots, set(plain))
    patients = {x["id"]: x for x in medcalc_items(test, shots, len(plain), "direct")}
    recall = {m: fc.read(fc.OUT / f"{m}_recall.jsonl") for m in MODELS}
    grades = json.loads((fc.OUT / "formula_grades.json").read_text(encoding="utf-8"))
    items = build_items(cards, recall, plain, patients, grades, fc.sides)
    if a.limit:
        items = [x for s in ("main", "both", "gemma_only", "patient") for x in [y for y in items if y["set"] == s][:a.limit]]
    (OUT / "items.json").write_text(json.dumps([{k: x[k] for k in ("id", "set", "cluster")} for x in items], indent=1), encoding="utf-8")
    print({s: sum(x["set"] == s for x in items) for s in ("main", "both", "gemma_only", "patient")}, flush=True)

    loaded = {m: load(m, g) for m, g in (("gemma", a.gemma_gpu), ("medgemma", a.medgemma_gpu))}
    models, toks = {m: v[0] for m, v in loaded.items()}, {m: v[1] for m, v in loaded.items()}
    probe = "Creatinine clearance (mL/min) = (140 - age) x weight / (72 x SCr)"
    if toks["gemma"](probe)["input_ids"] != toks["medgemma"](probe)["input_ids"]:
        raise SystemExit("The two tokenizers differ, so the swap is not position by position.")
    tok = toks["gemma"]
    last = hooks.last_mixing_layer(models["gemma"])
    if last != LAST_MIXING and not a.limit:
        raise SystemExit(f"Expected the last mixing layer to be {LAST_MIXING}, got {last}.")
    n_layers = len(hooks.text_model(models["gemma"]).layers)

    clean = mean_diffs(models, tok, items)
    path = OUT / "swap.jsonl"
    done = {r["id"] for r in read_rows(path)}
    with path.open("a", encoding="utf-8") as f:
        for i, x in enumerate(items, 1):
            if x["id"] in done:
                continue
            ids, start = encode(tok, x["prompt"], x["answer"])
            _, acts = zip(*(score(models[m], ids, start) for m in MODELS))
            acts = dict(zip(MODELS, acts))
            rows = []
            for host, donor in (("gemma", "medgemma"), ("medgemma", "gemma")):
                sign = 1 if host == "gemma" else -1  # the generic shift points from host toward donor
                for layer in range(n_layers):
                    g = sign * generic_direction(clean, items, x, layer)
                    for cond in CONDS:
                        s = run_layer(models[host], ids, start, layer, cond, acts[donor][layer], acts[host][layer], g,
                                      seed=seed_for(x["id"], host, layer))
                        rows.append({"id": x["id"], "set": x["set"], "cluster": x["cluster"], "host": host, "layer": layer,
                                     "cond": cond, "score": s, "after_kv_layers": layer > last})
            f.write(json.dumps({"id": x["id"], "rows": rows}) + "\n")
            f.flush()
            print(f"swap {i}/{len(items)}  {x['id']}  ({x['set']})", flush=True)


def seed_for(item_id, host, layer):
    """Fixed across runs. Python's hash() changes between runs, so it is not used."""
    return int.from_bytes(hashlib.sha256(f"{item_id}|{host}|{layer}".encode()).digest()[:4], "little") % 2**31


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def recovery_table(clean, rows):
    """{(set, host, cond): {layer: {cluster: [recovery per item]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        c = clean[r["id"]]
        host, donor = c[r["host"]], c["medgemma" if r["host"] == "gemma" else "gemma"]
        if abs(donor - host) < 1e-6:
            continue
        out[(r["set"], r["host"], r["cond"])][r["layer"]][r["cluster"]].append((r["score"] - host) / (donor - host))
    return out


def boot(by_cluster, n_boot=10000, seed=0):
    """Mean over items, resampling whole calculators. Returns mean, low, high (95%)."""
    names = sorted(by_cluster)
    sums = np.array([sum(by_cluster[k]) for k in names])
    sizes = np.array([len(by_cluster[k]) for k in names])
    draw = np.random.default_rng(seed).integers(0, len(names), (n_boot, len(names)))
    b = sums[draw].sum(1) / sizes[draw].sum(1)
    return sums.sum() / sizes.sum(), *np.quantile(b, [0.025, 0.975])


def boot_diff(a, b, n_boot=10000, seed=0):
    """Mean of a minus b, paired by item, resampling calculators."""
    return boot({k: [x - y for x, y in zip(a[k], b[k])] for k in a}, n_boot, seed)


def report(a):
    clean = torch.load(OUT / "clean.pt")
    rows = [r for x in read_rows(OUT / "swap.jsonl") for r in x["rows"]]
    table = recovery_table(clean, rows)
    lines, csv_rows = [], []
    for s in ("main", "both", "gemma_only", "patient"):
        for host in MODELS:
            swap = table.get((s, host, "swap"))
            if not swap:
                continue
            donor = "medgemma" if host == "gemma" else "gemma"
            n = sum(len(v) for v in swap[0].values())
            lines.append(f"\n{s}: {host} hosting {donor}'s state, {n} items on {len(swap[0])} calculators")
            lines.append(f"{'layer':>5} {'swap':>20} {'rise from layer before':>24} {'random':>8} {'generic':>8}  beats both controls")
            first50, rising, beat = None, [], []
            for layer in sorted(swap):
                m, lo, hi = boot(swap[layer])
                r = boot_diff(swap[layer], swap[layer - 1]) if layer else boot(swap[layer])
                ctrl = {c: boot(table[(s, host, c)][layer])[0] for c in ("random", "generic")}
                beats = all(boot_diff(swap[layer], table[(s, host, c)][layer])[1] > 0 for c in ("random", "generic"))
                flag = " *" if layer > LAST_MIXING else ""
                lines.append(f"{layer:>5} {m:>7.2f} [{lo:+.2f}, {hi:+.2f}] {r[0]:>+9.2f} [{r[1]:+.2f}, {r[2]:+.2f}] {ctrl['random']:>8.2f} {ctrl['generic']:>8.2f}  {'yes' if beats else 'no'}{flag}")
                if first50 is None and m >= 0.5:
                    first50 = layer
                    beat = beats
                if r[1] > 0:
                    rising.append(layer)
                csv_rows.append({"set": s, "host": host, "layer": layer, "swap": m, "low": lo, "high": hi, "rise": r[0],
                                 "rise_low": r[1], "rise_high": r[2], **ctrl, "beats_controls": beats})
            lines.append(f"First layer with recovery of 0.5 or more: {first50} (beats both controls there: {'yes' if beat else 'no'}). "
                         f"Layers where recovery rises, interval above zero: {rising or 'none'}")
    lines.append("\n* after layer 22: layers 24 to 41 still use the host's keys and values from layers 22 and 23.")
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    with (OUT / "recovery.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, csv_rows[0])
        w.writeheader()
        w.writerows(csv_rows)
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["run", "report"])
    p.add_argument("--gemma-gpu", default="3090")
    p.add_argument("--medgemma-gpu", default="5080")
    p.add_argument("--limit", type=int, help="items per set, for a quick test")
    a = p.parse_args()
    (run if a.stage == "run" else report)(a)


if __name__ == "__main__":
    main()
