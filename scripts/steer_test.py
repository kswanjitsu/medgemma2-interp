"""H2 in the OSF registration: can a push inside Gemma 4 recover MedGemma's lead on MedCalc?

find     both models read the same step 1 answers (search half only) and we average the activations
search   18 settings (2 directions, 3 layers, 3 strengths) on 78 search questions
refine   the best 3 on the rest of the search questions and 100 GSM8K questions, then pick one
test     the pick, plain Gemma and MedGemma, once, on questions nobody has answered, plus 300 GSM8K questions
random   20 random directions on the same test questions. Skipped if the pick already misses a rule it cannot recover from
report   the verdict

Use run_steer.ps1. Finished items are skipped, so it can be stopped and rerun.
"""
import argparse
import gc
import json
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch

from mgi.paths import RESULTS, setup

setup()
from mgi import hooks, knob
from mgi.stats import paired_gap
from mgi.tasks import gsm8k_items, medcalc_items

OUT = RESULTS / "steer"
SEARCH = set("4 5 8 9 10 11 17 18 20 22 23 27 30 31 32 36 40 43 44 48 51 56 58 61 62 64".split())
TEST = set("2 3 6 7 15 16 19 21 24 25 26 28 29 33 38 39 45 46 49 57 59 60 63 65 66 67".split())
LAYERS, STRENGTHS, N_RANDOM = (10, 21, 30), (0.05, 0.1, 0.2), 20  # strength is a share of the normal activation size
KINDS = ("tuned", "example")
# tuned:   MedGemma minus Gemma, both reading MedGemma's plain answers
# example: Gemma with the worked example in view minus Gemma without it, both reading the same answers


def read(path):
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def step1(model, task="medcalc_direct"):
    return read(RESULTS / "step1_regraded" / model / f"{task}.jsonl")


def data():
    from datasets import load_dataset

    d = load_dataset("nsk7153/MedCalc-Bench-Verified")
    return list(d["test"]), list(d["one_shot"]), list(load_dataset("openai/gsm8k", "main", split="test"))


def question_sets(test, shots, gsm):
    seen = set(step1("gemma"))
    items = medcalc_items(test, shots, len(test), "direct")
    old = [x for x in items if x["id"] in seen and x["cluster"] in SEARCH]
    count, first, rest = defaultdict(int), [], []
    for x in old:
        (first if count[x["cluster"]] < 3 else rest).append(x)
        count[x["cluster"]] += 1
    g = gsm8k_items(gsm, 700)
    return {"search": first, "refine": rest, "test": [x for x in items if x["id"] not in seen and x["cluster"] in TEST],
            "gsm_refine": g[600:700], "gsm_test": g[300:600]}


def reading_pairs(test, shots, model):
    """(name, calculator, prompt, answer) for each text this model reads. Search half only."""
    ids = set(step1("gemma"))
    plain, shown = ({x["id"]: x for x in medcalc_items(test, shots, len(ids), c)} for c in ("direct", "worked_example"))
    keep = sorted(i for i in ids if plain[i]["cluster"] in SEARCH)
    out, med, gem = [], step1("medgemma"), step1("gemma", "medcalc_worked_example")
    for i in keep:
        c = plain[i]["cluster"]
        if med[i]["finished"]:
            out.append(("tuned", c, plain[i]["prompt"], med[i]["output"]))
        if model == "gemma" and gem[i]["finished"]:
            out += [("without", c, plain[i]["prompt"], gem[i]["output"]), ("with", c, shown[i]["prompt"], gem[i]["output"])]
    return out


def mean_activations(model, tok, pairs):
    """{name: {layer: mean over answer tokens, then questions, then calculators}}, and the typical size on plain answers."""
    sums, size = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for n, (name, cluster, prompt, answer) in enumerate(pairs, 1):
        head, tail = (knob._encode(model, tok, t, add_special_tokens=False)["input_ids"] for t in (knob.chat(tok, prompt), answer))
        ids = torch.cat([head, tail], 1)
        acts = hooks.capture_only(model, {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, LAYERS)
        for i in LAYERS:
            x = acts[i][0, head.shape[1]:].float()
            sums[name, i][cluster].append(x.mean(0))
            if name == "tuned":
                size[i].append(x.norm(dim=-1).mean().item())
        if n % 50 == 0 or n == len(pairs):
            print(f"read {n}/{len(pairs)} texts", flush=True)
    means = {k: torch.stack([torch.stack(v).mean(0) for _, v in sorted(by.items())]).mean(0) for k, by in sums.items()}
    return means, {i: float(np.mean(v)) for i, v in size.items()}


def direction(kind, layer):
    """Unit direction, and Gemma's typical activation size at that layer."""
    g = torch.load(OUT / "means_gemma.pt")
    if kind == "example":
        d = g["means"]["with", layer] - g["means"]["without", layer]
    else:
        d = torch.load(OUT / "means_medgemma.pt")["means"]["tuned", layer] - g["means"]["tuned", layer]
    return d / d.norm(), g["size"][layer]


def settings():
    return [(k, l, s) for k in KINDS for l in LAYERS for s in STRENGTHS]


def name(s):
    return f"{s[0]}_L{s[1]}_{round(s[2] * 100)}"


def share(rows):
    return sum(r["correct"] for r in rows.values()) / len(rows)


def ranked():
    """Best first on the search questions. Ties go to the weaker push, then the earlier layer, then 'tuned'."""
    return sorted(settings(), key=lambda s: (-share(read(OUT / f"search_{name(s)}.jsonl")), s[2], s[1], KINDS.index(s[0])))


def pick():
    """Of the top 3, the best over all search questions that costs at most 5 points on GSM8K. If none, the one that costs least."""
    base, table = share(read(OUT / "gsm_refine_plain.jsonl")), []
    for s in ranked()[:3]:
        both = read(OUT / f"search_{name(s)}.jsonl") | read(OUT / f"refine_{name(s)}.jsonl")
        table.append((s, share(both), base - share(read(OUT / f"gsm_refine_{name(s)}.jsonl"))))
    ok = [t for t in table if t[2] <= 0.05 + 1e-9]
    best = max(ok, key=lambda t: t[1]) if ok else min(table, key=lambda t: t[2])
    return best[0], table


def jobs(stage):
    """(file, question set, model, push). push is None, a setting, or (setting, random seed)."""
    if stage == "search":
        return [(f"search_{name(s)}", "search", "gemma", s) for s in settings()]
    if stage == "refine":
        out = [("gsm_refine_plain", "gsm_refine", "gemma", None)]
        for s in ranked()[:3]:
            out += [(f"refine_{name(s)}", "refine", "gemma", s), (f"gsm_refine_{name(s)}", "gsm_refine", "gemma", s)]
        return out
    chosen = tuple(json.loads((OUT / "choice.json").read_text())["setting"])
    if stage == "test":  # even positions go to the first card, odd to the second
        return [("test_steered", "test", "gemma", chosen), ("test_plain", "test", "gemma", None),
                ("gsm_test_steered", "gsm_test", "gemma", chosen), ("gsm_test_plain", "gsm_test", "gemma", None),
                ("test_medgemma", "test", "medgemma", None)]
    return [(f"test_random_{i:02d}", "test", "gemma", (chosen, i)) for i in range(N_RANDOM)]


def pushed(model, push):
    if push is None:
        return nullcontext()
    s, seed = push if isinstance(push[0], tuple) else (push, None)
    vec, size = direction(s[0], s[1])
    return hooks.steer(model, s[1], vec if seed is None else hooks.random_like(vec, seed=1000 + seed), s[2] * size)


def run(a):
    from mgi.models import load
    from run_eval import run_items

    OUT.mkdir(parents=True, exist_ok=True)
    test, shots, gsm = data()
    if a.stage == "find":
        path = OUT / f"means_{a.model}.pt"
        if path.exists():
            return print(f"{a.model} find: already done")
        model, tok = load(a.model, a.gpu)
        means, size = mean_activations(model, tok, reading_pairs(test, shots, a.model))
        return torch.save({"means": means, "size": size}, path)
    sets, loaded, model = question_sets(test, shots, gsm), None, None
    for file, which, name_, push in jobs(a.stage)[a.shard::a.shards]:
        path = OUT / f"{file}.jsonl"
        done = read(path)
        items = [x for x in sets[which] if x["id"] not in done]
        if not items:
            continue
        if loaded != name_:
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            (model, tok), loaded = load(name_, a.gpu), name_
        with pushed(model, push):
            run_items(model, tok, items, path, a, file)


def choose():
    if (OUT / "choice.json").exists():
        return print("Setting already chosen:", (OUT / "choice.json").read_text())
    best, table = pick()
    for s, acc, lost in table:
        print(f"{name(s):<20} MedCalc {100 * acc:.1f}%   GSM8K lost {100 * lost:+.1f} points")
    (OUT / "choice.json").write_text(json.dumps({"setting": best, "name": name(best)}))
    print("Chosen:", name(best))


def verdict():
    """Returns (lines, whether the random runs can still change the answer, final answer or None)."""
    r = {k: read(OUT / f"{k}.jsonl") for k in ("test_plain", "test_steered", "test_medgemma", "gsm_test_plain", "gsm_test_steered")}
    ids = sorted(r["test_plain"])
    if not ids or any(sorted(r[k]) != ids for k in ("test_steered", "test_medgemma")) or not r["gsm_test_plain"].keys() == r["gsm_test_steered"].keys() != set():
        raise SystemExit("The test runs are not finished.")
    lines, clusters = [], [r["test_plain"][i]["cluster"] for i in ids]

    def compare(keep, label):
        ok = {k: np.array([r[k][i]["correct"] for i in keep], float) for k in ("test_plain", "test_steered", "test_medgemma")}
        c = [r["test_plain"][i]["cluster"] for i in keep]
        gap, g0, g1 = paired_gap(ok["test_plain"], ok["test_medgemma"], c, level=0.95)
        rec, r0, r1 = paired_gap(ok["test_plain"], ok["test_steered"], c, level=0.95)
        lines.append(f"{label}: n={len(keep)}, Gemma {100 * ok['test_plain'].mean():.1f}, steered {100 * ok['test_steered'].mean():.1f}, MedGemma {100 * ok['test_medgemma'].mean():.1f}")
        lines.append(f"  gap {gap:+.1f} [{g0:+.1f}, {g1:+.1f}], recovered {rec:+.1f} [{r0:+.1f}, {r1:+.1f}] points" + (f", {100 * rec / gap:.0f}% of the gap" if gap > 0 else ""))
        return gap, rec

    gap, rec = compare(ids, "All questions")
    bad = {k: {i for i in ids if r[k][i]["status"] != "ok" or not r[k][i]["finished"]} for k in ("test_plain", "test_steered", "test_medgemma")}
    lines.append("  unreadable or cut off: " + ", ".join(f"{k[5:]} {len(v)}" for k, v in bad.items()))
    if max(map(len, bad.values())) > 0.1 * len(ids):
        compare([i for i in ids if not any(i in v for v in bad.values())], "FLAG, over 10%. Without those questions")
    lost = 100 * (share(r["gsm_test_plain"]) - share(r["gsm_test_steered"]))
    lines.append(f"GSM8K lost: {lost:+.1f} points (limit 5)")
    if gap <= 5 + 1e-9:
        return lines, False, "NOT TESTABLE. The gap on the new questions is 5 points or less."
    if rec < gap / 2 - 1e-9 or lost > 5 + 1e-9:
        return lines, False, "H2 NOT SUPPORTED. " + ("It recovered less than half the gap." if rec < gap / 2 - 1e-9 else "It cost too much general math.")
    rand = [read(OUT / f"test_random_{i:02d}.jsonl") for i in range(N_RANDOM)]
    if any(sorted(x) != ids for x in rand):
        return lines, True, None
    best = max(map(share, rand))
    lines.append(f"Best of {N_RANDOM} random pushes: {100 * best:.1f}")
    return lines, False, "H2 SUPPORTED." if share(r["test_steered"]) > best else "H2 NOT SUPPORTED. A random push did as well."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["find", "search", "refine", "choose", "test", "random", "report"])
    p.add_argument("--model", choices=["gemma", "medgemma"])
    p.add_argument("--gpu")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    a = p.parse_args()
    a.thinking = False
    if a.stage == "choose":
        return choose()
    if a.stage == "report":
        lines, more, final = verdict()
        print("\n".join(lines))
        print("\n" + (final or "Passed so far. The random runs decide it."))
        (OUT / "report.txt").write_text("\n".join(lines + [final or "Random runs needed."]), encoding="utf-8")
        raise SystemExit(3 if more else 0)  # 3 tells run_steer.ps1 to do the random runs
    run(a)


if __name__ == "__main__":
    main()
