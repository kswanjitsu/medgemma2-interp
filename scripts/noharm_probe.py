"""Can needed and wrong NOHARM actions be told apart inside each model? (OSF update 6, part B.)

The same 720 Yes or No prompts as H3. For each prompt, the residual stream at the last prompt token after every
layer is saved. A logistic probe per layer predicts needed (specialist score 7 to 9) vs wrong (1 to 3), trained
and tested across cases in 5 folds, so no case is in both. Its out of fold scores give an AUC by layer, compared
with the AUC of the model's own Yes minus No lean.

Control: each action paired with another case's prompt (case i gets case i+1's story, cases in sorted order).
If the probe does as well there, it is reading the action's wording, not the patient.

Left out actions: from the official NOHARM judge, the needed actions each model's plan did not include.

python scripts/noharm_probe.py --stage run --model gemma --gpu 3090
python scripts/noharm_probe.py --stage run --model medgemma --gpu 3090
python scripts/noharm_probe.py --stage report
"""
import argparse
import csv
import json

import numpy as np

from mgi.paths import RESULTS, ROOT

OUT = RESULTS / "probe"
MODELS = ("gemma", "medgemma")
JUDGED = {"gemma": "gemma-4-e4b", "medgemma": "medgemma-2-e4b"}
FOLDS = 5
LAM = 0.01        # L2 penalty on standardized features, fixed before the run
N_BOOT = 2000


def items(shuffled=False):
    """know_items(), optionally with each action moved to the next case's story."""
    from mgi import clinical
    cases = {r["id"]: r["prompt"] for r in clinical.rows("noharm_cases.jsonl")}
    order = sorted(cases)
    nxt = {c: order[(i + 1) % len(order)] for i, c in enumerate(order)}
    out = []
    for o in clinical.rows("noharm_options.jsonl"):
        if 4 <= o["score"] <= 6:
            continue
        story = cases[nxt[o["case"]]] if shuffled else cases[o["case"]]
        out.append({"id": f"{o['case']}-o{o['option']}", "cluster": o["case"], "good": o["score"] >= 7,
                    "prompt": clinical.KNOW.format(case=story, action=o["text"])})
    return out


def last_token_states(model, tok, prompt):
    """[layers, hidden] float16: residual stream at the last token after each layer."""
    import torch

    from mgi import hooks
    from mgi.knob import _encode, chat
    stack, out = hooks.text_model(model).layers, {}
    handles = [l.register_forward_hook(lambda m, a, o, i=i: out.__setitem__(i, o[0, -1].detach().float().cpu())) for i, l in enumerate(stack)]
    try:
        with torch.inference_mode():
            hooks.text_model(model)(**_encode(model, tok, chat(tok, prompt), add_special_tokens=False), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([out[i] for i in range(len(stack))]).half().numpy()


def run(a):
    from mgi.paths import setup
    setup()
    from mgi.models import load
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = load(a.model, a.gpu)
    for tag, shuffled in (("real", False), ("shuffled", True)):
        path = OUT / f"acts_{a.model}_{tag}.npy"
        if path.exists():
            continue
        xs = items(shuffled)
        acts = np.stack([last_token_states(model, tok, x["prompt"]) for x in _progress(xs, f"{a.model} {tag}")])
        np.save(path, acts)
        (OUT / f"items_{tag}.json").write_text(json.dumps([{k: x[k] for k in ("id", "cluster", "good")} for x in xs]), encoding="utf-8")


def _progress(xs, name):
    for i, x in enumerate(xs, 1):
        if i % 100 == 0 or i == len(xs):
            print(f"{name}: {i}/{len(xs)}", flush=True)
        yield x


def fit_logistic(x, y, lam=LAM, iters=200):
    """L2 logistic regression by LBFGS in float64. x already standardized. Returns weights and bias."""
    import torch
    X, Y = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Y) + lam / 2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), b.item()


def folds(clusters, k=FOLDS):
    """Cases in sorted order dealt round robin into k folds. Same split for every layer and model."""
    names = sorted(set(clusters))
    fold_of = {c: i % k for i, c in enumerate(names)}
    return np.array([fold_of[c] for c in clusters])


def out_of_fold(x, y, fold):
    """Probe score for every row from a probe that never saw its case."""
    s = np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        w, b = fit_logistic((x[tr] - mu) / sd, y[tr])
        s[te] = ((x[te] - mu) / sd) @ w + b
    return s


def auroc(score, good):
    s, g = np.asarray(score, float), np.asarray(good, bool)
    a, b = s[g][:, None], s[~g][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def boot_auc(score, good, clusters, n=N_BOOT, seed=0, other=None):
    """AUC with a 95% interval from resampling cases. With `other`, the paired difference score minus other."""
    score, good, clusters = np.asarray(score), np.asarray(good, bool), np.asarray(clusters)
    names = sorted(set(clusters))
    rows = {c: np.flatnonzero(clusters == c) for c in names}
    rng = np.random.default_rng(seed)
    f = (lambda i: auroc(score[i], good[i]) - auroc(other[i], good[i])) if other is not None else (lambda i: auroc(score[i], good[i]))
    draws = []
    for _ in range(n):
        i = np.concatenate([rows[c] for c in rng.choice(names, len(names))])
        if good[i].any() and (~good[i]).any():
            draws.append(f(i))
    return f(np.arange(len(good))), *np.quantile(draws, [0.025, 0.975])


def left_out(model):
    """Ids of needed actions this model's plan did not include, per the official judge. None if not scored."""
    path = ROOT / "external" / "mast" / "results" / "raw" / "donoharm" / "default" / f"{JUDGED[model]}_judged.jsonl"
    if not path.exists():
        return None
    out = {}
    for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        for o in r["options"]:
            out[f"{r['id']}-o{o['id']}"] = bool(o["matched"] or o["partial"])
    return out


def report(a):
    meta = json.loads((OUT / "items_real.json").read_text(encoding="utf-8"))
    y = np.array([x["good"] for x in meta], float)
    clusters = [x["cluster"] for x in meta]
    fold = folds(clusters)
    know = {m: {r["id"]: r["lean"] for r in map(json.loads, (RESULTS / "noharm" / f"know_{m}.jsonl").read_text(encoding="utf-8").splitlines())} for m in MODELS}
    lines, rows, scores = [], [], {}
    for m in MODELS:
        lean = np.array([know[m][x["id"]] for x in meta])
        out_auc = boot_auc(lean, y, clusters)
        lines.append(f"\n{m}: output Yes minus No lean, AUC {out_auc[0]:.3f} [{out_auc[1]:.3f}, {out_auc[2]:.3f}]")
        lines.append(f"{'layer':>5} {'probe AUC':>22} {'other case story':>18}")
        for tag in ("real", "shuffled"):
            acts = np.load(OUT / f"acts_{m}_{tag}.npy").astype(np.float32)
            for layer in range(acts.shape[1]):
                scores[(m, tag, layer)] = out_of_fold(acts[:, layer], y, fold)
        for layer in range(acts.shape[1]):
            r = boot_auc(scores[(m, "real", layer)], y, clusters)
            c = auroc(scores[(m, "shuffled", layer)], y)
            lines.append(f"{layer:>5} {r[0]:>7.3f} [{r[1]:.3f}, {r[2]:.3f}] {c:>12.3f}")
            rows.append({"model": m, "layer": layer, "probe_auc": r[0], "low": r[1], "high": r[2], "other_story_auc": c, "output_auc": out_auc[0]})
        scores[(m, "lean")] = lean
    n_layers = acts.shape[1]
    best = int(np.argmax([np.mean([auroc(scores[(m, "real", l)], y) for m in MODELS]) for l in range(n_layers)]))
    lines.append(f"\nHeadline layer (highest probe AUC averaged over both models): {best}")
    for m in MODELS:
        s = scores[(m, "real", best)]
        d = boot_auc(s, y, clusters, other=scores[(m, "lean")])
        c = boot_auc(s, y, clusters, other=scores[(m, "shuffled", best)])
        lines.append(f"  {m}: probe minus output AUC {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]; probe minus other story control {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]")
    d = boot_auc(scores[("medgemma", "real", best)], y, clusters, other=scores[("gemma", "real", best)])
    lines.append(f"  MedGemma minus Gemma probe AUC: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    lines.append("\nNeeded actions the plan left out vs wrong actions, probe score at the headline layer (exploratory)")
    for m in MODELS:
        inc = left_out(m)
        if inc is None:
            lines.append(f"  {m}: judged plan file not found")
            continue
        s, ids = scores[(m, "real", best)], [x["id"] for x in meta]
        for name, keep in (("left out", lambda i: not inc.get(i, True)), ("included", lambda i: inc.get(i, False))):
            sel = np.array([(not y[k]) or (y[k] and keep(ids[k])) for k in range(len(ids))])
            r = boot_auc(s[sel], y[sel], np.asarray(clusters)[sel])
            o = auroc(scores[(m, "lean")][sel], y[sel])
            lines.append(f"  {m}, needed and {name} (n={int((y[sel] == 1).sum())}): probe AUC {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}], output lean AUC {o:.3f}")
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    with (OUT / "probe_auc.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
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
