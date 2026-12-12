"""Where do the two models' activations differ? (OSF update 4, part B.) Descriptive only.

Both models read the same tokens. For each layer: 1 minus the cosine similarity of their residual streams, and the
size of the difference relative to Gemma 4's activation, averaged over tokens and then texts.

python scripts/act_diff.py              # both models, 3090 and 5080
python scripts/weight_diff.py --base gemma --tuned medgemma
python scripts/weight_diff.py --base gemma_base --tuned medgemma
python scripts/act_diff.py --summary    # adds weight change by layer and part, from the two weight CSVs
"""
import argparse
import csv
import re
from collections import defaultdict

from mgi.paths import RESULTS, setup

setup()
import torch

from mgi import hooks

OUT = RESULTS / "diff"
N = 100
MAX_TOKENS = 512


def texts():
    """100 MedCalc prompts, 100 GSM8K questions no earlier run used, 100 WikiText-103 paragraphs."""
    from datasets import load_dataset

    from mgi.tasks import gsm8k_items, medcalc_items
    d = load_dataset("nsk7153/MedCalc-Bench-Verified")
    med = sorted(medcalc_items(d["test"], d["one_shot"], 300, "direct"), key=lambda x: x["id"])[:N]
    gsm = gsm8k_items(load_dataset("openai/gsm8k", "main", split="test"), 800)[700:800]
    wiki = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]
            if len(t.split()) >= 50 and not t.strip().startswith("=")][:N]
    return {"medcalc": [(x["prompt"], True) for x in med], "gsm8k": [(x["prompt"], True) for x in gsm], "wikitext": [(t, False) for t in wiki]}


def encode(tok, text, as_chat):
    if as_chat:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=not as_chat)["input_ids"][:MAX_TOKENS]
    return {"input_ids": torch.tensor([ids])}


def compare(a, b):
    """a, b: [1, seq, hidden]. Mean over tokens of 1 - cosine, and of |b - a| / |a|."""
    a, b = a[0].float(), b[0].float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    rel = (b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-6)
    return (1 - cos).mean().item(), rel.mean().item()


@torch.no_grad()
def run(a):
    from mgi.models import load

    OUT.mkdir(parents=True, exist_ok=True)
    g, tok = load("gemma", a.gemma_gpu)
    m, _ = load("medgemma", a.medgemma_gpu)
    layers = range(len(hooks.text_model(g).layers))
    dev = {k: (x.get_input_embeddings().weight.device) for k, x in (("g", g), ("m", m))}
    rows = []
    for source, items in texts().items():
        sums = defaultdict(lambda: [0.0, 0.0])
        for i, (text, as_chat) in enumerate(items, 1):
            enc = encode(tok, text, as_chat)
            ag = hooks.capture_only(g, {"input_ids": enc["input_ids"].to(dev["g"])}, layers)
            am = hooks.capture_only(m, {"input_ids": enc["input_ids"].to(dev["m"])}, layers)
            for l in layers:
                c, r = compare(ag[l], am[l])
                sums[l][0] += c
                sums[l][1] += r
            if i % 25 == 0:
                print(f"{source}: {i}/{len(items)}", flush=True)
        rows += [{"source": source, "layer": l, "one_minus_cosine": sums[l][0] / len(items), "relative_difference": sums[l][1] / len(items)} for l in layers]
    with (OUT / "activations.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for source in ("medcalc", "gsm8k", "wikitext"):
        top = sorted((r for r in rows if r["source"] == source), key=lambda r: -r["one_minus_cosine"])[:5]
        print(source, "most different layers:", ", ".join(f"{r['layer']} ({r['one_minus_cosine']:.3f})" for r in top))


PART = [("attention", r"self_attn"), ("mlp", r"\.mlp\."), ("norm", r"norm"), ("per_layer_input", r"per_layer"), ("embedding", r"embed")]


def where(name):
    """(layer or None, part) for a tensor name."""
    m = re.search(r"\.layers\.(\d+)\.", name)
    part = next((p for p, pat in PART if re.search(pat, name)), "other")
    return (int(m.group(1)) if m else None), part


def summary():
    """Weight change by layer and part: square root of summed squared change over summed squared size."""
    lines = []
    for base in ("gemma", "gemma_base"):
        path = RESULTS / f"weight_diff_{base}_vs_medgemma.csv"
        if not path.exists():
            lines.append(f"{path.name} not found. Run weight_diff.py --base {base} first.")
            continue
        rows = list(csv.DictReader(path.open()))
        if any("audio" in r["tensor"] or "vision" in r["tensor"] for r in rows):
            rows = [r for r in rows if "audio" not in r["tensor"] and "vision" not in r["tensor"]]
        # The CSV has relative change and parameter count. Squared size is not stored, so weight by parameter count.
        acc = defaultdict(lambda: [0.0, 0])
        total = [0.0, 0]
        for r in rows:
            layer, part = where(r["tensor"])
            rc, n = float(r["relative_change"]), int(r["params"])
            for key in ((layer, part), (layer, "all")):
                acc[key][0] += rc * n
                acc[key][1] += n
            total[0] += rc * n
            total[1] += n
        lines.append(f"\nMedGemma 2 against {base}: mean relative change {total[0] / total[1]:.5f} (weighted by parameters)")
        for layer in sorted({k[0] for k in acc if k[0] is not None}):
            parts = "  ".join(f"{p} {acc[(layer, p)][0] / acc[(layer, p)][1]:.5f}" for p, _ in PART + [("other", "")] if acc[(layer, p)][1])
            lines.append(f"layer {layer:>2}: all {acc[(layer, 'all')][0] / acc[(layer, 'all')][1]:.5f}   {parts}")
        outside = {p: v for (l, p), v in acc.items() if l is None and p != "all"}
        lines.append("outside layers: " + "  ".join(f"{p} {v[0] / v[1]:.5f}" for p, v in outside.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    (OUT / "weights_by_layer.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gemma-gpu", default="3090")
    p.add_argument("--medgemma-gpu", default="5080")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    summary() if a.summary else run(a)


if __name__ == "__main__":
    main()
