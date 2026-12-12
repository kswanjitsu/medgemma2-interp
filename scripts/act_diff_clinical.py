"""The activation comparison of update 4 (act_diff.py) on two clinical text sources. (OSF update 6, part D.)

act_diff.py stays as hashed in update 4. This reuses its encode() and compare() on:
  noharm   100 of the 720 NOHARM Yes or No prompts (every 7th, sorted by id): case story plus one proposed action
  visits   the 57 PriMock57 visit prompts that ask for a SOAP note (first 512 tokens, as in update 4)

python scripts/act_diff_clinical.py      # writes results/diff/activations_clinical.csv
"""
import csv

from mgi.paths import setup

setup()
import torch

import act_diff as ad
from mgi import clinical, hooks


def texts():
    know = sorted(clinical.know_items(), key=lambda x: x["id"])[::7][:ad.N]
    visits = [v for v in clinical.rows("visits.jsonl") if v["source"] == "PriMock57"]
    return {"noharm": [(x["prompt"], True) for x in know],
            "visits": [(clinical.NOTE.format(transcript=v["transcript"]), True) for v in visits]}


@torch.no_grad()
def main():
    from mgi.models import load
    g, tok = load("gemma", "3090")
    m, _ = load("medgemma", "5080")
    layers = range(len(hooks.text_model(g).layers))
    dev = {k: x.get_input_embeddings().weight.device for k, x in (("g", g), ("m", m))}
    rows = []
    for source, items in texts().items():
        sums = {l: [0.0, 0.0] for l in layers}
        for text, as_chat in items:
            enc = ad.encode(tok, text, as_chat)
            ag = hooks.capture_only(g, {"input_ids": enc["input_ids"].to(dev["g"])}, layers)
            am = hooks.capture_only(m, {"input_ids": enc["input_ids"].to(dev["m"])}, layers)
            for l in layers:
                c, r = ad.compare(ag[l], am[l])
                sums[l][0] += c
                sums[l][1] += r
        rows += [{"source": source, "layer": l, "one_minus_cosine": sums[l][0] / len(items), "relative_difference": sums[l][1] / len(items)} for l in layers]
        top = sorted(rows[-len(layers):], key=lambda r: -r["one_minus_cosine"])[:5]
        print(f"{source} ({len(items)} texts) most different layers:", ", ".join(f"{r['layer']} ({r['one_minus_cosine']:.3f})" for r in top), flush=True)
    ad.OUT.mkdir(parents=True, exist_ok=True)
    with (ad.OUT / "activations_clinical.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
