"""Which tensors did medical tuning change, and by how much? Runs on CPU, one tensor at a time.

python scripts/weight_diff.py --base gemma --tuned medgemma
"""
import argparse
import csv
import json
from pathlib import Path

from mgi.paths import RESULTS, load_yaml, setup


def tensor_files(folder):
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.exists():
        return {k: folder / v for k, v in json.loads(index.read_text())["weight_map"].items()}
    from safetensors import safe_open
    with safe_open(folder / "model.safetensors", "pt") as f:
        return {k: folder / "model.safetensors" for k in f.keys()}


def diff(base_dir, tuned_dir):
    from safetensors import safe_open
    a, b = tensor_files(base_dir), tensor_files(tuned_dir)
    handles = {}

    def get(path, key):
        if path not in handles:
            handles[path] = safe_open(path, "pt")
        return handles[path].get_tensor(key)

    rows = []
    for k in sorted(a.keys() & b.keys()):
        x, y = get(a[k], k), get(b[k], k)
        if x.shape != y.shape:
            raise SystemExit(f"Shape mismatch at {k}")
        num = den = 0.0
        for i in range(0, max(1, x.shape[0] if x.ndim else 1), 16384):  # chunks keep the 5.6 GB table manageable
            u, v = (x[i:i + 16384], y[i:i + 16384]) if x.ndim else (x, y)
            u, v = u.float(), v.float()
            num += (v - u).double().pow(2).sum().item()
            den += u.double().pow(2).sum().item()
        rows.append({"tensor": k, "relative_change": (num / den) ** 0.5 if den else float(num > 0), "params": x.numel()})
    return rows, sorted(a.keys() ^ b.keys())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="gemma")
    p.add_argument("--tuned", default="medgemma")
    args = p.parse_args()
    setup()
    from huggingface_hub import snapshot_download
    m = load_yaml("models.yaml")
    dirs = [snapshot_download(m[k]["repo"], local_files_only=True, allow_patterns=["*.json", "*.safetensors"]) for k in (args.base, args.tuned)]
    rows, unmatched = diff(*dirs)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"weight_diff_{args.base}_vs_{args.tuned}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    same = sum(r["relative_change"] == 0 for r in rows)
    print(f"{same} of {len(rows)} tensors identical. {len(unmatched)} present in only one model.")
    for r in sorted(rows, key=lambda r: -r["relative_change"])[:20]:
        print(f"{r['relative_change']:.4f}  {r['tensor']}")
    print("Saved", out)
