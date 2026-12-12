"""Check GPUs, RAM for weights, and free space on D. Downloads nothing."""
import shutil

from mgi.paths import load_yaml, setup

hf = setup()
import torch

print(f"Models go to: {hf}")
free = shutil.disk_usage(hf).free / 1e9
models = load_yaml("models.yaml")
step1 = sum(models[k]["size_gb"] for k in ("gemma", "medgemma"))
everything = sum(m["size_gb"] for m in models.values())
print(f"Free on that drive: {free:.0f} GB. Step 1 needs about {step1} GB, all five models about {everything} GB.")
if free < step1 + 10:
    raise SystemExit("Not enough space for step 1.")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see a GPU. Rerun setup.ps1.")
for i in range(torch.cuda.device_count()):
    avail, total = (x / 2**30 for x in torch.cuda.mem_get_info(i))
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}, {avail:.1f} of {total:.1f} GB free")
    if avail < 12:
        print("  Under 12 GB free. Close Strata, LM Studio and games before running.")
print("OK")
