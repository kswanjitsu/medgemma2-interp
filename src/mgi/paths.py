"""Point Hugging Face at D. Call setup() before importing transformers or datasets."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def load_yaml(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def setup():
    cfg = load_yaml("paths.yaml")
    hf = Path(cfg["hf_home"])
    if os.name != "nt" or not Path(hf.anchor).exists():
        raise SystemExit(f"Drive for {hf} not found. Edit configs/paths.yaml. Refusing to download elsewhere.")
    hf.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf)
    # These override HF_HOME if set globally, so pin them too.
    os.environ["HF_HUB_CACHE"] = str(hf / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf / "datasets")
    # Keep the login token where `hf auth login` puts it by default.
    os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
    return hf
