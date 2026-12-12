"""Download models to D. Usage: python scripts/download.py gemma medgemma"""
import sys

from mgi.paths import load_yaml, setup

setup()
from huggingface_hub import snapshot_download

models = load_yaml("models.yaml")
for key in sys.argv[1:] or ["gemma", "medgemma"]:
    print(key, "->", snapshot_download(models[key]["repo"], allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"]))
