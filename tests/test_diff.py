import csv
import sys
from pathlib import Path

import pytest
import torch

import mgi.paths

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


@pytest.fixture
def ad(monkeypatch, tmp_path):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import act_diff
    monkeypatch.setattr(act_diff, "RESULTS", tmp_path)
    monkeypatch.setattr(act_diff, "OUT", tmp_path / "diff")
    return act_diff


def test_where(ad):
    assert ad.where("model.language_model.layers.12.self_attn.q_proj.weight") == (12, "attention")
    assert ad.where("model.language_model.layers.3.mlp.down_proj.weight") == (3, "mlp")
    assert ad.where("model.language_model.layers.3.post_attention_layernorm.weight") == (3, "norm")
    assert ad.where("model.language_model.embed_tokens_per_layer.weight") == (None, "per_layer_input")
    assert ad.where("model.language_model.embed_tokens.weight") == (None, "embedding")


def test_compare(ad):
    a = torch.randn(1, 7, 16)
    assert ad.compare(a, a) == pytest.approx((0.0, 0.0), abs=1e-6)
    c, r = ad.compare(a, -a)
    assert c == pytest.approx(2.0) and r == pytest.approx(2.0)


def test_summary(ad, tmp_path):
    rows = [{"tensor": "model.language_model.layers.0.mlp.up_proj.weight", "relative_change": "0.02", "params": "100"},
            {"tensor": "model.language_model.layers.0.self_attn.q_proj.weight", "relative_change": "0.01", "params": "100"},
            {"tensor": "model.vision_tower.x.weight", "relative_change": "0.9", "params": "100"},
            {"tensor": "model.language_model.embed_tokens.weight", "relative_change": "0.0", "params": "100"}]
    with (tmp_path / "weight_diff_gemma_vs_medgemma.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    ad.summary()
    text = (tmp_path / "diff" / "weights_by_layer.txt").read_text()
    assert "layer  0: all 0.01500" in text and "mean relative change 0.01000" in text and "gemma_base_vs_medgemma.csv not found" in text
