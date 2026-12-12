"""Runs without a GPU or any download, on tiny random Gemma 4 models."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from mgi import calc, hooks, tasks
from mgi.models import place_single
from mgi.stats import paired_gap

ROOT = Path(__file__).resolve().parents[1]


def tiny(seed, moe=False):
    torch.manual_seed(seed)
    extra = dict(enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=16, hidden_size_per_layer_input=0) if moe \
        else dict(hidden_size_per_layer_input=8, num_kv_shared_layers=4)
    cfg = Gemma4TextConfig(
        vocab_size=100, vocab_size_per_layer_input=100, hidden_size=32, intermediate_size=64, num_hidden_layers=10,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16, sliding_window=8,
        layer_types=(["sliding_attention", "full_attention"] * 5), **extra)
    m = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim > 1:
                p.normal_(0, 0.2)
    return m


X = {"input_ids": torch.arange(5, 17).view(1, -1)}


def test_place_single_keeps_output():
    m = tiny(0)
    before = m(**X).logits.detach()
    assert torch.equal(before, place_single(m, "cpu")(**X).logits)


def test_ple_hooks_move_devices():
    # "meta" stands in for a GPU: everything but the table moves, and the table's output follows.
    m = place_single(tiny(0), "meta")
    assert m.model.embed_tokens_per_layer.weight.device.type == "cpu"
    assert m.model.layers[0].mlp.down_proj.weight.device.type == "meta"
    assert m.model.embed_tokens_per_layer(X["input_ids"]).device.type == "meta"


def test_patch_and_kv_sharing_limit():
    a, b = tiny(0), tiny(1)
    last = hooks.last_mixing_layer(a)
    acts, _ = hooks.capture(b, X, range(10))
    _, clean = hooks.capture(a, X, [])
    effect = {}
    for layer in range(10):
        with hooks.patch(a, layer, acts[layer], slice(0, -1)):
            effect[layer] = (hooks.capture(a, X, [])[1][0, -1] - clean[0, -1]).abs().max().item()
    assert all(effect[i] > 0 for i in range(last + 1)), effect
    assert all(effect[i] == 0 for i in range(last + 1, 10)), effect
    assert torch.equal(hooks.capture(a, X, [])[1], clean)  # hooks are gone


def test_self_patch_is_a_no_op():
    a = tiny(0)
    acts, clean = hooks.capture(a, X, [3])
    with hooks.patch(a, 3, acts[3]):
        assert torch.equal(hooks.capture(a, X, [])[1], clean)


def test_steer_works_in_generate():
    a = tiny(0)
    v = torch.randn(32)
    base = a(**X).logits
    with hooks.steer(a, 3, v, 5.0):
        assert not torch.equal(a(**X).logits, base)
        assert a.generate(**X, max_new_tokens=3, do_sample=False).shape[1] <= 15
    assert torch.isclose(hooks.random_like(v, 0).norm(), v.norm())


def test_experts():
    out = hooks.capture_experts(tiny(0, moe=True), X)
    assert len(out) == 10 and out[0].shape == (12, 2)
    with pytest.raises(ValueError):
        hooks.capture_experts(tiny(0), X)


def test_calculator():
    assert calc.run("import math\nage = 70\nif age >= 65 and 1 < 2:\n    s = 1\nelse:\n    s = 0\ns += 2\nanswer = s * math.sqrt(4) ** 2\nprint(answer)") == 12
    for bad in ["import os\nanswer=1", "answer = open('x')", "answer = ().__class__", "answer = 9**9**9**9", "answer = 1/0",
                "while True: pass", "x = 1", "answer = 'a' * 9999999999", "answer = __import__('os')", "answer = True.real"]:
        with pytest.raises(calc.CalcError):
            calc.run(bad)


def test_grading():
    n = {"grader": "number", "low": -5.0, "high": -5.5}
    assert tasks.grade(n, "Final answer: 3\n**Final answer:** -5.2 mEq/L") == (True, "ok")
    assert tasks.parse_number("Final answer: 1,234.5 mL") == 1234.5
    assert tasks.parse_number("Final Answer: BMI = 24.1") == 24.1
    assert tasks.grade(n, "It is 5") == (False, "no_answer")
    assert tasks.grade({"grader": "letter", "gold": "B"}, "Final answer: (B) Aspirin") == (True, "ok")
    assert tasks.grade({"grader": "code", "low": 2, "high": 2}, "```python\nanswer = 1 + 1\n```") == (True, "ok")


def row(i, cid, note="n", typ="decimal"):
    return {"Row Number": i, "Calculator ID": cid, "Patient Note": f"{note}{i}", "Question": "q", "Output Type": typ,
            "Ground Truth Answer": "1", "Ground Truth Explanation": "SECRET", "Lower Limit": "0.95", "Upper Limit": "1.05"}


def test_medcalc_items_balance_and_no_leak():
    test = [row(i, 1) for i in range(20)] + [row(100 + i, 2) for i in range(3)] + [row(200, 3, typ="date")]
    shots = [row(900, 1), row(901, 2)]
    items = tasks.medcalc_items(test, shots, 6, "direct")
    assert sorted(x["cluster"] for x in items) == ["1"] * 3 + ["2"] * 3
    assert not any("SECRET" in x["prompt"] for x in items)
    assert all("n900" in x["prompt"] or "n901" in x["prompt"] for x in tasks.medcalc_items(test, shots, 6, "worked_example"))
    assert [x["id"] for x in items] == [x["id"] for x in tasks.medcalc_items(test, shots, 6, "calculator")]


def test_stats():
    g, lo, hi = paired_gap([0] * 100, [1] * 50 + [0] * 50, np.arange(100))
    assert g == 50 and lo < 50 < hi


def test_weight_diff(tmp_path):
    from safetensors.torch import save_file
    spec = importlib.util.spec_from_file_location("wd", ROOT / "scripts" / "weight_diff.py")
    wd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wd)
    for name, scale in (("a", 1.0), ("b", 1.1)):
        (tmp_path / name).mkdir()
        save_file({"same": torch.ones(3), "moved": torch.ones(20000, 2) * scale, "scalar": torch.tensor(1.0)}, tmp_path / name / "model.safetensors")
    rows = {r["tensor"]: r["relative_change"] for r in wd.diff(tmp_path / "a", tmp_path / "b")[0]}
    assert rows["same"] == rows["scalar"] == 0 and abs(rows["moved"] - 0.1) < 1e-5


def test_prompts_file():
    rows = [json.loads(x) for x in (ROOT / "prompts" / "seed_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    pairs = {}
    for r in rows:
        assert r["reviewed"] is False or r["reviewed"] is True
        pairs.setdefault(r["pair"], []).append(r["side"])
    assert all(len(set(s)) == 2 for s in pairs.values())


def test_multimodal_class_places_and_generates():
    """The real checkpoints load into this class, with the vision and audio towers dropped."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    m = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tiny(0).config, vision_config=None, audio_config=None,
                                                  image_token_id=97, video_token_id=98, audio_token_id=99)).eval()
    before = m(**X).logits.detach()
    place_single(m, "cpu")
    assert torch.equal(before, m(**X).logits)
    assert len(hooks.capture(m, X, [0, 9])[0]) == 2
    batch = {"input_ids": torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]]), "attention_mask": torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])}
    assert m.generate(**batch, max_new_tokens=2, do_sample=False).shape[0] == 2


def test_generate_uses_the_gpu_when_vision_parts_exist():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4VisionConfig
    vis = Gemma4VisionConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             head_dim=8, position_embedding_size=16)
    cfg = Gemma4Config(text_config=tiny(0).config, vision_config=vis, audio_config=None, image_token_id=97, video_token_id=98, audio_token_id=99)
    m = Gemma4ForConditionalGeneration(cfg).eval()
    assert m.model.vision_tower is not None
    before = m(**X).logits.detach()
    assert torch.equal(before, place_single(m, "cpu")(**X).logits)
    assert m.generate(**X, max_new_tokens=2, do_sample=False).shape[0] == 1
    assert place_single(Gemma4ForConditionalGeneration(cfg), "meta").device.type == "meta"  # "meta" stands in for the GPU
