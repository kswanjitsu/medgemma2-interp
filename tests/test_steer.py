import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mgi.paths
from test_knob import Tok
from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


@pytest.fixture
def st(monkeypatch, tmp_path):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import run_eval
    import steer_test as s
    from mgi import models

    monkeypatch.setattr(s, "RESULTS", tmp_path)
    monkeypatch.setattr(s, "OUT", tmp_path / "steer")
    monkeypatch.setattr(s, "LAYERS", (2, 4, 6))
    cids = sorted(s.SEARCH | s.TEST, key=int)
    rows = [{"Row Number": i, "Calculator ID": cids[i % 52], "Question": "q", "Patient Note": f"note {i}", "Output Type": "decimal",
             "Lower Limit": "1", "Upper Limit": "1"} for i in range(52 * 8)]
    shots = [{"Calculator ID": c, "Patient Note": "other", "Question": "q", "Ground Truth Explanation": "because", "Ground Truth Answer": "1"} for c in cids]
    gsm = [{"question": f"g{i}", "answer": "#### 1"} for i in range(700)]
    monkeypatch.setattr(s, "data", lambda: (rows, shots, gsm))
    from mgi.tasks import medcalc_items
    for m in ("gemma", "medgemma"):
        for t in ("medcalc_direct", "medcalc_worked_example"):
            p = tmp_path / "step1_regraded" / m / f"{t}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"id": x["id"], "cluster": x["cluster"], "correct": False, "status": "ok", "finished": True, "output": f"answer {m}"}) + "\n"
                                 for x in medcalc_items(rows, shots, 300, "direct")))
    nets = {"gemma": tiny(0), "medgemma": tiny(1)}
    state = {"rule": None}
    monkeypatch.setattr(models, "load", lambda m, gpu=None: (state.update(m=m), (nets[m], Tok()))[1])
    push = s.pushed
    monkeypatch.setattr(s, "pushed", lambda model, p: (state.update(push=p), push(model, p))[1])
    monkeypatch.setattr(run_eval, "generate", lambda model, tok, prompts, *_: [("Final answer: " + ("1" if state["rule"](state, p) else "2"), True) for p in prompts])
    return s, state


def go(s, stage, **kw):
    for shard in (0, 1):
        s.run(SimpleNamespace(stage=stage, gpu=None, shard=shard, shards=2, batch=50, max_new_tokens=9, thinking=False, **kw))


def test_question_sets_do_not_overlap(st):
    s, _ = st
    q = s.question_sets(*s.data())
    seen = set(s.step1("gemma"))
    assert {x["cluster"] for x in q["test"]} == s.TEST and not seen & {x["id"] for x in q["test"]}
    assert len(q["search"]) == 78 and {x["id"] for x in q["search"] + q["refine"]} <= seen
    assert not s.SEARCH & s.TEST and len(s.SEARCH) == len(s.TEST) == 26
    assert {x["cluster"] for x in q["search"] + q["refine"]} == s.SEARCH
    assert len(q["gsm_test"]) == 300 and q["gsm_test"][0]["id"] == "gsm8k-300"


def test_whole_run(st):
    s, state = st
    for m in ("gemma", "medgemma"):
        s.run(SimpleNamespace(stage="find", model=m, gpu=None))
    for k in s.KINDS:
        v, size = s.direction(k, 4)
        assert abs(v.norm().item() - 1) < 1e-4 and size > 0

    def rule(x, prompt):
        if "note" not in prompt:  # GSM8K: only the strongest push hurts
            return not (x["push"] and x["push"][0] in s.KINDS and x["push"][2] == 0.2)
        if x["m"] == "medgemma":
            return True
        return bool(x["push"]) and x["push"][0] == "tuned" and x["push"][1] == 4 and x["push"][2] >= 0.1

    state["rule"] = rule
    go(s, "search")
    assert s.ranked()[0] == ("tuned", 4, 0.1)
    go(s, "refine")
    s.choose()
    go(s, "test")
    lines, more, final = s.verdict()
    assert more and final is None
    go(s, "random")
    assert s.verdict()[2] == "H2 SUPPORTED."
    path = s.OUT / "test_random_07.jsonl"
    path.write_text(path.read_text().replace('"correct": false', '"correct": true'))
    assert "random push did as well" in s.verdict()[2]
    path = s.OUT / "test_steered.jsonl"
    path.write_text(path.read_text().replace('"correct": true', '"correct": false'))
    lines, more, final = s.verdict()
    assert not more and "less than half" in final


def test_capture_only_matches_capture():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    from mgi import hooks
    from mgi.models import place_single

    one = tiny(3)
    both = place_single(Gemma4ForConditionalGeneration(Gemma4Config(text_config=one.config, vision_config=None, audio_config=None)), "cpu")
    x = {"input_ids": torch.arange(5, 45).view(1, -1), "attention_mask": torch.ones(1, 40, dtype=torch.long)}
    for m in (one, both):
        full, _ = hooks.capture(m, x, range(10))
        fast = hooks.capture_only(m, x, range(10))
        assert all(full[i].shape == fast[i].shape and torch.allclose(full[i], fast[i], atol=1e-5) for i in range(10))
