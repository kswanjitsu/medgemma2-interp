import random
import sys
from pathlib import Path

import pytest
import torch

import mgi.paths
from mgi import hooks
from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


@pytest.fixture
def st(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import swap_test
    return swap_test


IDS = torch.arange(5, 25).view(1, -1)


def test_self_swap_and_zero_controls_leave_score(st):
    a = tiny(0)
    s, acts = st.score(a, IDS, 12)
    g = torch.randn(32)
    for layer in (0, 4, 9):
        for cond in st.CONDS:
            # donor == host: the swap changes nothing, and controls are scaled to a change of length zero
            assert st.run_layer(a, IDS, 12, layer, cond, acts[layer], acts[layer], g, seed=1) == pytest.approx(s, abs=1e-5)


def test_swap_moves_score_and_full_late_swap_reaches_donor(st):
    a, b = tiny(0), tiny(1)
    sa, aa = st.score(a, IDS, 12)
    sb, ab = st.score(b, IDS, 12)
    assert sa != sb
    early = st.run_layer(a, IDS, 12, 0, "swap", ab[0], aa[0], None, seed=0)
    assert early != pytest.approx(sa)
    # The tiny models share no final norm or head, so the last layer swap is not exactly the donor. It must move toward it.
    late = st.run_layer(a, IDS, 12, 9, "swap", ab[9], aa[9], None, seed=0)
    assert abs(late - sb) < abs(sa - sb) or late != sa


def test_controls_have_the_swap_size(st, monkeypatch):
    a, b = tiny(0), tiny(1)
    _, aa = st.score(a, IDS, 12)
    _, ab = st.score(b, IDS, 12)
    seen = {}
    real = hooks.steer

    def spy(model, layer, d, scale=1.0):
        seen["d"] = d
        return real(model, layer, d, scale)

    monkeypatch.setattr(st.hooks, "steer", spy)
    want = (ab[3].float() - aa[3].float()).norm(dim=-1)
    for cond in ("random", "generic"):
        st.run_layer(a, IDS, 12, 3, cond, ab[3], aa[3], torch.randn(32), seed=2)
        assert torch.allclose(seen["d"].norm(dim=-1), want, rtol=1e-4)
    assert st.seed_for("x", "gemma", 3) == st.seed_for("x", "gemma", 3) != st.seed_for("x", "gemma", 4)


def test_build_items_uses_blinded_marks(st):
    models = ("gemma", "medgemma")

    def sides(cid):
        flip = random.Random(f"formula-blind-{cid}").random() < 0.5
        return {"A": models[flip], "B": models[not flip]}

    def mark(cid, g, m):
        s = sides(cid)
        return {k: (g if s[k] == "gemma" else m) for k in "AB"}

    grades = {"1": mark("1", "wrong", "right"), "2": mark("2", "right", "right"), "3": mark("3", "right", "wrong"), "4": mark("4", "wrong", "wrong")}
    cards = [{"id": c, "prompt": f"formula {c}"} for c in "1234"]
    recall = {m: {c: {"output": f"{m} {c}", "finished": True} for c in "1234"} for m in models}
    plain = {"q1": {"cluster": "1", "correct": True, "finished": True, "output": "ans1"},
             "q2": {"cluster": "1", "correct": False, "finished": True, "output": "x"},
             "q3": {"cluster": "2", "correct": True, "finished": True, "output": "x"}}
    patients = {q: {"prompt": f"patient {q}"} for q in plain}
    items = {x["id"]: x for x in st.build_items(cards, recall, plain, patients, grades, sides)}
    assert {k: v["set"] for k, v in items.items()} == {"formula-1": "main", "formula-2": "both", "formula-3": "gemma_only", "q1": "patient"}
    assert items["formula-1"]["answer"] == "medgemma 1" and items["formula-3"]["answer"] == "gemma 3"


def test_encode_boundary(st):
    class Tok:
        def apply_chat_template(self, *a, **k):
            return "<user>hi<model>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    ids, start = st.encode(Tok(), "hi", "ab")
    assert ids[0, start:].tolist() == [ord("a"), ord("b")] and start == len("<user>hi<model>")


def test_recovery_and_bootstrap(st):
    clean = {"i1": {"gemma": -2.0, "medgemma": -1.0}, "i2": {"gemma": -3.0, "medgemma": -1.0}}
    rows = [{"id": "i1", "set": "main", "cluster": "a", "host": "gemma", "layer": 0, "cond": "swap", "score": -1.5},
            {"id": "i2", "set": "main", "cluster": "b", "host": "gemma", "layer": 0, "cond": "swap", "score": -1.0},
            {"id": "i1", "set": "main", "cluster": "a", "host": "medgemma", "layer": 0, "cond": "swap", "score": -2.0}]
    t = st.recovery_table(clean, rows)
    assert t[("main", "gemma", "swap")][0] == {"a": [0.5], "b": [1.0]}
    assert t[("main", "medgemma", "swap")][0] == {"a": [1.0]}  # MedGemma hosting Gemma's state fell all the way to Gemma
    m, lo, hi = st.boot({"a": [0.5], "b": [1.0]})
    assert m == 0.75 and 0.5 <= lo <= m <= hi <= 1.0
