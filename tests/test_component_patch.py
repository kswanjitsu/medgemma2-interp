"""Update 8 component patching on tiny models and made up scores. No GPU, no downloads."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mgi.paths
from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
IDS = torch.arange(5, 25).view(1, -1)


@pytest.fixture
def cp(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import component_patch
    return component_patch


def test_own_outputs_and_zero_control_change_nothing(cp):
    a = tiny(0)
    acts, s = cp.capture_parts(a, IDS, 12)
    assert len(acts) == 20 and acts[(3, "mlp")].shape == (1, 20, 32)
    for c in [(0, "mlp"), (4, "self_attn"), (9, "mlp")]:
        with cp.patched(a, {c: acts[c]}):
            assert cp.kl.logprob(a, IDS, 12) == pytest.approx(s, abs=1e-5)
        with cp.patched(a, {c: cp.random_change(acts[c], acts[c], 1)}):  # donor == host: a change of length zero
            assert cp.kl.logprob(a, IDS, 12) == pytest.approx(s, abs=1e-5)


def test_patch_moves_the_score_and_is_removed_after(cp):
    a, b = tiny(0), tiny(1)
    host, sa = cp.capture_parts(a, IDS, 12)
    donor, _ = cp.capture_parts(b, IDS, 12)
    for c in [(2, "mlp"), (2, "self_attn")]:
        with cp.patched(a, {c: donor[c]}):
            one = cp.kl.logprob(a, IDS, 12)
        assert one != pytest.approx(sa, abs=1e-6)
    with cp.patched(a, {c: donor[c] for c in [(2, "mlp"), (5, "self_attn"), (7, "mlp")]}):
        assert cp.kl.logprob(a, IDS, 12) != pytest.approx(one, abs=1e-6)
    assert cp.kl.logprob(a, IDS, 12) == pytest.approx(sa, abs=1e-6)  # hooks are gone
    again, _ = cp.capture_parts(a, IDS, 12)
    assert all(torch.equal(again[c], host[c]) for c in host)


def test_random_change_has_the_size_of_the_real_one(cp):
    donor, host = torch.randn(1, 6, 32), torch.randn(1, 6, 32)
    r = cp.random_change(donor, host, 3)
    assert torch.allclose((r - host).norm(dim=-1), (donor - host).norm(dim=-1), rtol=1e-4)
    assert torch.equal(r, cp.random_change(donor, host, 3)) and not torch.equal(r, cp.random_change(donor, host, 4))


def record(cid, scores, s="main"):
    """Gemma scores -2, MedGemma -1, so a patched score of -2 + r is a recovery of r."""
    return {"id": f"formula-{cid}", "set": s, "cluster": cid, "clean": {"gemma": -2.0, "medgemma": -1.0},
            "rows": [{"layer": l, "part": p, "cond": "swap", "score": -2 + r} for (l, p), r in scores.items()]}


def test_ranking_leaves_the_calculator_out(cp):
    a, b, c = (0, "mlp"), (1, "mlp"), (1, "self_attn")
    singles = [record("1", {a: 0.9, b: 0.1, c: 0.0}), record("2", {a: 0.0, b: 0.5, c: 0.1}), record("3", {a: 0.0, b: 0.4, c: 0.6})]
    assert cp.ranking(singles, "1") == [b, c, a]  # calculator 1's own large value for a is not used
    assert cp.ranking(singles, "3") == [a, b, c]
    same = {"id": "x", "set": "main", "cluster": "9", "clean": {"gemma": -1.0, "medgemma": -1.0}, "rows": [{"layer": 0, "part": "mlp", "cond": "swap", "score": 5.0}]}
    assert cp.ranking(singles + [same], "1") == [b, c, a]  # no advantage to recover: left out of the mean


def test_random_sets_are_fixed(cp):
    parts = [(l, p) for l in range(42) for p in cp.PARTS]
    sets = cp.random_sets(parts, 5)
    assert len(sets) == 20 and all(len(set(s)) == 5 for s in sets) and sets == cp.random_sets(parts, 5)
    assert len({tuple(s) for s in sets}) > 15


def test_h7(cp):
    assert cp.h7(0.6, [0.1] * 20)
    assert not cp.h7(0.49, [0.1] * 20)  # under half
    assert not cp.h7(0.6, [0.1] * 19 + [0.7])  # one random set does better


def test_run_and_report(cp, monkeypatch, tmp_path, capsys):
    g, m = tiny(0), tiny(1)
    items = [{"id": f"formula-{i}", "set": "main" if i < 3 else "both", "cluster": str(i), "prompt": "p", "answer": "a"} for i in range(5)]
    items.append({"id": "medcalc-1", "set": "patient", "cluster": "0", "prompt": "p", "answer": "a"})
    monkeypatch.setattr(cp.kl, "items_and_models", lambda a: (items, {"gemma": g, "medgemma": m}, None))
    monkeypatch.setattr(cp.st, "encode", lambda tok, prompt, answer: (IDS, 12))
    monkeypatch.setattr(cp, "KS", (1, 3))
    monkeypatch.setattr(cp, "H7_K", 3)
    a = SimpleNamespace(out=str(tmp_path / "components"), limit=None)
    cp.run(a)
    singles, tops = cp.read(tmp_path / "components" / "single.jsonl"), cp.read(tmp_path / "components" / "topk.jsonl")
    assert len(singles) == len(tops) == 5 and all(len(x["rows"]) == 40 for x in singles)  # patient items are not used
    assert all(len(x["rows"]) == 2 * 21 for x in tops)
    top3 = next(r for r in tops[0]["rows"] if r["k"] == 3 and r["kind"] == "top")
    assert [tuple(c) for c in top3["components"]] == cp.ranking([s for s in singles if s["set"] == "main"], "0")[:3]
    sets = {x["id"]: [r["components"] for r in x["rows"] if r["kind"] == "random"] for x in tops}
    assert sets["formula-0"] == sets["formula-4"]  # the same random sets for every calculator
    before = (tmp_path / "components" / "topk.jsonl").read_text()
    cp.run(a)
    assert (tmp_path / "components" / "topk.jsonl").read_text() == before  # nothing is redone
    cp.report(a)
    out = capsys.readouterr().out
    assert "H7 (registered): top 3 recover" in out and out.rstrip().endswith("SUPPORTED.")
    assert "main, mlp output patched alone: 3 calculators" in out and "both, top components patched together" in out
    with pytest.raises(SystemExit):
        cp.report(SimpleNamespace(out=str(tmp_path / "dry_run" / "x")))
