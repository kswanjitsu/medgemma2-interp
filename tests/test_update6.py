"""Update 6 scripts on tiny models and synthetic data. No GPU, no downloads."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mgi.paths
from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
IDS = torch.arange(5, 25).view(1, -1)


@pytest.fixture
def kl(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import knowledge_loc
    return knowledge_loc


def test_weight_swap_with_own_weights_changes_nothing(kl):
    a, b = tiny(0), tiny(0)
    s = kl.logprob(a, IDS, 12)
    for part in kl.PARTS:
        for cond in ("swap", "random"):  # identical weights: swap is a no op and the noise has length zero
            with kl.WeightSwap(a, b, [3], part, cond, seed=1):
                assert kl.logprob(a, IDS, 12) == pytest.approx(s, abs=1e-6)


def test_weight_swap_moves_score_and_restores_exactly(kl):
    a, b = tiny(0), tiny(1)
    before = {k: v.clone() for k, v in a.state_dict().items()}
    s = kl.logprob(a, IDS, 12)
    for cond in ("swap", "random"):
        with kl.WeightSwap(a, b, [2], "mlp", cond, seed=3):
            assert kl.logprob(a, IDS, 12) != pytest.approx(s, abs=1e-6)
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in before.items())
    with kl.WeightSwap(a, b, range(10), "mlp", "swap"):
        assert torch.equal(a.model.layers[7].mlp.down_proj.weight, b.model.layers[7].mlp.down_proj.weight)


def test_random_weight_change_has_the_swap_size(kl):
    a, b = tiny(0), tiny(1)
    w0 = a.model.layers[4].self_attn.q_proj.weight.clone()
    want = (b.model.layers[4].self_attn.q_proj.weight - w0).norm()
    with kl.WeightSwap(a, b, [4], "self_attn", "random", seed=5):
        got = (a.model.layers[4].self_attn.q_proj.weight - w0).norm()
    assert got.item() == pytest.approx(want.item(), rel=1e-4)


def test_question_patch_only_touches_its_positions(kl):
    import swap_test as st
    a, b = tiny(0), tiny(1)
    s, aa = st.score(a, IDS, 12)
    _, ab = st.score(b, IDS, 12)
    pos = torch.tensor([3, 4, 5])
    assert kl.patch_positions(a, IDS, 12, 2, "swap", aa[2], aa[2], pos, 0) == pytest.approx(s, abs=1e-5)
    assert kl.patch_positions(a, IDS, 12, 2, "random", aa[2], aa[2], pos, 0) == pytest.approx(s, abs=1e-5)
    assert kl.patch_positions(a, IDS, 12, 2, "swap", ab[2], aa[2], pos, 0) != pytest.approx(s, abs=1e-5)


class FakeTok:
    """Splits on spaces, with character offsets, enough for span()."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        offs, i = [], 0
        for w in text.split(" "):
            offs.append((i, i + len(w)))
            i += len(w) + 1
        return {"input_ids": list(range(len(offs))), "offset_mapping": offs}


def test_span_finds_question_tokens(kl):
    head = "<start> A clinician asks: What is the CrCl? Write it."
    assert kl.span(FakeTok(), head, "What is the CrCl?").tolist() == [4, 5, 6, 7]


def test_probe_finds_signal_and_not_noise():
    import noharm_probe as npb
    rng = np.random.default_rng(0)
    clusters = [f"c{i // 24}" for i in range(720)]
    y = rng.random(720) < 0.3
    x = rng.normal(size=(720, 64)).astype(np.float32)
    x[:, 0] += 2.0 * y
    fold = npb.folds(clusters)
    assert all(len({fold[i] for i in range(720) if clusters[i] == c}) == 1 for c in set(clusters))
    assert npb.auroc(npb.out_of_fold(x, y.astype(float), fold), y) > 0.85
    shuffled = rng.permutation(y)
    assert 0.35 < npb.auroc(npb.out_of_fold(x, shuffled.astype(float), fold), shuffled) < 0.65
    m, lo, hi = npb.boot_auc(x[:, 0], y, clusters, n=200)
    assert lo <= m <= hi


def test_sentence_spans_survive_markup():
    import note_grounding as ng
    note = "**Subjective:**\n- Cough for 3 days. No fever.\n**Plan:** rest."
    sents = ["Subjective:", "Cough for 3 days.", "No fever.", "Plan: rest.", "Missing sentence."]
    spans = ng.sentence_spans(note, sents)
    assert note[slice(*spans[1])] == "Cough for 3 days."
    assert note[slice(*spans[2])] == "No fever."
    assert note[slice(*spans[3])] == "Plan:** rest."
    assert spans[4] is None


def test_read_note_on_tiny_model():
    import note_grounding as ng
    m = tiny(0)
    m.set_attn_implementation("eager")
    toks = [[13, 14, 15], [16, 17, 18, 19], []]
    out = ng.read_note(m, None, IDS, 12, list(range(2, 10)), toks)
    assert out[2]["logprob"] is None
    for r in out[:2]:
        assert r["logprob"] < 0
        assert all(0 <= x <= 1 + 1e-5 for x in r["attention"])
