import sys
from pathlib import Path

import numpy as np
import torch

from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import warfarin_neurons as wn

IDS = torch.arange(5, 25).view(1, -1)


def logits(m):
    with torch.no_grad():
        return m(input_ids=IDS).logits


def test_rank_finds_the_planted_neuron():
    rng = np.random.default_rng(0)
    pos = [[rng.normal(size=16) for _ in range(3)] for _ in range(16)]
    neg = [[rng.normal(size=16) for _ in range(3)] for _ in range(48)]
    for p in pos:
        p[2][7] += 6
    top = wn.rank_neurons(pos, neg, top=5)[0]
    assert (top["layer"], top["neuron"], top["clean"]) == (2, 7, True)


def test_clamp_changes_output_and_comes_off():
    m = tiny(0)
    before = logits(m)
    with wn.clamp(m, [(3, 5, 4.0), (3, 9, -2.0), (6, 1, 3.0)]):
        during = logits(m)
    assert not torch.allclose(before, during)
    assert torch.equal(before, logits(m))


def test_clamp_sets_the_value_seen_by_down_proj():
    m = tiny(0)
    seen = {}
    with wn.clamp(m, [(3, 5, 4.0)]):  # hooks run in the order they were added, so the observer goes second
        h = m.model.layers[3].mlp.down_proj.register_forward_pre_hook(lambda mod, a: seen.setdefault("x", a[0].clone()))
        logits(m)
        h.remove()
    assert torch.all(seen["x"][..., 5] == 4.0)


def test_random_match_keeps_layers_and_values():
    chosen = [(3, 5, 4.0), (3, 9, 2.0), (6, 1, 3.0)]
    r = wn.random_match(chosen, [64] * 10, seed=1)
    assert [(l, v) for l, _, v in r] == [(l, v) for l, _, v in chosen]
    assert not {(l, j) for l, j, _ in r} & {(l, j) for l, j, _ in chosen}
