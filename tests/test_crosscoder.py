import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import crosscoder as cx

IDS = torch.arange(5, 25).view(1, -1)


class Tok:
    """Stand in tokenizer: one token per word."""
    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + len(w) for w in text.split()] or [9]}


def test_cut_keeps_the_layer_output():
    m = tiny(0)
    before = cx.layer_out(m, IDS, layer=3)
    cx.cut(m, layer=3)
    assert len(m.model.layers) == 4 and torch.equal(before, cx.layer_out(m, IDS, layer=3))


def test_pair_acts_skips_the_start_token():
    a, b = tiny(0), tiny(1)
    x = cx.pair_acts([a, b], IDS, ThreadPoolExecutor(2), "cpu", layer=3)
    assert x.shape == (1, 19, 2, 32)
    assert torch.equal(x[0, :, 1], cx.layer_out(b, IDS, layer=3)[0, 1:].float())


def test_pack_and_exclusion():
    seqs = list(cx.pack(["a bb ccc " * 10] * 5, Tok(), seq=16))
    assert seqs and all(len(s) == 16 and s[0] == 2 for s in seqs)
    bench = "the patient was given a loading dose of the drug and then observed for six hours in the unit"
    banned = cx.grams(bench)
    assert not banned.isdisjoint(cx.grams("Intro. The patient was given a loading dose of the drug and then observed for six hours. End."))
    assert banned.isdisjoint(cx.grams("The patient was given a different drug and was sent home after a short stay in the unit that day."))


def test_buffer_releases_half_and_keeps_the_rest():
    buf = cx.Buffer(8, 3)
    rest = buf.add(torch.arange(10.0).view(10, 1, 1).expand(10, 2, 3))
    assert len(rest) == 2 and buf.n == 8
    out = buf.release(torch.Generator().manual_seed(0))
    assert sorted(out[:, 0, 0].tolist() + buf.x[:buf.n, 0, 0].tolist()) == list(range(8)) and buf.n == 4


def planted(n_tokens, seed):
    """Each token holds one of 3 directions: one in both models, one only in model 0, one only in model 1."""
    g = torch.Generator().manual_seed(seed)
    dirs = torch.nn.functional.normalize(torch.randn(3, 16, generator=g), dim=1)
    on = torch.nn.functional.one_hot(torch.randint(0, 3, (n_tokens,), generator=g), 3) * (1 + torch.rand(n_tokens, 1, generator=g))
    return torch.stack([on[:, [0, 1]] @ dirs[[0, 1]], on[:, [0, 2]] @ dirs[[0, 2]]], 1) * 4


def test_crosscoder_finds_shared_and_single_model_features():
    torch.manual_seed(0)
    x = planted(2048, 0)
    cc = cx.Crosscoder(16, n=8, k=1, seed=0, dead_tokens=10**9)
    opt = torch.optim.Adam(cc.parameters(), lr=3e-3)
    first = None
    for step in range(600):
        loss, fvu = cc.loss(x[torch.randperm(2048)[:256]])
        first = first or fvu
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert fvu < 0.05 < first
    f = cc.features(x)
    assert 0.9 <= (f > 0).sum(1).float().mean() <= 1.1      # the learned threshold keeps about k per token
    share = sorted(cx.medgemma_share(cc.dec.detach())[(f > 0).float().mean(0) > 0.05].tolist())
    assert len(share) == 3 and share[0] < 0.2 and 0.4 < share[1] < 0.6 and share[2] > 0.8


def test_dead_features_get_a_gradient():
    x = planted(256, 0)
    cc = cx.Crosscoder(16, n=32, k=2, seed=0, dead_tokens=0)
    cc.quiet += 1
    with torch.no_grad():
        cc.b_enc[:8] = -100  # these can never win a place
    cc.loss(x)[0].backward()
    assert cc.enc.grad[:8].abs().sum() > 0


def test_match_share_and_groups():
    dec = torch.zeros(4, 2, 8)
    dec[0, 0, 0] = 1                       # Gemma only
    dec[1, 1, 1] = 1                       # MedGemma only
    dec[2, 0, 2] = dec[2, 1, 2] = 1        # shared
    dec[3, 1, 3] = 1                       # MedGemma only by its decoder
    other = dec[[1, 0, 2]].clone()
    assert torch.allclose(cx.best_match(dec, other), torch.tensor([1.0, 1, 1, 0]))
    share = cx.medgemma_share(dec)
    assert share.tolist() == [0, 1, 0.5, 1]
    # Feature 3: when it fires, Gemma's leftover error holds 0.8 of the same direction. Feature 1: nothing left over.
    sff = torch.ones(4)
    sfr = torch.zeros(2, 4)
    sfr[0, 3] = 0.8
    ratio = cx.refit_ratio(dec, sff, sfr)
    assert torch.allclose(ratio, torch.tensor([0, 0, 1, 0.8]))
    group = cx.classify(share.numpy(), np.array([0.9, 0.9, 0.9, 0.9]), np.array([50, 50, 50, 50]), ratio.numpy())
    assert group.tolist() == ["gemma_only", "medgemma_only", "shared", "dropped_by_refit"]
    assert cx.classify(share.numpy(), np.array([0.5, 0.9, 0.9, 0.9]), np.array([50, 5, 50, 50]), ratio.numpy()).tolist()[:2] == ["no_match_in_other_seed", "rare"]


def test_pubmed_share_gap():
    rng = np.random.default_rng(0)
    pubmed = np.arange(200) % 2 == 1
    shared = rng.uniform(1, 2, 200)
    med = shared * np.where(pubmed, 3, 1)  # three times the mass on PubMed
    a, b, gap, lo, hi = cx.pubmed_share_gap(med, shared, pubmed, n=2000)
    assert abs(a - 0.75) < 0.03 and abs(b - 0.5) < 0.03 and lo > 0 and lo < gap < hi
    _, _, gap, lo, hi = cx.pubmed_share_gap(shared, shared, pubmed, n=2000)
    assert gap == 0 and lo <= 0 <= hi


def test_mean_gap_and_lr():
    gap, lo, hi = cx.mean_gap(np.array([1.0, 1.1, 0.9, 1.0]), np.array([0.0, 0.1, -0.1]), n=2000)
    assert abs(gap - 1) < 1e-9 and lo > 0.8 and hi < 1.2
    assert cx.lr_at(0, 10_000) < cx.lr_at(600, 10_000) == cx.LR and cx.lr_at(9_999, 10_000) < 0.01 * cx.LR
