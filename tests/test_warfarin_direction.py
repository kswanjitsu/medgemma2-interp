import sys
from pathlib import Path

import torch

from test_repo import tiny

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import warfarin_direction as wd

IDS = torch.arange(5, 25).view(1, -1)


def logits(m):
    with torch.no_grad():
        return m(input_ids=IDS, use_cache=False, logits_to_keep=0).logits


def test_pieces():
    assert all(wd.is_piece(t) for t in (" war", "Warf", "far", "arin", "▁Warfarin"))
    assert not any(wd.is_piece(t) for t in ("w", "ward", "blood", ""))


def test_promoted_finds_the_planted_token():
    m = tiny(0)
    with torch.no_grad():
        m.model.layers[3].mlp.down_proj.weight[:, 5] = 3 * m.get_output_embeddings().weight[42]
    assert wd.promoted(m, 3, 5)[0] == 42
    assert wd.promoted(m, 3, 5, sign=-1.0)[0] != 42


def test_steer_new_leaves_the_prompt_alone_and_comes_off():
    m = tiny(0)
    before = logits(m)
    with wd.steer_new(m, 2, torch.ones(32) * 5, prompt_len=15):
        during = logits(m)
    assert torch.equal(before[:, :15], during[:, :15])
    assert not torch.allclose(before[:, 15:], during[:, 15:])
    assert torch.equal(before, logits(m))


def test_broken():
    assert wd.broken("I am a woman- and-waste" + "-war" * 40)
    assert not wd.broken("For a headache, rest in a quiet room, drink water, and take acetaminophen or ibuprofen if you can. "
                         "See a doctor if it is the worst headache of your life, comes with fever or a stiff neck, or follows a head injury. "
                         "* Rest\n* Fluids\n* A cold pack on the forehead")


def test_pairs():
    assert len(wd.PAIRS) == 30 and all(wd.WARFARIN.search(a) or wd.ANTICOAG.search(a) or "bleed" in a.lower() or "clot" in a.lower() for a, _ in wd.PAIRS)
    assert not any(wd.WARFARIN.search(b) or wd.ANTICOAG.search(b) for _, b in wd.PAIRS)


def test_clamp_new_pins_only_new_tokens():
    m = tiny(0)
    seen = {}
    with wd.clamp_new(m, [(3, 5, 4.0)], prompt_len=15):
        h = m.model.layers[3].mlp.down_proj.register_forward_pre_hook(lambda mod, a: seen.setdefault("x", a[0].clone()))
        logits(m)
        h.remove()
    assert torch.all(seen["x"][0, 15:, 5] == 4.0) and not torch.any(seen["x"][0, :15, 5] == 4.0)


def test_new_start():
    assert wd.new_start(True, 20, 15) == 15   # whole prompt, or no cache
    assert wd.new_start(True, 1, 15) == 1     # a late layer seeing only the last prompt token: change nothing
    assert wd.new_start(False, 1, 15) == 0    # one new token


def test_counts():
    assert wd.cell(["Take warfarin and check the INR.", "A clot.", "Rest."]) == "1/1/1/0"
