import sys
from pathlib import Path

import torch

import mgi.paths

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def test_out_of_memory_splits_batch_and_keeps_order(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)  # no model drive needed for this test
    import run_eval

    def fake(model, tok, prompts, *_):
        if len(prompts) > 3:
            raise torch.cuda.OutOfMemoryError()
        return [(p, True) for p in prompts]

    monkeypatch.setattr(run_eval, "generate", fake)
    want = list("abcdefghijkl")
    assert [x for x, _ in run_eval.generate_safe(None, None, want, 1, False)] == want
