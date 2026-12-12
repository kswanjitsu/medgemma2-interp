import sys
from pathlib import Path

import mgi.paths

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


def test_first_yes_no(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import noharm
    f = noharm.first_yes_no
    assert f("Yes.") is True and f("**No**, because") is False and f("The answer: yes") is True
    assert f("Nothing here. Not now, nobody knows") is None
    assert f("This is not appropriate. No.") is False


def test_free_path(monkeypatch):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import noharm
    assert noharm.free_path("gemma", 256).name == "free_gemma.jsonl"
    assert noharm.free_path("medgemma", 2048).name == "free2048_medgemma.jsonl"
