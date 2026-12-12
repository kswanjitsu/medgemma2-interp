import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import visit_notes as vn  # noqa: E402


def test_sentences():
    note = "**Subjective:**\n- Left knee pain for 3 days. Worse on stairs.\n\n1. Takes ibuprofen (OTC).\n---\n"
    assert vn.sentences(note) == ["Subjective:", "Left knee pain for 3 days.", "Worse on stairs.", "Takes ibuprofen (OTC)."]


def test_kappa():
    assert vn.kappa([1, 2, 3], [1, 2, 3], cats=[1, 2, 3]) == pytest.approx(1)
    assert vn.kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"], cats=["a", "b"]) == pytest.approx(-1)


def fake_grades(data, flip=False):
    out = {}
    for d in data:
        facts = d["facts"] or [{"text": "written fact", "importance": "critical"}]
        out[d["id"]] = {"done": True, "shown": True,
                        "facts": [{**f, "A": "present", "B": "inappropriately missing" if not flip else "present"} for f in facts],
                        "case": {"A": "right", "B": "wrong" if not flip else "unsure"}, "why": {},
                        "sentences": {s: [{"confabulation": s == "B", "effect": "harmful" if s == "B" else ""} for _ in d["sentences"][s]] for s in "AB"}}
    return out


def test_page_packet_report(monkeypatch, tmp_path):
    monkeypatch.setattr(vn, "OUT", tmp_path)
    visits = [v for v in vn.clinical.rows("visits.jsonl") if v["source"] == "PriMock57"][:4]
    for m in ("gemma", "medgemma"):
        (tmp_path / f"{m}.jsonl").write_text("".join(json.dumps({"id": v["id"], "note": f"S: {m} note. It hurts.", "finished": True}) + "\n" for v in visits))
    vn.page()
    html = (tmp_path / "grade.html").read_text()
    assert "SCALES" not in html and "const C={" in html and "D=[" in html
    data, key = vn.visits_with_notes()
    assert len(data) == 4 and all({k["A"], k["B"]} == {"gemma", "medgemma"} for k in key.values())
    assert sum(k["A"] == "gemma" for k in key.values()) == 2  # balanced within pairs
    karl = fake_grades(data)
    (tmp_path / "karl.json").write_text(json.dumps(karl))
    vn.packet(tmp_path / "karl.json")
    packed = json.loads((tmp_path / "notes_to_grade.json").read_text())
    assert all(set(f) == {"text", "importance"} for d in packed for f in d["facts"])  # none of Karl's marks
    assert "\"A\": \"present\"" not in (tmp_path / "notes_to_grade.json").read_text()
    (tmp_path / "claude.json").write_text(json.dumps(fake_grades(packed, flip=True)))
    vn.report(tmp_path / "karl.json", tmp_path / "claude.json")
    text = (tmp_path / "report.txt").read_text()
    assert "case_right" in text and "Case level (right, wrong, unsure)" in text and "Fact labels, Cohen's kappa" in text and "Sentence mark confabulation" in text
