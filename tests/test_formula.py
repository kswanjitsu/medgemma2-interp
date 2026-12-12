import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import mgi.paths

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


@pytest.fixture
def fc(monkeypatch, tmp_path):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import formula_check
    import run_eval

    test = [{"Row Number": i, "Calculator ID": i % 3, "Calculator Name": f"Calc {i % 3}", "Question": f"What is score {i % 3}?",
             "Patient Note": f"SECRET NOTE {i}", "Output Type": "decimal", "Lower Limit": "1", "Upper Limit": "1"} for i in range(12)]
    shots = [{"Calculator ID": c, "Patient Note": "other", "Question": "q", "Ground Truth Explanation": f"reference {c} </script>",
              "Ground Truth Answer": "1"} for c in range(3)]
    monkeypatch.setattr(formula_check, "RESULTS", tmp_path)
    monkeypatch.setattr(formula_check, "OUT", tmp_path / "formula")
    monkeypatch.setattr(formula_check, "medcalc", lambda: (test, shots))
    for m in formula_check.MODELS:
        for t in ("medcalc_direct", "medcalc_worked_example"):
            p = tmp_path / "step1" / m / f"{t}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"id": f"medcalc-{i}", "cluster": str(i % 3), "correct": m == "medgemma", "status": "ok", "finished": True}) + "\n" for i in range(12)))
    seen = []
    state = {}

    def fake(model, tok, prompts, *_):
        seen.extend((state["m"], p) for p in prompts)
        # Formula text from MedGemma leads to the right answer, whoever uses it.
        return [(f"FORMULA BY {state['m']}" if "no patient yet" in p else "Final answer: " + ("1" if "BY medgemma" in p else "2"), True) for p in prompts]

    from mgi import models

    monkeypatch.setattr(run_eval, "generate", fake)
    monkeypatch.setattr(models, "load", lambda m, gpu=None: (state.update(m=m), (None, None))[1])
    return formula_check, seen, tmp_path


def test_whole_formula_check(fc, capsys):
    f, seen, root = fc
    args = lambda stage, m: SimpleNamespace(stage=stage, model=m, gpu=None, limit=None, batch=5, max_new_tokens=9, thinking=False)
    with pytest.raises(SystemExit):
        f.run(args("apply", "gemma"))  # formulas are not written yet
    for stage in ("recall", "apply"):
        for m in f.MODELS:
            f.run(args(stage, m))
    recalls = [p for _, p in seen if "no patient yet" in p]
    assert len(recalls) == 6 and not any("SECRET NOTE" in p for p in recalls)
    n = len(seen)
    f.run(args("apply", "gemma"))
    assert len(seen) == n  # nothing is redone
    key = {str(c): f.sides(str(c)) for c in range(3)}
    (root / "formula" / "formula_grades.json").write_text(json.dumps({c: {s: "right" if k[s] == "medgemma" else "wrong" for s in "AB"} for c, k in key.items()}))
    f.report()
    out = capsys.readouterr().out
    assert "MAIN: Gemma, MedGemma's formulas vs its own     +100.0" in out
    assert "gemma     wrong     3 calculators     0.0% right on 12 patients" in out
    html = (root / "formula" / "grade.html").read_text()
    assert html.count("</script>") == 3 and "reference 0" in html
