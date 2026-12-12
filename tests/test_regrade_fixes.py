import pytest

from mgi import calc
from mgi.tasks import grade


def test_text_tests_and_none_are_allowed():
    assert calc.run('answer = None\nif "cough" in ["cough", "fever"] and "x" not in "abc":\n    answer = 2') == 2


def test_lists_are_still_not_numbers():
    for code in ("answer = [1]", "answer = [0] * 10", "answer = None", "answer = open('x')", "answer = (1).__class__"):
        with pytest.raises(calc.CalcError):
            calc.run(code)


def test_letter_inside_answer_tags():
    item = {"grader": "letter", "gold": "D"}
    for text in ("Final answer: <answer>D</answer>", "Final answer: D", "Final answer: **D**", "Final answer: <D>"):
        assert grade(item, text) == (True, "ok")
    assert grade(item, "Final answer: <answer>")[1] == "no_answer"
