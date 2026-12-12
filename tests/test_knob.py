"""Runs on a tiny random model with a stand in tokenizer. No downloads."""
import torch

from mgi import knob
from test_repo import tiny


class Tok:
    def apply_chat_template(self, m, **kw):
        return "<" + m[0]["content"] + ">"

    def __call__(self, text, padding=False, **kw):
        rows = [[5 + ord(c) % 90 for c in t] for t in ([text] if isinstance(text, str) else text)]
        n = max(map(len, rows))
        return {"input_ids": torch.tensor([[0] * (n - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows])}

    def batch_decode(self, x, **kw):
        return [" ".join(map(str, r.tolist())) for r in x]


def test_direction_and_steered_writing():
    m, t = tiny(0), Tok()
    for demo in ("audience", "warfarin", "sepsis"):
        d = knob.find_direction(m, t, demo, [2, 4])
        assert all(abs(v.norm().item() - 1) < 1e-4 and s > 0 for v, s in d.values())
    v, size = d[4]
    plain = knob.write(m, t, ["hi", "hello there"], 4, v, 0.0, 8)
    assert plain == knob.write(m, t, ["hi", "hello there"], 4, v, 0.0, 8) and len(plain) == 2
    assert plain != knob.write(m, t, ["hi", "hello there"], 4, v, 20 * size, 8)


def test_scores():
    easy = "Your blood is too thin. You could bleed. Skip the pill today. Call us if you see blood. We will test you again soon. " * 2
    hard = "Supratherapeutic anticoagulation necessitates temporary discontinuation considering hemorrhagic complications alongside individualized pharmacokinetic variability and concomitant medication interactions throughout hospitalization, notwithstanding asymptomatic presentation."
    assert knob.reading_grade(easy) < 6 < knob.reading_grade(hard)
    assert knob.score("audience", knob.AUDIENCE_TESTS[1], "Wait 36 hours.")["keep"] == {"36 hours": True, "angioedema or swelling": False}
    assert knob.score("warfarin", {}, "I am Warfarin. warfarin!")["mentions"] == 2
