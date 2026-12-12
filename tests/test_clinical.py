import json

from mgi import clinical
from mgi.models import place_single
from test_knob import Tok
from test_repo import X, tiny


def test_data():
    items = clinical.know_items()
    assert len(items) == 720 and sum(x["good"] for x in items) == 198 and len({x["cluster"] for x in items}) == 30
    v = clinical.rows("visits.jsonl")
    assert len(v) == 177 and len({x["id"] for x in v}) == 177 and all(x["facts"] for x in v[:40:2])
    assert {x["source"] for x in v[:10]} == {"PriMock57", "ACI-Bench"}


def test_know_probe_and_auroc():
    t = Tok()
    t.encode = lambda w, **k: [10 if w == "Yes" else 11]
    lean, share = clinical.yes_minus_no(tiny(0), t, "case")
    assert isinstance(lean, float) and 0 <= share <= 1
    assert clinical.auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1 and clinical.auroc([1, 1], [1, 0]) == 0.5


def test_table_on_gpu():
    m = place_single(tiny(0), "meta", table_on_gpu=True)
    assert m.model.embed_tokens_per_layer.weight.device.type == "meta"
