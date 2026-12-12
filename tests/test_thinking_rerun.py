"""Update 8 script on fake data. No GPU, no downloads."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import mgi.paths

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
N = 12


@pytest.fixture
def tr(monkeypatch, tmp_path):
    monkeypatch.setattr(mgi.paths, "setup", lambda: None)
    import formula_check
    import thinking_rerun

    test = [{"Row Number": i, "Calculator ID": i % 3, "Calculator Name": f"Calc {i % 3}", "Question": f"What is score {i % 3}?",
             "Patient Note": f"note {i}", "Output Type": "decimal", "Lower Limit": "1", "Upper Limit": "1"} for i in range(N)]
    shots = [{"Calculator ID": c, "Patient Note": "other", "Question": "q", "Ground Truth Explanation": "ref", "Ground Truth Answer": "1"} for c in range(3)]
    monkeypatch.setattr(formula_check, "RESULTS", tmp_path)
    monkeypatch.setattr(formula_check, "OUT", tmp_path / "formula")
    monkeypatch.setattr(formula_check, "medcalc", lambda: (test, shots))
    monkeypatch.setattr(thinking_rerun, "medcalc", lambda: (test, shots))
    monkeypatch.setattr(thinking_rerun, "INPUTS", tmp_path / "inputs")
    monkeypatch.setattr(thinking_rerun, "N_GREEDY", 4)
    (tmp_path / "step1" / "gemma").mkdir(parents=True)
    (tmp_path / "step1" / "gemma" / "medcalc_direct.jsonl").write_text(
        "".join(json.dumps({"id": f"medcalc-{i}", "cluster": str(i % 3), "correct": False, "status": "ok", "finished": True}) + "\n" for i in range(N)))
    (tmp_path / "formula").mkdir()
    for m in formula_check.MODELS:
        (tmp_path / "formula" / f"{m}_recall.jsonl").write_text("".join(json.dumps({"id": str(c), "output": f"FORMULA BY {m}"}) + "\n" for c in range(3)))
    thinking_rerun.make_inputs()
    return thinking_rerun, tmp_path


def test_split_answer(tr):
    t, _ = tr
    assert t.split_answer("<|channel>thought\nFinal answer: 9<channel|>Final answer: 1") == ("Final answer: 9", "Final answer: 1")
    assert t.split_answer("<|channel>thought\nFinal answer: 9") == ("Final answer: 9", "")  # thinking never closed
    assert t.split_answer("Final answer: 1") == ("", "Final answer: 1")


def test_score_counts_cut_off_and_unreadable_as_wrong(tr):
    t, _ = tr
    item = {"id": "medcalc-7", "cluster": "1", "grader": "number", "low": 1.0, "high": 1.0}
    right = "<|channel>thought\nhm<channel|>Final answer: 1"
    assert t.score(item, right, True, 5)["correct"] is True
    cut = t.score(item, right, False, 5)
    assert (cut["correct"], cut["status"], cut["seed"]) == (False, "cut_off", 7)
    # An answer written only inside the thinking block does not count.
    lost = t.score(item, "<|channel>thought\nFinal answer: 1<channel|>It is one.", True, 5)
    assert (lost["correct"], lost["status"]) == (False, "no_answer")


def test_is_loop(tr):
    t, _ = tr
    unit = "".join(chr(97 + i % 26) for i in range(100))
    assert t.is_loop("start " + unit * 5, False)
    assert not t.is_loop("start " + unit * 5, True)  # finished answers are never loops
    assert not t.is_loop("".join(str(i) for i in range(2000)), False)


def test_check_config(tr):
    t, _ = tr
    good = SimpleNamespace(generation_config=SimpleNamespace(**t.SAMPLING))
    assert t.check_config(good) == t.SAMPLING
    with pytest.raises(SystemExit):
        t.check_config(SimpleNamespace(generation_config=SimpleNamespace(**{**t.SAMPLING, "top_k": 50})))


def test_run_and_report(tr, monkeypatch, capsys):
    t, root = tr
    import torch

    seen, state, sizes = [], {}, []

    def one(prompt, seed, greedy):
        seen.append((state["m"], prompt, seed, greedy))
        if greedy and state["m"] == "medgemma":
            return "<|channel>thought\n" + "abcdefghij" * 60, False, 8192  # loops and is cut off
        right = state["m"] == "medgemma" or "BY medgemma" in prompt
        return f"<|channel>thought\nFinal answer: 2<channel|>Final answer: {1 if right else 2}", True, 3000 if seed == 0 and state["m"] == "medgemma" else 10 + seed

    def fake(model, tok, prompts, seeds, greedy):
        if len(prompts) == 5 and state["m"] == "gemma" and not state.get("failed"):
            state["failed"] = True
            raise torch.cuda.OutOfMemoryError()  # once: the batch must be redone in halves with the same seeds
        sizes.append(len(prompts))
        return [one(p, s, greedy) for p, s in zip(prompts, seeds)]

    gen = SimpleNamespace(**t.SAMPLING, eos_token_id=[1])
    model = SimpleNamespace(generation_config=gen, lm_head=SimpleNamespace(weight=SimpleNamespace(device="cpu")))
    monkeypatch.setattr(t, "answer_batch", fake)
    monkeypatch.setattr(t, "load_model", lambda m, gpu, index: (state.update(m=m), (model, None))[1])
    monkeypatch.setattr(t, "machine", lambda d: {"gpu": "fake"})
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    out, bucket = root / "update8", root / "bucket"
    args = lambda m, part=(0, 1), **kw: SimpleNamespace(**{**dict(model=m, gpu="x", gpu_index=0, part=part, limit=None, pad=False, batch=5, out=str(out), mirror=str(bucket)), **kw})
    with pytest.raises(SystemExit):
        t.report(args(None))  # nothing has run
    t.run(args("gemma"))
    for part in (0, 1):  # MedGemma split over two cards
        t.run(args("medgemma", (part, 2)))
    assert len(t.fc.read(out / "medgemma_plain.0of2.jsonl")) == N // 2
    assert sizes[:2] == [2, 3] and [s for _, _, s, _ in seen[:5]] == [9, 7, 11, 3, 10]  # the batch that ran out of memory was redone in halves, same seeds
    assert sorted(p.name for p in bucket.iterdir()) == sorted(p.name for p in out.iterdir())  # everything is mirrored
    assert (bucket / "gemma_plain.jsonl").read_bytes() == (out / "gemma_plain.jsonl").read_bytes()
    # A dry run in a folder inside the output is never scored, and the report does not read it.
    dry = out / "dry_run"
    t.run(args("medgemma", limit=3, pad=True, batch=5, out=str(dry), mirror=None))
    assert sizes[-2:] == [5, 5] and len(t.fc.read(dry / "medgemma_plain.jsonl")) == 3  # padded with repeats, repeats not saved
    del seen[-10:]
    with pytest.raises(SystemExit):
        t.report(args(None, out=str(dry)))
    assert len(seen) == 3 * N + 4 + N + 4
    # The same question gets the same seed in both models and in every run.
    plain = {m: {p: s for mm, p, s, g in seen if mm == m and not g and "Use this formula" not in p} for m in t.MODELS}
    assert plain["gemma"] == plain["medgemma"] and len(set(plain["gemma"].values())) == N
    assert sum("FORMULA BY medgemma" in p for m, p, _, _ in seen if m == "gemma") == N
    assert not any("Use this formula" in p for m, p, _, _ in seen if m == "medgemma")
    assert not any(g for _, p, _, g in seen if "Use this formula" in p)  # formula runs are always sampled
    n = len(seen)
    t.run(args("gemma"))
    assert len(seen) == n  # nothing is redone
    t.report(args(None))
    out = capsys.readouterr().out
    assert "Batches split after running out of memory: 1." in out
    within = next(x for x in out.splitlines() if x.startswith("medgemma  "))
    assert within.split()[1:] == ["91.7", "100.0", "100.0"]  # one right answer took 3,000 tokens
    assert "H5: MedGemma minus Gemma, plain                     +100.0   [+100.0, +100.0]" in out
    assert "H6: Gemma, MedGemma's formulas minus its own        +100.0   [+100.0, +100.0]" in out
    greedy = next(x for x in out.splitlines() if x.startswith("medgemma greedy"))
    assert greedy.split()[2:] == ["4", "0.0", "4", "0", "4", "8192"]
    assert json.loads((bucket / "gemma_settings.json").read_text())["generation_config"] == t.SAMPLING


def test_sampler_rows_do_not_depend_on_the_batch(tr):
    t, _ = tr
    import torch

    scores = torch.randn(3, 500, generator=torch.Generator().manual_seed(0)) * 3
    ids = torch.zeros(3, 1, dtype=torch.long)
    both, alone = t.sampler([5, 6, 7], "cpu"), t.sampler([6], "cpu")
    for _ in range(20):
        out = both(ids, scores)
        assert (out == 0).sum(1).tolist() == [1, 1, 1] and torch.isinf(out).sum().item() == 3 * 499
        pick = out.argmax(1)
        assert pick[1] == alone(ids[1:2], scores[1:2]).argmax(1)[0]  # same seed, same draws, whatever else is in the batch
        assert all(p in scores[r].topk(t.SAMPLING["top_k"]).indices for r, p in enumerate(pick))
    assert len({tuple(both(ids, scores).argmax(1).tolist()) for _ in range(20)}) > 1  # it does sample


def test_answer_batch_on_a_tiny_model(tr, monkeypatch):
    t, _ = tr
    import torch
    from test_repo import tiny

    class Tok:
        def apply_chat_template(self, chats, **kw):
            assert kw["enable_thinking"] is True
            return [c[0]["content"] for c in chats]

        def __call__(self, text, **kw):
            ids = [[5 + ord(ch) % 90 for ch in x] for x in text]
            width = max(map(len, ids))
            return type("Enc", (dict,), {"to": lambda self, d: self})(
                input_ids=torch.tensor([[0] * (width - len(x)) + x for x in ids]),
                attention_mask=torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids]))

        def decode(self, ids, skip_special_tokens):
            return " ".join(map(str, ids))

    model = tiny(0)
    model.generation_config.eos_token_id, model.generation_config.pad_token_id = [7, 8], 0
    t_max = 12
    monkeypatch.setattr(t, "MAX_NEW", t_max)
    monkeypatch.setattr(t, "MAX_GREEDY", t_max)
    a, b, c = (t.answer_batch(model, Tok(), ["hello there", "hi"], seeds, False) for seeds in ([1, 2], [1, 2], [3, 4]))
    g = t.answer_batch(model, Tok(), ["hello there", "hi"], [1, 2], True)
    assert a == b and a != c and g != a  # a seed fixes the answer, and greedy ignores it
    for text, finished, n in a + g:
        ids = [int(x) for x in text.split()]
        assert len(ids) == n and not {7, 8} & set(ids) and finished == (n < t_max)
