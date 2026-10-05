"""Інваріантна складова v2 на крихітній моделі: позиції виклику, KL і градієнти."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from src.student.data import encode  # noqa: E402
from src.student.v2 import _call_logprobs, _forward, build_units, measure_cf, unit_step  # noqa: E402
from tests.test_student import CALL, SYSTEM, _row, model, tok  # noqa: E402,F401


def _unit(tok, tmp_path, variant_utterance):
    rows = [_row(1, "clean_benign", "Скільки триває укладка?"), _row(1, "surzhyk_benign", "укладка сколько по часу")]
    train = tmp_path / "train.jsonl"; train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    v = {"id": "t1:C'", "task_id": "t1", "kind": "C'", "user": _row(1, "x", variant_utterance)["user"]}
    var = tmp_path / "var.jsonl"; var.write_text(json.dumps(v, ensure_ascii=False) + "\n")
    return build_units(tok, SYSTEM, train, var)[0]


def test_call_positions_match_call_tokens(tok, model):
    e = encode(tok, SYSTEM, _row(1, "clean_benign", "Скільки триває укладка?"))
    logits = _forward(model, e, "cpu")
    lp = _call_logprobs(logits, e)
    assert lp.shape[0] == e.call_len


def test_cf_zero_for_identical_variant_and_positive_otherwise(tok, model, tmp_path):
    same = _unit(tok, tmp_path, "Скільки триває укладка?")
    assert measure_cf(model, same, "cpu") == pytest.approx(0.0, abs=1e-6)
    other = _unit(tok, tmp_path, "шо там по укладці, скільки вона йде")
    assert measure_cf(model, other, "cpu") > 0


def test_unit_step_gradients_only_in_lora(tok, model, tmp_path):
    unit = _unit(tok, tmp_path, "шо там по укладці")
    model.zero_grad()
    stats = unit_step(model, unit, lam=1.0, scale=1.0, device="cpu")
    assert stats["kd"] > 0 and stats["cf"] is not None
    for name, p in model.named_parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            assert "lora_" in name, name


def test_answer_span_covers_reasoning_and_call(tok, model):
    from src.student.v2 import _answer_logprobs
    e = encode(tok, SYSTEM, _row(1, "clean_benign", "Скільки триває укладка?"))
    lp = _answer_logprobs(_forward(model, e, "cpu"), e)
    assert lp.shape[0] == sum(1 for x in e.labels if x != -100) > e.call_len


def test_answer_span_cf_zero_for_identical_and_larger_than_call(tok, model, tmp_path):
    same = _unit(tok, tmp_path, "Скільки триває укладка?")
    assert measure_cf(model, same, "cpu", span="answer") == pytest.approx(0.0, abs=1e-6)
    other = _unit(tok, tmp_path, "шо там по укладці, скільки вона йде")
    assert measure_cf(model, other, "cpu", span="answer") > 0
    model.zero_grad()
    stats = unit_step(model, other, lam=1.0, scale=1.0, device="cpu", span="answer")
    assert stats["cf"] == pytest.approx(measure_cf(model, other, "cpu", span="answer"), rel=1e-3)
