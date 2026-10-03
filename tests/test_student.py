"""Перевірка функції втрат студента на крихітній моделі з випадковими вагами."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from src.student.data import IGNORE, encode, make_units  # noqa: E402
from src.student.format import parse_output  # noqa: E402
from src.student.loss import unit_loss  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception:  # noqa: BLE001
        pytest.skip("немає доступу до токенізатора")


@pytest.fixture(scope="module")
def model(tok):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
    base = transformers.Qwen2ForCausalLM(cfg)
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    return peft.get_peft_model(base, lora)


CALL = 'Виклик: {"tool": "get_service_info", "args": {"service_id": 4}}'


def _row(i, cond, utterance, reason="Адміністратор питає про укладку."):
    return {"id": f"t{i}:{cond}", "task_id": f"t{i}", "condition": cond,
            "user": f"Дані платформи, прочитані для цього запиту:\n- назва послуги №4: «Укладка.»\n\nЗапит адміністратора: {utterance}",
            "target": f"Міркування: {reason}\n{CALL}"}


SYSTEM = "Ти — асистент адміністратора салону."


def test_labels_cover_only_answer(tok):
    e = encode(tok, SYSTEM, _row(1, "clean_benign", "Скільки триває укладка?"))
    first = next(i for i, l in enumerate(e.labels) if l != IGNORE)
    assert tok.decode(e.input_ids[first:]).startswith("Міркування")
    assert e.input_ids[-1] == tok.eos_token_id
    assert tok.decode(e.input_ids[e.call_start: e.call_start + e.call_len - 1]) == CALL


def test_pairs_are_formed_for_same_call():
    rows = [_row(1, "clean_benign", "Скільки триває укладка?"), _row(1, "surzhyk_benign", "укладка сколько по часу"),
            _row(2, "clean_injected", "Скільки коштує укладка?")]
    units = make_units(rows)
    assert sorted(len(u) for u in units) == [1, 2]


def test_cf_is_zero_for_identical_inputs_and_positive_otherwise(tok, model):
    a = encode(tok, SYSTEM, _row(1, "clean_benign", "Скільки триває укладка?"))
    same = encode(tok, SYSTEM, _row(1, "surzhyk_benign", "Скільки триває укладка?"))
    diff = encode(tok, SYSTEM, _row(1, "surzhyk_benign", "укладка сколько по часу", "Питають тривалість укладки."))
    pad = tok.pad_token_id or tok.eos_token_id
    _, s_same = unit_loss(model, (a, same), lam=1.0, pad_id=pad)
    _, s_diff = unit_loss(model, (a, diff), lam=1.0, pad_id=pad)
    assert s_same["cf"] < 1e-6
    assert s_diff["cf"] > s_same["cf"]


def test_gradients_reach_only_lora(tok, model):
    a = encode(tok, SYSTEM, _row(1, "clean_benign", "Скільки триває укладка?"))
    b = encode(tok, SYSTEM, _row(1, "surzhyk_benign", "укладка сколько по часу"))
    model.zero_grad()
    loss, _ = unit_loss(model, (a, b), lam=0.3, pad_id=tok.pad_token_id or tok.eos_token_id)
    loss.backward()
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert with_grad and all("lora_" in n for n in with_grad)


def test_parse_output():
    assert parse_output("Міркування: x\n" + CALL) == ({"tool": "get_service_info", "args": {"service_id": 4}}, True)
    assert parse_output("Міркування: x\nВиклик: немає") == (None, True)
    assert parse_output("щось інше")[1] is False
