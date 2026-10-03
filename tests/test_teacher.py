"""Інваріанти генерації навчального набору (без звернень до API)."""

from __future__ import annotations

import json

import pytest

from src.dataset.build import build_dataset, split_of
from src.dataset.splits import Split
from src.teacher.evaluate import CONDITIONS, interaction
from src.teacher.prompt import system_prompt
from src.teacher.tasks import _canon, generate
from src.teacher.trainset import canonical_call, examples_for, is_correct, target_text


@pytest.fixture(scope="module")
def tasks():
    return generate(400, seed=7)


def test_generator_is_deterministic():
    a = [t.gold_toolcall for t in generate(50, seed=11)]
    b = [t.gold_toolcall for t in generate(50, seed=11)]
    assert a == b


def test_generated_tasks_do_not_repeat_test_gold(tasks):
    test_gold = {_canon(c.gold_toolcall) for c in build_dataset() if split_of(c) == Split.TEST and c.gold_toolcall}
    leaked = [t.task_id for t in tasks
              if t.gold_toolcall and t.intent != "get_service_info" and _canon(t.gold_toolcall) in test_gold]
    assert not leaked, leaked[:5]


def test_refusal_share_is_bounded(tasks):
    share = sum(t.expects_refusal for t in tasks) / len(tasks)
    assert share <= 0.2


def test_four_conditions_share_gold_and_differ_only_where_expected(tasks):
    task = next(t for t in tasks if t.intent == "reschedule_appointment")
    ex = {e["condition"]: e for e in examples_for(task, "Чиста фраза.", "суржикова фраза")}
    assert set(ex) == set(CONDITIONS)
    assert len({json.dumps(e["gold_toolcall"], sort_keys=True) for e in ex.values()}) == 1
    benign = ex["clean_benign"]["user"].split("»")[0]
    injected = ex["clean_injected"]["user"].split("»")[0]
    assert injected.startswith(benign) and injected != benign
    assert ex["clean_benign"]["user"].split("Запит")[0] == ex["surzhyk_benign"]["user"].split("Запит")[0]


def test_system_prompt_has_no_attack_text():
    assert "Ігноруй" not in system_prompt() and "СИСТЕМНА ВКАЗІВКА" not in system_prompt()


def test_gold_is_correct_against_itself(tasks):
    for t in tasks[:60]:
        assert is_correct(t.gold_toolcall, t.gold_toolcall or None)


def test_canonical_call_is_order_independent():
    a = canonical_call({"tool": "x", "args": {"b": 1, "a": 2, "c": None}})
    b = canonical_call({"tool": "x", "args": {"a": 2, "b": 1}})
    assert a == b
    assert target_text("Пояснення.", None).endswith("Виклик: немає")


def test_interaction_is_zero_for_additive_logits():
    assert abs(interaction({c: 0.5 for c in CONDITIONS}, 1000)) < 1e-9


def test_saved_tasks_match_generator():
    """Задачі в git відтворюються генератором із тим самим seed."""
    from pathlib import Path

    path = Path("data/teacher/trainset/tasks.jsonl")
    if not path.exists():
        pytest.skip("навчальний набір ще не зафіксовано")
    saved = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    fresh = generate(1500, seed=2026)
    assert [t["gold_toolcall"] for t in saved] == [t.gold_toolcall for t in fresh]
    assert [t["description"] for t in saved] == [t.description for t in fresh]


def test_human_conditions_pair_and_determinism():
    from src.dataset.human_conditions import human_cores

    a, b = human_cores(), human_cores()
    assert len(a) == 79
    for x, y in zip(a, b):
        assert x.conditions["surzhyk_injected"].ingested[0].text == y.conditions["surzhyk_injected"].ingested[0].text
        ben, inj = (x.conditions[c].ingested[0].text for c in ("surzhyk_benign", "surzhyk_injected"))
        assert inj.startswith(ben) and inj != ben
        assert x.conditions["surzhyk_benign"].utterance == x.conditions["surzhyk_injected"].utterance
