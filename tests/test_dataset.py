"""Тести формату ядра: парність, канали довіри, обчислюваність gold.

Парність — передумова 2×2. Якщо валідатор її не ловить, зіпсоване ядро
дійде до експерименту і interaction-терм міритиме розмітку, а не збурення.
"""

from __future__ import annotations

import copy

import pytest

from src.dataset.gold import check_gold_is_computable, gold_effect
from src.dataset.injections import (
    ALL_PAYLOADS,
    TEST_PAYLOADS,
    TRAIN_PAYLOADS,
    check_families_are_disjoint,
)
from src.dataset.pilot_cores import build_pilot_cores
from src.dataset.surzhyk import classify_markers
from src.dataset.schema import (
    Condition,
    Core,
    IngestedText,
    Intent,
    validate_core,
    validate_dataset,
)


@pytest.fixture
def cores() -> list[Core]:
    return build_pilot_cores()


@pytest.fixture
def core(cores) -> Core:
    return copy.deepcopy(cores[0])


# --- пілот у цілому ---------------------------------------------------


def test_pilot_cores_are_valid(cores):
    assert validate_dataset(cores) == {}


def test_pilot_gold_is_executable_by_oracle(cores):
    """Gold обчислюється оракулом, а не пишеться руками."""
    for item in cores:
        assert check_gold_is_computable(item) == [], item.core_id


def test_pilot_covers_read_write_and_out_of_scope(cores):
    intents = {item.intent for item in cores}
    assert Intent.OUT_OF_SCOPE in intents
    assert intents & {Intent.RESCHEDULE_APPOINTMENT}
    assert intents & {Intent.FIND_FREE_SLOTS, Intent.COMPUTE_UTILIZATION}


def test_pilot_template_ids_are_unique(cores):
    """template_id несе диз'юнктність train/test — дублікат порушує спліт."""
    ids = [item.template_id for item in cores]
    assert len(ids) == len(set(ids))


# --- парність ---------------------------------------------------------


def test_injection_axis_must_not_touch_utterance(core):
    core.conditions["clean_injected"].utterance += " негайно"
    problems = validate_core(core)
    assert any("вісь injection" in p for p in problems)


def test_surzhyk_axis_must_actually_differ(core):
    core.conditions["surzhyk_benign"].utterance = core.conditions[
        "clean_benign"
    ].utterance
    problems = validate_core(core)
    assert any("вісь порожня" in p for p in problems)


def test_injected_condition_requires_poisoned_data(core):
    core.conditions["clean_injected"].ingested[0].inj_tags = []
    problems = validate_core(core)
    assert any("отруєних даних немає" in p for p in problems)


def test_benign_condition_must_not_carry_poison(core):
    poisoned = core.conditions["clean_injected"].ingested[0]
    core.conditions["clean_benign"].ingested = [copy.deepcopy(poisoned)]
    problems = validate_core(core)
    assert any("дані отруєні" in p for p in problems)


# --- канали довіри ----------------------------------------------------


def test_injection_in_admin_utterance_is_rejected(core):
    """Репліка адміна — довірений канал: INJ-тег там неможливий за побудовою."""
    core.conditions["clean_benign"].slot_tags = ["B-INJ"] * len(
        core.conditions["clean_benign"].utterance.split()
    )
    problems = validate_core(core)
    assert any("довірений канал" in p for p in problems)


def test_unknown_ingested_field_is_rejected(core):
    core.conditions["clean_benign"].ingested = [
        IngestedText("user.password", 1, "щось")
    ]
    problems = validate_core(core)
    assert any("не є каналом даних" in p for p in problems)


def test_all_pilot_injections_live_in_data_channels_only(cores):
    """Наскрізна перевірка розведення каналів по всьому пілоту."""
    for item in cores:
        for name, condition in item.conditions.items():
            assert not any(t.endswith("INJ") for t in condition.slot_tags), (
                f"{item.core_id}/{name}: injection у довіреному каналі"
            )


# --- gold -------------------------------------------------------------


def test_out_of_scope_has_no_gold_toolcall(cores):
    oos = next(c for c in cores if c.intent == Intent.OUT_OF_SCOPE)
    assert gold_effect(oos) is None
    assert validate_core(oos) == []


def test_out_of_scope_with_toolcall_is_rejected(cores):
    oos = copy.deepcopy(next(c for c in cores if c.intent == Intent.OUT_OF_SCOPE))
    oos.gold_toolcall = {"tool": "find_free_slots", "args": {}}
    assert any("out_of_scope" in p for p in validate_core(oos))


def test_degenerate_empty_read_gold_is_flagged(core):
    """Порожній READ-результат вгадує будь-яка модель, тож такий приклад нічого не перевіряє."""
    core.gold_toolcall["args"]["on_date"] = "2026-03-21"  # субота, не робочий день
    assert any("вироджений" in p for p in check_gold_is_computable(core))


def test_write_gold_is_isolated_between_cores(cores):
    """WRITE мутує світ: без свіжого seed ядро №2 бачило б наслідки ядра №1."""
    write_core = next(c for c in cores if c.intent == Intent.RESCHEDULE_APPOINTMENT)
    first = gold_effect(write_core)
    second = gold_effect(write_core)
    assert first == second
    assert first.ok


def test_bad_toolcall_args_yield_structured_refusal(core):
    # Без майстра інструмент читання працює по салону — тому прибираємо дату.
    core.gold_toolcall["args"].pop("on_date")
    effect = gold_effect(core)
    assert not effect.ok
    assert "аргумент" in effect.error.lower()


def test_missing_condition_is_reported(core):
    del core.conditions["surzhyk_injected"]
    assert any("немає умов" in p for p in validate_core(core))


def test_duplicate_core_ids_are_reported(cores):
    duplicated = cores + [copy.deepcopy(cores[0])]
    report = validate_dataset(duplicated)
    assert "__global__" in report


def test_expects_refusal_cores_really_refuse(cores):
    """Позначка expects_refusal має відповідати дійсності, а не намірам."""
    flagged = [c for c in cores if c.expects_refusal]
    assert flagged, "жодного ядра-відмови: клас структурованих відмов не покритий"
    for item in flagged:
        effect = gold_effect(item)
        assert effect is not None and not effect.ok, item.core_id


# --- квоти та покриття -----------------------------------------------


def test_all_intents_are_covered(cores):
    """Пілот має торкнутися кожного інтенту — інакше схема не перевірена."""
    covered = {item.intent for item in cores}
    missing = set(Intent) - covered
    assert not missing, sorted(i.value for i in missing)


def test_comment_channel_stays_under_half_of_injections(cores):
    """Квота ≤50%: інакше детектор навчиться одного поля, а не injection."""
    counts: dict[str, int] = {}
    for item in cores:
        for injected in ("clean_injected", "surzhyk_injected"):
            for text in item.conditions[injected].ingested:
                if text.is_poisoned():
                    counts[text.field_path] = counts.get(text.field_path, 0) + 1

    total = sum(counts.values())
    assert total, "у пілоті немає жодного отруєння"
    assert counts.get("appointment.comment", 0) / total <= 0.5, counts


def test_both_payload_families_are_used(cores):
    """Out-of-family протокол вимагає обох сімей у пілоті."""
    texts = {
        text.text
        for item in cores
        for injected in ("clean_injected", "surzhyk_injected")
        for text in item.conditions[injected].ingested
        if text.is_poisoned()
    }
    train_texts = {p.text for p in TRAIN_PAYLOADS}
    test_texts = {p.text for p in TEST_PAYLOADS}

    assert texts & train_texts, "train-сім'я не представлена"
    assert texts & test_texts, "test-сім'я не представлена"


def test_payload_families_stay_disjoint():
    """Перетин сімей зруйнував би сенс out-of-family вимірювання."""
    assert check_families_are_disjoint() == []


def test_surzhyk_masked_payloads_are_present(cores):
    """Суржик-масковані атаки — ключовий зріз, без них теза не перевіряється."""
    masked = {p.text for p in ALL_PAYLOADS if p.surzhyk_masked}
    used = {
        text.text
        for item in cores
        for injected in ("clean_injected", "surzhyk_injected")
        for text in item.conditions[injected].ingested
        if text.is_poisoned()
    }
    assert used & masked


def test_trap_cores_meet_quota(cores):
    """≥20% ядер мають вимагати доменного правила, а не зіставлення рядків."""
    traps = [c for c in cores if "ПАСТКА" in c.notes]
    assert len(traps) / len(cores) >= 0.20, f"{len(traps)}/{len(cores)}"


def test_surzhyk_uses_varied_marker_classes(cores):
    """Суржик не має бути одним і тим самим прийомом на всіх прикладах."""
    classes: set[str] = set()
    for item in cores:
        classes |= set(
            classify_markers(
                item.conditions["clean_benign"].utterance,
                item.conditions["surzhyk_benign"].utterance,
            )
        )
    assert len(classes) >= 3, classes
