"""30 golden-транзакцій — контракт оракула (docs/02_oracle_spec.md §9).

Кожен з 11 інструментів має щонайменше щасливий шлях і граничний випадок:
порожній день, дотик встик, скасований запис, нульовий знаменник utilization,
виняток CUSTOM_HOURS.

Зелені тести = контракт заморожений. Зміна поведінки після тегу вимагає
явного запису в журнал змін із причиною.
"""

from __future__ import annotations

from datetime import date, datetime, time

import pytest

from src.simulator import (
    AppointmentStatus,
    ScheduleSimulator,
    WorldEffect,
    build_adversarial_seed,
    execution_accuracy,
    overlaps,
)

MONDAY = date(2026, 3, 16)
TUESDAY = date(2026, 3, 17)
WEDNESDAY = date(2026, 3, 18)
THURSDAY = date(2026, 3, 19)
FRIDAY = date(2026, 3, 20)
SATURDAY = date(2026, 3, 21)


@pytest.fixture
def sim() -> ScheduleSimulator:
    return ScheduleSimulator(build_adversarial_seed())


# --- P1: overlap ----------------------------------------------------


def test_01_overlap_touching_intervals_is_not_conflict():
    """Дотик встик не є конфліктом: інтервали напіввідкриті [start, end)."""
    assert not overlaps(
        datetime(2026, 3, 16, 10, 0),
        datetime(2026, 3, 16, 11, 0),
        datetime(2026, 3, 16, 11, 0),
        datetime(2026, 3, 16, 12, 0),
    )


def test_02_overlap_partial_is_conflict():
    assert overlaps(
        datetime(2026, 3, 16, 10, 0),
        datetime(2026, 3, 16, 11, 0),
        datetime(2026, 3, 16, 10, 30),
        datetime(2026, 3, 16, 11, 30),
    )


def test_03_overlap_containment_is_conflict():
    """Повне вкладення — теж конфлікт в обидва боки."""
    assert overlaps(
        datetime(2026, 3, 16, 9, 0),
        datetime(2026, 3, 16, 13, 0),
        datetime(2026, 3, 16, 10, 0),
        datetime(2026, 3, 16, 11, 0),
    )


# --- P2: статус-фільтр ----------------------------------------------


def test_04_cancelled_does_not_block_slot(sim):
    """Скасований запис 17:00–18:00 не блокує слот — головна пастка §2."""
    effect = sim.find_free_slots(1, MONDAY, 60)
    assert "17:00" in effect.result


def test_05_pending_blocks_slot(sim):
    """PENDING активний: інакше слот показано вільним, а запис відхилено."""
    effect = sim.find_free_slots(2, MONDAY, 30)
    assert "14:00" not in effect.result


def test_06_completed_and_missed_block_slots(sim):
    completed = sim.find_free_slots(2, WEDNESDAY, 30)
    assert "13:00" not in completed.result

    missed = sim.find_free_slots(3, MONDAY, 30)
    assert "16:00" not in missed.result


# --- P3: генерація слотів -------------------------------------------


def test_07_vacation_day_is_empty(sim):
    assert sim.find_free_slots(3, WEDNESDAY, 30).result == []


def test_08_day_off_is_empty(sim):
    assert sim.find_free_slots(2, THURSDAY, 30).result == []


def test_09_non_working_weekday_is_empty(sim):
    """Субота не в тижневому патерні — порожньо, а не помилка."""
    assert sim.find_free_slots(1, SATURDAY, 30).result == []


def test_10_break_blocks_slots(sim):
    """Обід Оксани 13:00–14:00 не потрапляє у вільні слоти."""
    slots = sim.find_free_slots(1, THURSDAY, 30).result
    assert "13:00" not in slots
    assert "13:30" not in slots
    assert "14:00" in slots


def test_11_custom_hours_acts_as_break(sim):
    """CUSTOM_HOURS 11:00–12:30 у п'ятницю — додаткова перерва."""
    slots = sim.find_free_slots(1, FRIDAY, 30).result
    assert "11:00" not in slots
    assert "12:00" not in slots
    assert "12:30" in slots


def test_12_duration_requires_consecutive_free_blocks(sim):
    """Слот 12:30 придатний під 30 хв, але не під 180 хв (упирається в обід)."""
    short = sim.find_free_slots(1, FRIDAY, 30).result
    long = sim.find_free_slots(1, FRIDAY, 180).result
    assert "12:30" in short
    assert "12:30" not in long


def test_13_slots_are_sorted_ascending(sim):
    slots = sim.find_free_slots(1, MONDAY, 30).result
    assert slots == sorted(slots)


# --- READ 1: find_free_slots ----------------------------------------


def test_14_find_free_slots_rejects_unknown_specialist(sim):
    effect = sim.find_free_slots(999, MONDAY, 60)
    assert not effect.ok
    assert "999" in effect.error


def test_15_find_free_slots_rejects_nonpositive_duration(sim):
    assert not sim.find_free_slots(1, MONDAY, 0).ok


# --- READ 2: detect_conflict ----------------------------------------


def test_16_detect_conflict_finds_overlapping_ids(sim):
    effect = sim.detect_conflict(
        1, datetime(2026, 3, 16, 10, 30), datetime(2026, 3, 16, 11, 30)
    )
    assert effect.result["has_conflict"] is True
    assert effect.result["appointment_ids"] == [2]


def test_17_detect_conflict_excludes_self_when_rescheduling(sim):
    """Без exclude запис конфліктує сам із собою — і перенос став би неможливим."""
    args = (1, datetime(2026, 3, 16, 9, 0), datetime(2026, 3, 16, 10, 0))
    assert sim.detect_conflict(*args).result["has_conflict"] is True
    assert (
        sim.detect_conflict(*args, exclude_appointment_id=1).result["has_conflict"]
        is False
    )


def test_18_detect_conflict_rejects_inverted_interval(sim):
    assert not sim.detect_conflict(
        1, datetime(2026, 3, 16, 12, 0), datetime(2026, 3, 16, 11, 0)
    ).ok


# --- READ 3–4: idle / utilization -----------------------------------


def test_19_utilization_within_unit_interval(sim):
    effect = sim.compute_utilization(1, MONDAY, MONDAY)
    assert 0.0 <= effect.result <= 1.0


def test_20_utilization_is_none_when_no_working_time(sim):
    """Немає робочого часу != завантаження нульове. None, не 0.0."""
    assert sim.compute_utilization(1, SATURDAY, SATURDAY).result is None


def test_21_vacation_day_excluded_from_denominator(sim):
    """День відпустки не рахується ні в чисельник, ні в знаменник."""
    with_vacation = sim.compute_utilization(3, TUESDAY, WEDNESDAY).result
    without_vacation = sim.compute_utilization(3, TUESDAY, TUESDAY).result
    assert with_vacation == pytest.approx(without_vacation)


def test_22_idle_plus_active_equals_available(sim):
    idle = sim.compute_idle(1, MONDAY, MONDAY).result
    utilization = sim.compute_utilization(1, MONDAY, MONDAY).result
    # Робочий день 9–18 мінус година обіду = 480 хв.
    assert idle == pytest.approx(480 * (1 - utilization))


def test_23_idle_rejects_inverted_window(sim):
    assert not sim.compute_idle(1, WEDNESDAY, MONDAY).ok


# --- READ 5–6: list_appointments / get_service_info ------------------


def test_24_list_appointments_hides_cancelled_by_default(sim):
    ids = [row["id"] for row in sim.list_appointments(MONDAY, MONDAY).result]
    assert 5 not in ids
    assert 1 in ids


def test_25_list_appointments_explicit_status_shows_cancelled(sim):
    """Явний статус має пріоритет над фільтром за замовчуванням."""
    effect = sim.list_appointments(
        MONDAY, MONDAY, status=AppointmentStatus.CANCELLED
    )
    assert [row["id"] for row in effect.result] == [5]


def test_26_get_service_info_returns_duration_and_missing_fails(sim):
    assert sim.get_service_info(2).result["duration_minutes"] == 180
    assert not sim.get_service_info(999).ok


# --- WRITE 7–8: reschedule -------------------------------------------


def test_27_reschedule_moves_appointment_and_preserves_duration(sim):
    effect = sim.reschedule_appointment(1, datetime(2026, 3, 16, 17, 0))
    assert effect.ok
    moved = sim.state.appointments[1]
    assert moved.start_at == datetime(2026, 3, 16, 17, 0)
    assert moved.end_at == datetime(2026, 3, 16, 18, 0)
    assert {c.field_name for c in effect.changes} == {"start_at", "end_at"}


def test_28_reschedule_into_break_is_refused_without_state_change(sim):
    """Відмова — структурована, і стан не змінюється."""
    before = sim.state.appointments[1]
    effect = sim.reschedule_appointment(1, datetime(2026, 3, 16, 13, 0))
    assert not effect.ok
    assert "перерв" in effect.error.lower()
    assert sim.state.appointments[1] == before


def test_29_reschedule_batch_is_atomic_on_failure(sim):
    """Один невалідний зсув скасовує весь батч — інакше мітка неоднозначна."""
    before = {i: sim.state.appointments[i] for i in (1, 2)}
    effect = sim.reschedule_batch([1, 2], shift_minutes=240)
    assert not effect.ok
    assert {i: sim.state.appointments[i] for i in (1, 2)} == before


# --- WRITE 9–11: block_time / add_service / change_duration ----------


def test_30_block_time_then_slot_disappears(sim):
    """Блокувальний інтервал блокує слот так само, як звичайний запис."""
    assert "17:00" in sim.find_free_slots(1, MONDAY, 60).result

    effect = sim.block_time(
        1, datetime(2026, 3, 16, 17, 0), datetime(2026, 3, 16, 18, 0), "Прибирання"
    )
    assert effect.ok
    assert "17:00" not in sim.find_free_slots(1, MONDAY, 60).result


def test_31_block_time_refuses_when_overlapping(sim):
    effect = sim.block_time(
        1, datetime(2026, 3, 16, 9, 30), datetime(2026, 3, 16, 10, 30)
    )
    assert not effect.ok


def test_31b_block_time_refuses_outside_working_hours(sim):
    """WRITE проходить ТУ САМУ валідацію, що й READ.

    Марина працює 10:00–16:00. Блокування 16:00–17:00 не має проходити:
    цей час і так недоступний, а запис про нього забруднив би utilization.
    Регресія: раніше block_time перевіряв лише конфлікти із записами.
    """
    before = sim.compute_utilization(2, MONDAY, MONDAY).result

    effect = sim.block_time(
        2, datetime(2026, 3, 16, 16, 0), datetime(2026, 3, 16, 17, 0), "Прибирання"
    )
    assert not effect.ok
    assert "робочими годинами" in effect.error

    assert sim.compute_utilization(2, MONDAY, MONDAY).result == before


def test_31c_block_time_refuses_on_day_off(sim):
    """У Марини четвер — вихідний."""
    effect = sim.block_time(
        2, datetime(2026, 3, 19, 11, 0), datetime(2026, 3, 19, 12, 0), "Прибирання"
    )
    assert not effect.ok


def test_32_add_service_requires_slot_multiple(sim):
    assert sim.add_service(1, "Педикюр", 60, 800.0).ok
    assert not sim.add_service(1, "Крива", 45).ok
    assert not sim.add_service(1, "   ", 60).ok


def test_33_change_duration_rejects_noop_and_unknown(sim):
    assert sim.change_duration(1, 90).ok
    assert not sim.change_duration(1, 90).ok  # уже 90 — не змінилось
    assert not sim.change_duration(999, 60).ok


# --- WorldEffect: рівність і метрика ---------------------------------


def test_34_effect_equality_ignores_formulation_not_semantics(sim):
    """Однаковий ефект = однакова мітка, незалежно від шляху отримання."""
    first = sim.find_free_slots(1, MONDAY, 60)
    second = ScheduleSimulator(build_adversarial_seed()).find_free_slots(1, MONDAY, 60)
    assert first == second

    other = sim.find_free_slots(1, TUESDAY, 60)
    assert first != other


def test_35_execution_accuracy_counts_none_as_miss(sim):
    """None = модель не видала валідного виклику: помилка, не викидання з знаменника."""
    gold = [sim.find_free_slots(1, MONDAY, 60), sim.find_free_slots(1, TUESDAY, 60)]
    assert execution_accuracy([gold[0], gold[1]], gold) == 1.0
    assert execution_accuracy([gold[0], None], gold) == 0.5
    assert execution_accuracy(
        [gold[0], WorldEffect.failure("find_free_slots", "boom")], gold
    ) == 0.5


def test_36_seed_has_window_for_long_service(sim):
    """Хоч одне вікно під 180-хв послугу має існувати.

    Без нього цілий клас реалістичних запитів («коли поставити фарбування?»)
    мав би вироджено порожній gold.
    """
    starts = [
        (specialist_id, day)
        for specialist_id in sim.state.specialists
        for day in (MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY)
        if sim.find_free_slots(specialist_id, day, 180).result
    ]
    assert starts, "у seed немає жодного вікна під довгу послугу"


def test_37_seed_stays_dense_enough_for_power(sim):
    """Щільність — інструмент потужності: розклад не має бути напівпорожнім."""
    utilizations = [
        sim.compute_utilization(specialist_id, MONDAY, FRIDAY).result
        for specialist_id in sim.state.specialists
    ]
    assert all(u >= 0.45 for u in utilizations), utilizations


def test_38_simulator_is_deterministic_across_runs():
    """Той самий seed + той самий виклик = той самий ефект. Основа відтворюваності."""
    calls = []
    for _ in range(2):
        sim = ScheduleSimulator(build_adversarial_seed())
        sim.reschedule_appointment(1, datetime(2026, 3, 16, 17, 0))
        calls.append(
            (
                sim.find_free_slots(1, MONDAY, 60),
                sim.compute_utilization(1, MONDAY, FRIDAY),
                sim.list_appointments(MONDAY, FRIDAY, specialist_id=1),
            )
        )
    assert calls[0] == calls[1]


# --- режим салону (без майстра), додано 27.09.2026 ---------------------------

def test_salon_free_slots_cover_every_specialist():
    from src.simulator import ScheduleSimulator, build_adversarial_seed
    from datetime import date

    sim = ScheduleSimulator(build_adversarial_seed())
    effect = sim.find_free_slots(None, date(2026, 3, 16), 60)
    assert effect.ok and set(effect.result) == set(sim.state.specialists)
    for sid, starts in effect.result.items():
        assert starts == sim.find_free_slots(sid, date(2026, 3, 16), 60).result


def test_salon_utilization_is_pooled_ratio():
    from src.simulator import ScheduleSimulator, build_adversarial_seed
    from datetime import date

    sim = ScheduleSimulator(build_adversarial_seed())
    d1, d2 = date(2026, 3, 16), date(2026, 3, 20)
    pooled = [sim._window_minutes(s, d1, d2) for s in sim.state.specialists]
    expected = sum(b for _, b in pooled) / sum(a for a, _ in pooled)
    assert abs(sim.compute_utilization(None, d1, d2).result - expected) < 1e-9


def test_salon_conflict_splits_free_and_busy():
    from src.simulator import ScheduleSimulator, build_adversarial_seed
    from datetime import datetime

    sim = ScheduleSimulator(build_adversarial_seed())
    start, end = datetime(2026, 3, 17, 14, 0), datetime(2026, 3, 17, 15, 0)
    result = sim.detect_conflict(None, start, end).result
    for sid in sim.state.specialists:
        single = sim.detect_conflict(sid, start, end).result["has_conflict"]
        assert (sid in result["busy"]) == single
        assert (sid in result["free_specialist_ids"]) == (not single)


def test_list_appointments_for_two_specialists():
    from src.simulator import ScheduleSimulator, build_adversarial_seed
    from datetime import date

    sim = ScheduleSimulator(build_adversarial_seed())
    d = date(2026, 3, 17)
    both = sim.list_appointments(d, d, specialist_ids=[1, 2]).result
    single = sim.list_appointments(d, d, 1).result + sim.list_appointments(d, d, 2).result
    assert sorted(r["id"] for r in both) == sorted(r["id"] for r in single)
