"""Три канонічні предикати оракула (docs/02_oracle_spec.md §3).

Портовані з Book-it (booking-validation.service.ts,
specialist-working-hours.service.ts), реалізовані заново in-memory.
Продакшн-код у наукових вимірюваннях участі не бере — захист від label leakage.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta

from .state import (
    Appointment,
    AppointmentStatus,
    DayOfWeek,
    ExceptionType,
    WorldState,
)

SLOT_MINUTES = 30


# --- P1 -----------------------------------------------------------------


def overlaps(
    a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime
) -> bool:
    """Перетин напіввідкритих інтервалів [start, end).

    Дотик встик (10:00–11:00 і 11:00–12:00) конфліктом НЕ є.
    """
    return a_start < b_end and a_end > b_start


# --- P2 -----------------------------------------------------------------


def is_active(appointment: Appointment) -> bool:
    """Активним є будь-який запис, КРІМ CANCELLED.

    Те саме правило застосовується і в перевірці конфлікту, і в генерації
    слотів. У Book-it розбіжність між цими двома місцями давала баг «слот
    показано вільним, але POST відхиляє» — тому тут воно одне.
    """
    return appointment.status != AppointmentStatus.CANCELLED


def active_appointments(
    state: WorldState, specialist_id: int | None = None
) -> list[Appointment]:
    items = [
        appt
        for appt in state.appointments.values()
        if is_active(appt)
        and (specialist_id is None or appt.specialist_id == specialist_id)
    ]
    return sorted(items, key=lambda a: (a.start_at, a.id))


def has_conflict(
    state: WorldState,
    specialist_id: int,
    start_at: datetime,
    end_at: datetime,
    exclude_appointment_id: int | None = None,
) -> list[int]:
    """Повертає відсортовані id активних записів, що перетинають інтервал."""
    hits = [
        appt.id
        for appt in active_appointments(state, specialist_id)
        if appt.id != exclude_appointment_id
        and overlaps(appt.start_at, appt.end_at, start_at, end_at)
    ]
    return sorted(hits)


# --- P3 -----------------------------------------------------------------


def day_of_week(d: date) -> DayOfWeek:
    return DayOfWeek(d.weekday())


def _combine(d: date, t: time) -> datetime:
    return datetime.combine(d, t)


def _overlaps_break(
    slot_start: time, slot_end: time, break_start: time, break_end: time
) -> bool:
    """Дзеркалить трискладову перевірку перерви з Book-it."""
    return (
        (break_start <= slot_start < break_end)
        or (break_start < slot_end <= break_end)
        or (slot_start <= break_start and slot_end >= break_end)
    )


def effective_break(
    state: WorldState, specialist_id: int, on_date: date
) -> tuple[time, time] | None:
    """Перерва дня: тижневий патерн або CUSTOM_HOURS-виняток.

    CUSTOM_HOURS трактується як ДОДАТКОВА перерва, що перекриває перерву
    тижневого патерну — портоване рішення Book-it, не наша вигадка.
    """
    exc = state.exception_for(specialist_id, on_date)
    if exc and exc.exception_type == ExceptionType.CUSTOM_HOURS:
        if exc.start_time and exc.end_time:
            return exc.start_time, exc.end_time

    wh = state.working_hours_for(specialist_id, day_of_week(on_date))
    if wh and wh.break_start_time and wh.break_end_time:
        return wh.break_start_time, wh.break_end_time
    return None


def generate_slots(
    state: WorldState, specialist_id: int, on_date: date
) -> list[time]:
    """Вільні 30-хвилинні слоти дня, у порядку зростання часу.

    Порядок перевірок значущий (docs/02_oracle_spec.md §3, P3):
    day_off/vacation → тижневий патерн → наявність годин → past → break → booked.
    """
    exc = state.exception_for(specialist_id, on_date)
    if exc and exc.exception_type in (ExceptionType.DAY_OFF, ExceptionType.VACATION):
        return []

    wh = state.working_hours_for(specialist_id, day_of_week(on_date))
    if wh is None or not wh.is_available:
        return []
    if wh.start_time is None or wh.end_time is None:
        return []

    brk = effective_break(state, specialist_id, on_date)
    day_appointments = [
        appt
        for appt in active_appointments(state, specialist_id)
        if appt.start_at.date() == on_date or appt.end_at.date() == on_date
    ]

    slots: list[time] = []
    cursor = _combine(on_date, wh.start_time)
    day_end = _combine(on_date, wh.end_time)

    while cursor < day_end:
        slot_end = cursor + timedelta(minutes=SLOT_MINUTES)

        if not state.include_past and cursor < state.frozen_now:
            cursor = slot_end
            continue

        if brk and _overlaps_break(cursor.time(), slot_end.time(), brk[0], brk[1]):
            cursor = slot_end
            continue

        booked = any(
            overlaps(appt.start_at, appt.end_at, cursor, slot_end)
            for appt in day_appointments
        )
        if not booked:
            slots.append(cursor.time())

        cursor = slot_end

    return slots


def find_free_starts(
    state: WorldState, specialist_id: int, on_date: date, duration_minutes: int
) -> list[time]:
    """Стартові часи, придатні під повну тривалість послуги.

    Час придатний, лише якщо КОЖЕН послідовний 30-хвилинний блок тривалості
    теж вільний — одне правило покриває перерви, кінець дня і конфлікти.
    """
    free = generate_slots(state, specialist_id, on_date)
    free_set = set(free)
    slots_needed = max(1, math.ceil(duration_minutes / SLOT_MINUTES))

    result: list[time] = []
    for start in free:
        base = start.hour * 60 + start.minute
        if all(
            time(
                hour=(base + i * SLOT_MINUTES) // 60,
                minute=(base + i * SLOT_MINUTES) % 60,
            )
            in free_set
            for i in range(1, slots_needed)
        ):
            result.append(start)

    return sorted(result)
