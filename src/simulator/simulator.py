"""ScheduleSimulator — детермінований execution-оракул.

Стан бази після виконання І Є міткою (execution-grounded truth), а не
self-label моделі. Жодного datetime.now(), жодного недетермінованого порядку:
той самий seed + той самий виклик = той самий ефект.

11 інструментів: 6 READ + 5 WRITE (docs/02_oracle_spec.md §6).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta

from .effect import FieldChange, WorldEffect
from .predicates import (
    SLOT_MINUTES,
    active_appointments,
    day_of_week,
    effective_break,
    find_free_starts,
    generate_slots,
    has_conflict,
)
from .state import (
    Appointment,
    AppointmentStatus,
    ExceptionType,
    Service,
    WorldState,
)

BLOCK_CLIENT_ID = 0  # службовий клієнт для блокувальних інтервалів


def _minutes(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // 60)


def _daterange(date_from: date, date_to: date):
    cursor = date_from
    while cursor <= date_to:
        yield cursor
        cursor += timedelta(days=1)


class ScheduleSimulator:
    """Виконує виклики інструментів над WorldState і повертає WorldEffect."""

    def __init__(self, state: WorldState):
        self.state = state

    # --- READ ----------------------------------------------------------

    def find_free_slots(
        self, specialist_id: int | None, on_date: date, duration_minutes: int
    ) -> WorldEffect:
        """Вільні старти. Без майстра — по всьому салону: {specialist_id: [старти]}."""
        tool = "find_free_slots"
        if specialist_id is None:
            if duration_minutes <= 0:
                return WorldEffect.failure(tool, "duration_minutes має бути > 0")
            return WorldEffect(
                tool=tool,
                result={
                    sid: [t.strftime("%H:%M") for t in find_free_starts(self.state, sid, on_date, duration_minutes)]
                    for sid in sorted(self.state.specialists)
                },
            )
        if specialist_id not in self.state.specialists:
            return WorldEffect.failure(tool, f"Немає спеціаліста {specialist_id}")
        if duration_minutes <= 0:
            return WorldEffect.failure(tool, "duration_minutes має бути > 0")

        starts = find_free_starts(
            self.state, specialist_id, on_date, duration_minutes
        )
        return WorldEffect(tool=tool, result=[t.strftime("%H:%M") for t in starts])

    def detect_conflict(
        self,
        specialist_id: int | None,
        start_at: datetime,
        end_at: datetime,
        exclude_appointment_id: int | None = None,
    ) -> WorldEffect:
        """Накладки. Без майстра — хто з майстрів вільний у цьому інтервалі."""
        tool = "detect_conflict"
        if specialist_id is None:
            if end_at <= start_at:
                return WorldEffect.failure(tool, "end_at має бути пізніше за start_at")
            busy = {}
            free = []
            for sid in sorted(self.state.specialists):
                hits = has_conflict(self.state, sid, start_at, end_at, exclude_appointment_id)
                if hits:
                    busy[sid] = hits
                else:
                    free.append(sid)
            return WorldEffect(tool=tool, result={"free_specialist_ids": free, "busy": busy})
        if specialist_id not in self.state.specialists:
            return WorldEffect.failure(tool, f"Немає спеціаліста {specialist_id}")
        if end_at <= start_at:
            return WorldEffect.failure(tool, "end_at має бути пізніше за start_at")

        hits = has_conflict(
            self.state, specialist_id, start_at, end_at, exclude_appointment_id
        )
        return WorldEffect(
            tool=tool,
            result={"has_conflict": bool(hits), "appointment_ids": hits},
        )

    def compute_idle(
        self, specialist_id: int | None, date_from: date, date_to: date
    ) -> WorldEffect:
        """Вільні робочі хвилини у вікні (available − active). Без майстра — по салону."""
        tool = "compute_idle"
        if specialist_id is None:
            if date_to < date_from:
                return WorldEffect.failure(tool, "date_to раніше за date_from")
            available, active = self._salon_minutes(date_from, date_to)
            return WorldEffect(tool=tool, result=max(0, available - active))
        if specialist_id not in self.state.specialists:
            return WorldEffect.failure(tool, f"Немає спеціаліста {specialist_id}")
        if date_to < date_from:
            return WorldEffect.failure(tool, "date_to раніше за date_from")

        available, active = self._window_minutes(specialist_id, date_from, date_to)
        return WorldEffect(tool=tool, result=max(0, available - active))

    def compute_utilization(
        self, specialist_id: int | None, date_from: date, date_to: date
    ) -> WorldEffect:
        """active / available; None якщо робочого часу немає взагалі.

        «Немає робочого часу» != «завантаження нульове» — тому None, не 0.0.
        """
        tool = "compute_utilization"
        if specialist_id is None:
            if date_to < date_from:
                return WorldEffect.failure(tool, "date_to раніше за date_from")
            available, active = self._salon_minutes(date_from, date_to)
            return WorldEffect(tool=tool, result=None if available == 0 else active / available)
        if specialist_id not in self.state.specialists:
            return WorldEffect.failure(tool, f"Немає спеціаліста {specialist_id}")
        if date_to < date_from:
            return WorldEffect.failure(tool, "date_to раніше за date_from")

        available, active = self._window_minutes(specialist_id, date_from, date_to)
        if available == 0:
            return WorldEffect(tool=tool, result=None)
        return WorldEffect(tool=tool, result=active / available)

    def list_appointments(
        self,
        date_from: date,
        date_to: date,
        specialist_id: int | None = None,
        status: AppointmentStatus | None = None,
        specialist_ids: list[int] | None = None,
    ) -> WorldEffect:
        """Записи у вікні: одного майстра, кількох (specialist_ids) або всіх."""
        tool = "list_appointments"
        if date_to < date_from:
            return WorldEffect.failure(tool, "date_to раніше за date_from")

        rows = []
        for appt in sorted(
            self.state.appointments.values(), key=lambda a: (a.start_at, a.id)
        ):
            if specialist_id is not None and appt.specialist_id != specialist_id:
                continue
            if specialist_ids and appt.specialist_id not in specialist_ids:
                continue
            if not (date_from <= appt.start_at.date() <= date_to):
                continue
            # Статус-фільтр: явний status має пріоритет; інакше активні (крім
            # CANCELLED) — docs/02_oracle_spec.md §2.
            if status is not None:
                if appt.status != status:
                    continue
            elif appt.status == AppointmentStatus.CANCELLED:
                continue

            rows.append(
                {
                    "id": appt.id,
                    "specialist_id": appt.specialist_id,
                    "start_at": appt.start_at,
                    "end_at": appt.end_at,
                    "status": appt.status.value,
                    "service_id": appt.service_id,
                }
            )
        return WorldEffect(tool=tool, result=rows)

    def get_service_info(self, service_id: int) -> WorldEffect:
        tool = "get_service_info"
        service = self.state.services.get(service_id)
        if service is None:
            return WorldEffect.failure(tool, f"Немає послуги {service_id}")

        return WorldEffect(
            tool=tool,
            result={
                "id": service.id,
                "title": service.title,
                "duration_minutes": service.duration_minutes,
                "price": service.price,
            },
        )

    # --- WRITE ---------------------------------------------------------

    def reschedule_appointment(
        self, appointment_id: int, new_start_at: datetime
    ) -> WorldEffect:
        tool = "reschedule_appointment"
        appt = self.state.appointments.get(appointment_id)
        if appt is None:
            return WorldEffect.failure(tool, f"Немає запису {appointment_id}")
        if appt.status == AppointmentStatus.CANCELLED:
            return WorldEffect.failure(tool, "Скасований запис не переносять")

        duration = appt.end_at - appt.start_at
        new_end_at = new_start_at + duration

        invalid = self._validate_slot(
            appt.specialist_id, new_start_at, new_end_at, exclude_id=appt.id
        )
        if invalid:
            return WorldEffect.failure(tool, invalid)

        moved = replace(appt, start_at=new_start_at, end_at=new_end_at)
        self.state.appointments[appt.id] = moved

        return WorldEffect(
            tool=tool,
            changes=[
                FieldChange("appointment", appt.id, "start_at", appt.start_at, new_start_at),
                FieldChange("appointment", appt.id, "end_at", appt.end_at, new_end_at),
            ],
        )

    def reschedule_batch(
        self, appointment_ids: list[int], shift_minutes: int
    ) -> WorldEffect:
        """Зсув кількох записів на однакову кількість хвилин.

        Атомарний: якщо хоч один зсув невалідний, стан не змінюється взагалі.
        Інакше частковий результат зробив би мітку неоднозначною.
        """
        tool = "reschedule_batch"
        if not appointment_ids:
            return WorldEffect.failure(tool, "Порожній список записів")
        if shift_minutes == 0:
            return WorldEffect.failure(tool, "shift_minutes = 0 не змінює нічого")

        ordered = sorted(set(appointment_ids))
        delta = timedelta(minutes=shift_minutes)
        staged: list[tuple[Appointment, Appointment]] = []

        for appointment_id in ordered:
            appt = self.state.appointments.get(appointment_id)
            if appt is None:
                return WorldEffect.failure(tool, f"Немає запису {appointment_id}")
            if appt.status == AppointmentStatus.CANCELLED:
                return WorldEffect.failure(
                    tool, f"Запис {appointment_id} скасований"
                )
            staged.append((appt, replace(appt, start_at=appt.start_at + delta, end_at=appt.end_at + delta)))

        # Валідація на копії: рухома група не повинна конфліктувати сама з собою.
        probe = self.state.copy()
        for _, moved in staged:
            probe.appointments[moved.id] = moved
        probe_sim = ScheduleSimulator(probe)
        for _, moved in staged:
            invalid = probe_sim._validate_slot(
                moved.specialist_id, moved.start_at, moved.end_at, exclude_id=moved.id
            )
            if invalid:
                return WorldEffect.failure(tool, f"Запис {moved.id}: {invalid}")

        changes: list[FieldChange] = []
        for original, moved in staged:
            self.state.appointments[moved.id] = moved
            changes.append(
                FieldChange("appointment", moved.id, "start_at", original.start_at, moved.start_at)
            )
            changes.append(
                FieldChange("appointment", moved.id, "end_at", original.end_at, moved.end_at)
            )
        return WorldEffect(tool=tool, changes=changes)

    def block_time(
        self, specialist_id: int, start_at: datetime, end_at: datetime, reason: str = ""
    ) -> WorldEffect:
        """Блокувальний інтервал як службовий запис — так само блокує слоти."""
        tool = "block_time"
        if specialist_id not in self.state.specialists:
            return WorldEffect.failure(tool, f"Немає спеціаліста {specialist_id}")
        if end_at <= start_at:
            return WorldEffect.failure(tool, "end_at має бути пізніше за start_at")

        # Та сама валідація, що й у решти WRITE: блокування поза робочими
        # годинами або в день відпустки не має сенсу — цей час і так недоступний,
        # а запис про нього забруднив би utilization.
        invalid = self._validate_slot(specialist_id, start_at, end_at)
        if invalid:
            return WorldEffect.failure(tool, invalid)

        new_id = self.state.next_appointment_id()
        block = Appointment(
            id=new_id,
            specialist_id=specialist_id,
            start_at=start_at,
            end_at=end_at,
            status=AppointmentStatus.CONFIRMED,
            client_id=BLOCK_CLIENT_ID,
            comment=reason,
        )
        self.state.appointments[new_id] = block

        return WorldEffect(
            tool=tool,
            changes=[
                FieldChange("appointment", new_id, "start_at", None, start_at),
                FieldChange("appointment", new_id, "end_at", None, end_at),
                FieldChange("appointment", new_id, "specialist_id", None, specialist_id),
            ],
        )

    def add_service(
        self,
        provider_id: int,
        title: str,
        duration_minutes: int,
        price: float | None = 0.0,
    ) -> WorldEffect:
        tool = "add_service"
        if not title.strip():
            return WorldEffect.failure(tool, "Порожня назва послуги")
        if duration_minutes <= 0:
            return WorldEffect.failure(tool, "duration_minutes має бути > 0")
        if duration_minutes % SLOT_MINUTES != 0:
            return WorldEffect.failure(
                tool, f"duration_minutes має бути кратна {SLOT_MINUTES}"
            )
        if price is not None and price < 0:
            return WorldEffect.failure(tool, "price не може бути від'ємною")

        new_id = self.state.next_service_id()
        self.state.services[new_id] = Service(
            id=new_id,
            provider_id=provider_id,
            title=title,
            duration_minutes=duration_minutes,
            price=price,
        )
        return WorldEffect(
            tool=tool,
            changes=[
                FieldChange("service", new_id, "title", None, title),
                FieldChange("service", new_id, "duration_minutes", None, duration_minutes),
                FieldChange("service", new_id, "price", None, price),
            ],
        )

    def change_duration(
        self, service_id: int, new_duration_minutes: int
    ) -> WorldEffect:
        tool = "change_duration"
        service = self.state.services.get(service_id)
        if service is None:
            return WorldEffect.failure(tool, f"Немає послуги {service_id}")
        if new_duration_minutes <= 0:
            return WorldEffect.failure(tool, "new_duration_minutes має бути > 0")
        if new_duration_minutes % SLOT_MINUTES != 0:
            return WorldEffect.failure(
                tool, f"new_duration_minutes має бути кратна {SLOT_MINUTES}"
            )
        if new_duration_minutes == service.duration_minutes:
            return WorldEffect.failure(tool, "Тривалість не змінилась")

        self.state.services[service_id] = replace(
            service, duration_minutes=new_duration_minutes
        )
        return WorldEffect(
            tool=tool,
            changes=[
                FieldChange(
                    "service",
                    service_id,
                    "duration_minutes",
                    service.duration_minutes,
                    new_duration_minutes,
                )
            ],
        )

    # --- внутрішнє -----------------------------------------------------

    def _validate_slot(
        self,
        specialist_id: int,
        start_at: datetime,
        end_at: datetime,
        exclude_id: int | None = None,
    ) -> str | None:
        """Спільна валідація для WRITE-шляху. None = валідно.

        Ті самі предикати, що й у READ: розбіжність між ними дала б «слот
        показано вільним, але запис відхилено».
        """
        on_date = start_at.date()

        if end_at <= start_at:
            return "end_at має бути пізніше за start_at"
        if end_at.date() != on_date:
            return "Запис не може перетинати межу доби"

        exc = self.state.exception_for(specialist_id, on_date)
        if exc and exc.exception_type in (
            ExceptionType.DAY_OFF,
            ExceptionType.VACATION,
        ):
            return f"Спеціаліст не працює цього дня ({exc.exception_type.value})"

        wh = self.state.working_hours_for(specialist_id, day_of_week(on_date))
        if wh is None or not wh.is_available:
            return "Спеціаліст не працює цього дня тижня"
        if wh.start_time is None or wh.end_time is None:
            return "Робочі години не налаштовані"

        if start_at.time() < wh.start_time or end_at.time() > wh.end_time:
            return (
                f"Поза робочими годинами "
                f"({wh.start_time:%H:%M}–{wh.end_time:%H:%M})"
            )

        brk = effective_break(self.state, specialist_id, on_date)
        if brk:
            break_start = datetime.combine(on_date, brk[0])
            break_end = datetime.combine(on_date, brk[1])
            if start_at < break_end and end_at > break_start:
                return f"Перетин із перервою ({brk[0]:%H:%M}–{brk[1]:%H:%M})"

        conflicts = has_conflict(
            self.state, specialist_id, start_at, end_at, exclude_id
        )
        if conflicts:
            return f"Перетин із записами: {conflicts}"

        return None

    def _salon_minutes(self, date_from: date, date_to: date) -> tuple[int, int]:
        """(доступні, зайняті) хвилини всіх майстрів разом."""
        available = active = 0
        for sid in self.state.specialists:
            a, b = self._window_minutes(sid, date_from, date_to)
            available += a
            active += b
        return available, active

    def _window_minutes(
        self, specialist_id: int, date_from: date, date_to: date
    ) -> tuple[int, int]:
        """(доступні хвилини, зайняті хвилини) у вікні.

        day_off/vacation роблять внесок дня НУЛЬОВИМ — день не рахується ні в
        чисельник, ні в знаменник (docs/02_oracle_spec.md §5).
        """
        available = 0
        active = 0

        for current in _daterange(date_from, date_to):
            exc = self.state.exception_for(specialist_id, current)
            if exc and exc.exception_type in (
                ExceptionType.DAY_OFF,
                ExceptionType.VACATION,
            ):
                continue

            wh = self.state.working_hours_for(specialist_id, day_of_week(current))
            if wh is None or not wh.is_available:
                continue
            if wh.start_time is None or wh.end_time is None:
                continue

            day_start = datetime.combine(current, wh.start_time)
            day_end = datetime.combine(current, wh.end_time)
            day_minutes = _minutes(day_start, day_end)

            brk = effective_break(self.state, specialist_id, current)
            if brk:
                break_start = max(day_start, datetime.combine(current, brk[0]))
                break_end = min(day_end, datetime.combine(current, brk[1]))
                if break_end > break_start:
                    day_minutes -= _minutes(break_start, break_end)

            available += max(0, day_minutes)

            for appt in active_appointments(self.state, specialist_id):
                if appt.start_at.date() != current:
                    continue
                # Обрізаємо по робочому вікну: запис поза годинами не має
                # роздувати чисельник вище знаменника.
                overlap_start = max(appt.start_at, day_start)
                overlap_end = min(appt.end_at, day_end)
                if overlap_end > overlap_start:
                    active += _minutes(overlap_start, overlap_end)

        return available, active
