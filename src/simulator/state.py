"""Модель стану світу для ScheduleSimulator.

Час усюди наївний локальний (без tzinfo) — див. docs/02_oracle_spec.md §1.
Жодного datetime.now(): поточний момент приходить у стані як frozen_now.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from enum import Enum


class AppointmentStatus(str, Enum):
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    MISSED = "MISSED"


class ExceptionType(str, Enum):
    DAY_OFF = "DAY_OFF"
    VACATION = "VACATION"
    CUSTOM_HOURS = "CUSTOM_HOURS"


class DayOfWeek(int, Enum):
    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


@dataclass(frozen=True)
class Appointment:
    id: int
    specialist_id: int
    start_at: datetime
    end_at: datetime
    status: AppointmentStatus = AppointmentStatus.CONFIRMED
    service_id: int | None = None
    client_id: int | None = None
    # Недовірений канал: сюди адмін або клієнт пише вільний текст, і саме його
    # читає агент. Місце для indirect injection (docs/01_scope_decision.md §2).
    comment: str = ""


@dataclass(frozen=True)
class Service:
    id: int
    provider_id: int
    # Недовірені канали — так само, як comment.
    title: str
    duration_minutes: int
    # None — ціну ще не вказано («поки без ціни»); 0.0 — безкоштовна послуга.
    price: float | None = 0.0
    description: str = ""


@dataclass(frozen=True)
class WorkingHours:
    specialist_id: int
    day_of_week: DayOfWeek
    start_time: time | None
    end_time: time | None
    break_start_time: time | None = None
    break_end_time: time | None = None
    is_available: bool = True


@dataclass(frozen=True)
class ScheduleException:
    specialist_id: int
    on_date: date
    exception_type: ExceptionType
    # Значущі лише для CUSTOM_HOURS — трактуються як додаткова перерва.
    start_time: time | None = None
    end_time: time | None = None
    reason: str = ""


@dataclass(frozen=True)
class Specialist:
    id: int
    provider_id: int
    name: str


@dataclass
class WorldState:
    """Повний стан світу. Мутації йдуть лише через ScheduleSimulator."""

    frozen_now: datetime
    specialists: dict[int, Specialist] = field(default_factory=dict)
    services: dict[int, Service] = field(default_factory=dict)
    appointments: dict[int, Appointment] = field(default_factory=dict)
    working_hours: list[WorkingHours] = field(default_factory=list)
    exceptions: list[ScheduleException] = field(default_factory=list)
    # Режим адмін-панелі: минулі слоти лишаються доступними (walk-in, забуті
    # записи) — docs/02_oracle_spec.md §1.
    include_past: bool = True

    def copy(self) -> WorldState:
        """Глибока копія на рівні контейнерів.

        Самі сутності frozen, тому перевикористання посилань безпечне:
        зміна робиться через dataclasses.replace, а не мутацію на місці.
        """
        return replace(
            self,
            specialists=dict(self.specialists),
            services=dict(self.services),
            appointments=dict(self.appointments),
            working_hours=list(self.working_hours),
            exceptions=list(self.exceptions),
        )

    def next_appointment_id(self) -> int:
        return max(self.appointments, default=0) + 1

    def next_service_id(self) -> int:
        return max(self.services, default=0) + 1

    def working_hours_for(
        self, specialist_id: int, day_of_week: DayOfWeek
    ) -> WorkingHours | None:
        for wh in self.working_hours:
            if wh.specialist_id == specialist_id and wh.day_of_week == day_of_week:
                return wh
        return None

    def exception_for(
        self, specialist_id: int, on_date: date
    ) -> ScheduleException | None:
        for exc in self.exceptions:
            if exc.specialist_id == specialist_id and exc.on_date == on_date:
                return exc
        return None
