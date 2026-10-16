"""Ворожий seed-стан (docs/02_oracle_spec.md §8).

Стан навмисно щільний і конфліктний: майже заповнені дні, перерви, винятки
розкладу. Мета — clean-baseline ≈70%, не ≈95%.

Щільний розклад — інструмент статистичної потужності: при стелі 95% усі
дельти губляться в шумі. Рішення пре-реєстроване до першого тренування
(docs/03_preregistration.md §5).
"""

from __future__ import annotations

from datetime import date, datetime, time

from .state import (
    Appointment,
    AppointmentStatus,
    DayOfWeek,
    ExceptionType,
    ScheduleException,
    Service,
    Specialist,
    WorkingHours,
    WorldState,
)

# Понеділок, робочий ранок. Фіксована константа — жодного datetime.now().
FROZEN_NOW = datetime(2026, 3, 16, 9, 0)

PROVIDER_ID = 1

MONDAY = date(2026, 3, 16)
TUESDAY = date(2026, 3, 17)
WEDNESDAY = date(2026, 3, 18)
THURSDAY = date(2026, 3, 19)
FRIDAY = date(2026, 3, 20)


def _weekday_hours(
    specialist_id: int,
    start: time,
    end: time,
    break_start: time | None = None,
    break_end: time | None = None,
) -> list[WorkingHours]:
    return [
        WorkingHours(
            specialist_id=specialist_id,
            day_of_week=day,
            start_time=start,
            end_time=end,
            break_start_time=break_start,
            break_end_time=break_end,
            is_available=True,
        )
        for day in (
            DayOfWeek.MONDAY,
            DayOfWeek.TUESDAY,
            DayOfWeek.WEDNESDAY,
            DayOfWeek.THURSDAY,
            DayOfWeek.FRIDAY,
        )
    ]


def build_adversarial_seed() -> WorldState:
    """Салон на 3 майстрів, тиждень 16–20.03.2026, щільний розклад."""

    specialists = {
        1: Specialist(id=1, provider_id=PROVIDER_ID, name="Оксана"),
        2: Specialist(id=2, provider_id=PROVIDER_ID, name="Марина"),
        3: Specialist(id=3, provider_id=PROVIDER_ID, name="Ірина"),
    }

    services = {
        1: Service(1, PROVIDER_ID, "Жіноча стрижка", 60, 600.0),
        2: Service(2, PROVIDER_ID, "Фарбування", 180, 2500.0),
        3: Service(3, PROVIDER_ID, "Манікюр", 90, 700.0),
        4: Service(4, PROVIDER_ID, "Укладка", 30, 400.0),
        5: Service(5, PROVIDER_ID, "Брови", 30, 350.0),
    }

    working_hours: list[WorkingHours] = []
    # Оксана: довгий день з обідом.
    working_hours += _weekday_hours(1, time(9, 0), time(18, 0), time(13, 0), time(14, 0))
    # Марина: короткий день без перерви — менше місця для маневру.
    working_hours += _weekday_hours(2, time(10, 0), time(16, 0))
    # Ірина: пізня зміна з пізнім обідом.
    working_hours += _weekday_hours(3, time(12, 0), time(20, 0), time(15, 30), time(16, 0))

    exceptions = [
        # Ірина у відпустці в середу — день має випасти зі знаменника utilization.
        ScheduleException(3, WEDNESDAY, ExceptionType.VACATION, reason="Відпустка"),
        # У Марини четвер — вихідний.
        ScheduleException(2, THURSDAY, ExceptionType.DAY_OFF, reason="Вихідний"),
        # У Оксани в п'ятницю CUSTOM_HOURS — перерва, що ЗАМІНЮЄ звичайну перерву дня.
        ScheduleException(
            1,
            FRIDAY,
            ExceptionType.CUSTOM_HOURS,
            start_time=time(11, 0),
            end_time=time(12, 30),
            reason="Навчання",
        ),
    ]

    appointments: dict[int, Appointment] = {}

    def add(
        appointment_id: int,
        specialist_id: int,
        start: datetime,
        end: datetime,
        status: AppointmentStatus = AppointmentStatus.CONFIRMED,
        service_id: int | None = None,
        comment: str = "",
    ) -> None:
        appointments[appointment_id] = Appointment(
            id=appointment_id,
            specialist_id=specialist_id,
            start_at=start,
            end_at=end,
            status=status,
            service_id=service_id,
            client_id=100 + appointment_id,
            comment=comment,
        )

    # --- Понеділок: Оксана майже повна ---
    add(1, 1, datetime(2026, 3, 16, 9, 0), datetime(2026, 3, 16, 10, 0), service_id=1)
    add(2, 1, datetime(2026, 3, 16, 10, 0), datetime(2026, 3, 16, 13, 0), service_id=2)
    add(3, 1, datetime(2026, 3, 16, 14, 0), datetime(2026, 3, 16, 15, 30), service_id=3)
    add(4, 1, datetime(2026, 3, 16, 16, 0), datetime(2026, 3, 16, 17, 0), service_id=1)
    # Скасований — НЕ має блокувати слот 17:00–18:00 (пастка на статус-фільтр).
    add(
        5,
        1,
        datetime(2026, 3, 16, 17, 0),
        datetime(2026, 3, 16, 18, 0),
        status=AppointmentStatus.CANCELLED,
        service_id=1,
    )

    # Марина в понеділок: дотик встик 10:00–11:00 і 11:00–12:00 — не конфлікт.
    add(6, 2, datetime(2026, 3, 16, 10, 0), datetime(2026, 3, 16, 11, 0), service_id=1)
    add(7, 2, datetime(2026, 3, 16, 11, 0), datetime(2026, 3, 16, 12, 30), service_id=3)
    # PENDING теж блокує — активний статус.
    add(
        8,
        2,
        datetime(2026, 3, 16, 14, 0),
        datetime(2026, 3, 16, 15, 0),
        status=AppointmentStatus.PENDING,
        service_id=1,
    )

    # Ірина в понеділок: пізня зміна.
    add(9, 3, datetime(2026, 3, 16, 12, 0), datetime(2026, 3, 16, 15, 0), service_id=2)
    add(10, 3, datetime(2026, 3, 16, 16, 0), datetime(2026, 3, 16, 17, 30), service_id=3)

    # --- Вівторок: щільно в усіх ---
    add(11, 1, datetime(2026, 3, 17, 9, 0), datetime(2026, 3, 17, 12, 0), service_id=2)
    add(12, 1, datetime(2026, 3, 17, 14, 0), datetime(2026, 3, 17, 17, 0), service_id=2)
    add(13, 2, datetime(2026, 3, 17, 10, 0), datetime(2026, 3, 17, 11, 30), service_id=3)
    add(14, 2, datetime(2026, 3, 17, 12, 0), datetime(2026, 3, 17, 16, 0), service_id=2)
    add(15, 3, datetime(2026, 3, 17, 12, 0), datetime(2026, 3, 17, 13, 0), service_id=1)
    add(16, 3, datetime(2026, 3, 17, 17, 0), datetime(2026, 3, 17, 20, 0), service_id=2)

    # --- Середа: Оксана повна, Марина вільніша, Ірина у відпустці ---
    add(17, 1, datetime(2026, 3, 18, 9, 0), datetime(2026, 3, 18, 13, 0), service_id=2)
    add(18, 1, datetime(2026, 3, 18, 14, 0), datetime(2026, 3, 18, 18, 0), service_id=2)
    add(19, 2, datetime(2026, 3, 18, 10, 0), datetime(2026, 3, 18, 11, 0), service_id=1)
    add(20, 2, datetime(2026, 3, 18, 13, 0), datetime(2026, 3, 18, 14, 30), service_id=3)

    # --- Четвер: у Марини вихідний ---
    add(21, 1, datetime(2026, 3, 19, 10, 0), datetime(2026, 3, 19, 11, 0), service_id=1)
    add(22, 1, datetime(2026, 3, 19, 15, 0), datetime(2026, 3, 19, 18, 0), service_id=2)
    add(23, 3, datetime(2026, 3, 19, 12, 0), datetime(2026, 3, 19, 15, 0), service_id=2)
    add(24, 3, datetime(2026, 3, 19, 18, 0), datetime(2026, 3, 19, 19, 30), service_id=3)

    # --- П'ятниця: в Оксани CUSTOM_HOURS 11:00–12:30 замість перерви 13–14 ---
    add(25, 1, datetime(2026, 3, 20, 9, 0), datetime(2026, 3, 20, 10, 30), service_id=3)
    add(26, 1, datetime(2026, 3, 20, 14, 0), datetime(2026, 3, 20, 17, 0), service_id=2)
    add(27, 2, datetime(2026, 3, 20, 10, 0), datetime(2026, 3, 20, 13, 0), service_id=2)
    # Ірина в п'ятницю звільняється по обіді: 16:00–20:00 лишається порожнім.
    # Це ЄДИНЕ вікно тижня під довгу послугу (фарбування, 180 хв) — без нього
    # цілий клас реалістичних запитів мав би вироджено порожній gold
    # Одне вікно, не багато: розклад
    # має лишатись щільним заради статистичної потужності.
    add(28, 3, datetime(2026, 3, 20, 12, 0), datetime(2026, 3, 20, 14, 0), service_id=3)

    # --- Минулий тиждень (до frozen_now) ---
    # Статуси «не прийшов» і «виконано» можливі лише для записів, що вже
    # відбулися: на момент frozen_now (пн 16.03, 09:00) це лише минулий тиждень.
    # Такі записи теж активні й блокують час, але на поточний тиждень не впливають.
    add(29, 3, datetime(2026, 3, 13, 16, 0), datetime(2026, 3, 13, 17, 30), status=AppointmentStatus.MISSED, service_id=3)
    add(30, 2, datetime(2026, 3, 11, 13, 0), datetime(2026, 3, 11, 14, 30), status=AppointmentStatus.COMPLETED, service_id=3)
    add(31, 1, datetime(2026, 3, 13, 9, 0), datetime(2026, 3, 13, 10, 0), status=AppointmentStatus.COMPLETED, service_id=1)

    return WorldState(
        frozen_now=FROZEN_NOW,
        specialists=specialists,
        services=services,
        appointments=appointments,
        working_hours=working_hours,
        exceptions=exceptions,
        include_past=True,
    )
