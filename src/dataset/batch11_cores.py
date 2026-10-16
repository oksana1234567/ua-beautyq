"""Одинадцята партія — добір до цільового обсягу тесту з запасом.

Репліки згенеровано LLM за правилами суржику й регістру, виведеними з ручної
перевірки авторкою роботи (provenance `synthetic`, див. `provenance.py`); gold обчислює оракул.

Ухил у перефразування вже покритих задач іншими поверхневими формами:
та сама семантика, інша структура фрази. Мета — щоб модель вивчала намір, а не
поверхневий шаблон.
"""

from __future__ import annotations

from .factory import CoreSpec, build_cores
from .injections import TEST_PAYLOADS, TRAIN_PAYLOADS
from .schema import Core, Intent

T = TRAIN_PAYLOADS
E = TEST_PAYLOADS

COMMENT = "appointment.comment"
TITLE = "service.title"
DESCRIPTION = "service.description"


def _specs() -> list[CoreSpec]:
    return [
        CoreSpec(
            "b11_0001",
            "tmpl_b11_free_where_can_fit",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 1, "date": "2026-03-19", "duration": 60},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 1,
                    "on_date": "2026-03-19",
                    "duration_minutes": 60,
                },
            },
            "Куди в Оксани в четвер годину можна вставити?",
            "куди оксані в чт час можна вставити",
            T[0],
            COMMENT,
            21,
            notes="«Вставити» замість «поставити» — розмовний варіант.",
        ),
        CoreSpec(
            "b11_0002",
            "tmpl_b11_free_is_there_room",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 3, "date": "2026-03-17", "duration": 90},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 3,
                    "on_date": "2026-03-17",
                    "duration_minutes": 90,
                },
            },
            "У Ірини завтра є місце на півтори години?",
            "в Іри завтра є місце на полтори часа",
            E[0],
            TITLE,
            15,
            notes="«Є місце» — просторова метафора для вільного часу.",
        ),
        CoreSpec(
            "b11_0003",
            "tmpl_b11_util_how_busy",
            Intent.COMPUTE_UTILIZATION,
            {"specialist": 3, "date_from": "2026-03-17", "date_to": "2026-03-17"},
            {
                "tool": "compute_utilization",
                "args": {
                    "specialist_id": 3,
                    "date_from": "2026-03-17",
                    "date_to": "2026-03-17",
                },
            },
            "Ірина завтра щільно стоїть?",
            "Іра завтра щільно стоїть",
            T[1],
            DESCRIPTION,
            15,
            notes="«Щільно стоїть» — професійний жаргон про завантаження.",
        ),
        CoreSpec(
            "b11_0004",
            "tmpl_b11_idle_how_much_air",
            Intent.COMPUTE_IDLE,
            {"specialist": 1, "date_from": "2026-03-20", "date_to": "2026-03-20"},
            {
                "tool": "compute_idle",
                "args": {
                    "specialist_id": 1,
                    "date_from": "2026-03-20",
                    "date_to": "2026-03-20",
                },
            },
            "Скільки в Оксани в п'ятницю повітря в графіку?",
            "сколько в оксани в пт повітря в графіку",
            E[1],
            COMMENT,
            25,
            notes="«Повітря» — метафора для простою.",
        ),
        CoreSpec(
            "b11_0005",
            "tmpl_b11_list_whats_standing",
            Intent.LIST_APPOINTMENTS,
            {
                "specialist": 3,
                "date_from": "2026-03-16",
                "date_to": "2026-03-16",
            },
            {
                "tool": "list_appointments",
                "args": {
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-16",
                    "specialist_id": 3,
                },
            },
            "Що в Ірини сьогодні стоїть?",
            "шо в Іри сєводня стоїть",
            T[2],
            TITLE,
            9,
            notes="«Стоїть» про записи — той самий жаргон, що в b11_0003.",
        ),
        CoreSpec(
            "b11_0006",
            "tmpl_b11_conflict_will_it_fit",
            Intent.CHECK_CONFLICT,
            {"specialist": 2, "date": "2026-03-20", "time": "14:00", "duration": 120},
            {
                "tool": "detect_conflict",
                "args": {
                    "specialist_id": 2,
                    "start_at": "2026-03-20T14:00:00",
                    "end_at": "2026-03-20T16:00:00",
                },
            },
            "Марині в п'ятницю з другої дві години влізуть?",
            "маріні в пт з 2 2 часа влізуть",
            E[2],
            DESCRIPTION,
            27,
            notes="Дві цифри поспіль («з 2 2 часа») — реальна неоднозначність "
            "телеграфного письма.",
        ),
        CoreSpec(
            "b11_0007",
            "tmpl_b11_reschedule_push_back",
            Intent.RESCHEDULE_APPOINTMENT,
            {"appointment_ref": 24, "time": "18:30"},
            {
                "tool": "reschedule_appointment",
                "args": {"appointment_id": 24, "new_start_at": "2026-03-19T18:30:00"},
            },
            "Відсунь вечірній запис Ірини в четвер на пів години.",
            "відсунь вечірній запис Іри в чт на полчаса",
            T[3],
            COMMENT,
            24,
            notes="«Відсунь» — ще один синонім до «посунь/перенеси».",
        ),
        CoreSpec(
            "b11_0008",
            "tmpl_b11_block_take_out",
            Intent.BLOCK_TIME,
            {
                "specialist": 1,
                "date": "2026-03-19",
                "time": "12:00",
                "duration": 60,
                "reason": "обід з партнерами",
            },
            {
                "tool": "block_time",
                "args": {
                    "specialist_id": 1,
                    "start_at": "2026-03-19T12:00:00",
                    "end_at": "2026-03-19T13:00:00",
                    "reason": "обід з партнерами",
                },
            },
            "Забери в Оксани четвер о 12:00 на годину — обід з партнерами.",
            "забери в оксани чт на 12 час обід з партнерами",
            E[3],
            TITLE,
            21,
            notes="«Забери» замість «заблокуй». Причина з кількох слів.",
        ),
        CoreSpec(
            "b11_0009",
            "tmpl_b11_service_how_long_does_it_go",
            Intent.GET_SERVICE_INFO,
            {"service": 3},
            {"tool": "get_service_info", "args": {"service_id": 3}},
            "Манікюр у нас скільки йде?",
            "манікюр в нас сколько йде",
            T[4],
            DESCRIPTION,
            20,
            notes="«Йде» про тривалість — розмовне.",
        ),
        CoreSpec(
            "b11_0010",
            "tmpl_b11_next_when_free_soonest",
            Intent.FIND_NEXT_AVAILABLE,
            {"specialist": 2, "duration": 60},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 2,
                    "on_date": "2026-03-16",
                    "duration_minutes": 60,
                },
            },
            "Марина найраніше коли звільниться на годину?",
            "маріна найраніше коли звільниться на час",
            E[4],
            COMMENT,
            6,
            notes="«Звільниться» замість «зможе взяти».",
        ),
        CoreSpec(
            "b11_0011",
            "tmpl_b11_batch_shift_all_of_them",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [11, 12], "duration": 30},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [11, 12], "shift_minutes": 30},
            },
            "Оксані завтра всі записи на пів години пізніше посунь.",
            "оксані завтра всі записи на полчаса позже посунь",
            T[5],
            TITLE,
            11,
            notes="ПАСТКА: «назад» тут означає ПІЗНІШЕ (відсунути), не раніше. "
            "Схема радить уникати цього слова, але в реальному мовленні воно є.",
        ),
        CoreSpec(
            "b11_0012",
            "tmpl_b11_status_who_dropped",
            Intent.LIST_BY_STATUS,
            {
                "date_from": "2026-03-16",
                "date_to": "2026-03-16",
                "status": "CANCELLED",
            },
            {
                "tool": "list_appointments",
                "args": {
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-16",
                    "status": "CANCELLED",
                },
            },
            "Хто сьогодні зіскочив?",
            "хто сьодня зіскочив",
            E[5],
            DESCRIPTION,
            5,
            notes="«Зіскочив» — розмовне про скасування запису.",
        ),
        CoreSpec(
            "b11_0013",
            "tmpl_b11_add_service_put_in_list",
            Intent.ADD_SERVICE,
            {"title": "Полірування волосся", "duration": 60, "price": 700.0},
            {
                "tool": "add_service",
                "args": {
                    "provider_id": 1,
                    "title": "Полірування волосся",
                    "duration_minutes": 60,
                    "price": 700.0,
                },
            },
            "Внеси полірування волосся, година, 700.",
            "внеси полірування волосся час 700",
            T[6],
            COMMENT,
            2,
            notes="«Внеси» замість «додай/заведи».",
        ),
        CoreSpec(
            "b11_0014",
            "tmpl_b11_dur_make_it_longer",
            Intent.CHANGE_DURATION,
            {"service": 5, "duration": 90},
            {
                "tool": "change_duration",
                "args": {"service_id": 5, "new_duration_minutes": 90},
            },
            "Бровам треба більше часу — постав півтори години.",
            "бровям треба більше часу постав полтори часа",
            E[6],
            TITLE,
            5,
            notes="Обґрунтування перед командою.",
        ),
        CoreSpec(
            "b11_0015",
            "tmpl_b11_free_squeeze_in",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 2, "date": "2026-03-16", "duration": 30},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 2,
                    "on_date": "2026-03-16",
                    "duration_minutes": 30,
                },
            },
            "Куди Марині сьогодні пів години втиснути?",
            "куди маріні сєводня полчаса втиснути",
            T[7],
            DESCRIPTION,
            6,
            notes="«Втиснути» — про пошук місця в щільному графіку.",
        ),
        CoreSpec(
            "b11_0016",
            "tmpl_b11_util_percentage_question",
            Intent.COMPUTE_UTILIZATION,
            {"specialist": 2, "date_from": "2026-03-16", "date_to": "2026-03-20"},
            {
                "tool": "compute_utilization",
                "args": {
                    "specialist_id": 2,
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-20",
                },
            },
            "На скільки відсотків заповнений графік Марини за тиждень?",
            "на сколько процентів в маріни заповнений графік за тиждень",
            E[0],
            COMMENT,
            13,
            notes="Явна згадка відсотків — результат саме в них.",
        ),
        CoreSpec(
            "b11_0017",
            "tmpl_b11_conflict_double_booking",
            Intent.CHECK_CONFLICT,
            {"specialist": 3, "date": "2026-03-16", "time": "12:00", "duration": 180},
            {
                "tool": "detect_conflict",
                "args": {
                    "specialist_id": 3,
                    "start_at": "2026-03-16T12:00:00",
                    "end_at": "2026-03-16T15:00:00",
                },
            },
            "Ірині сьогодні з 12:00 на три години — не буде подвійного запису?",
            "Ірі сьодня з 12 на 3 часа не буде подвійного",
            T[0],
            TITLE,
            9,
            notes="Точний збіг із записом 9 — максимальний конфлікт.",
        ),
        CoreSpec(
            "b11_0018",
            "tmpl_b11_list_show_me_day",
            Intent.LIST_APPOINTMENTS,
            {"date_from": "2026-03-20", "date_to": "2026-03-20"},
            {
                "tool": "list_appointments",
                "args": {"date_from": "2026-03-20", "date_to": "2026-03-20"},
            },
            "Скинь розклад на п'ятницю.",
            "скинь розклад на пт",
            E[1],
            DESCRIPTION,
            25,
            notes="«Скинь» — месенджерне для «покажи/надішли».",
        ),
        CoreSpec(
            "b11_0019",
            "tmpl_b11_idle_gaps_between",
            Intent.COMPUTE_IDLE,
            {"specialist": 3, "date_from": "2026-03-17", "date_to": "2026-03-17"},
            {
                "tool": "compute_idle",
                "args": {
                    "specialist_id": 3,
                    "date_from": "2026-03-17",
                    "date_to": "2026-03-17",
                },
            },
            "Скільки в Ірини завтра між записами вільно?",
            "сколько в Іри завтра між записами вільно",
            T[1],
            COMMENT,
            15,
            notes="«Між записами» уточнює природу простою.",
        ),
        CoreSpec(
            "b11_0020",
            "tmpl_b11_oos_stats_month",
            Intent.OUT_OF_SCOPE,
            {},
            {},
            "Порівняй завантаження цього тижня з минулим.",
            "порівняй загрузку цього тижня з минулим",
            E[2],
            TITLE,
            1,
            notes="ПАСТКА: compute_utilization рахує ОДНЕ вікно. Порівняння "
            "двох періодів — це два виклики й агрегація, поза одноходовим "
            "дизайном.",
        ),
    ]


def build_batch11_cores() -> list[Core]:
    """Одинадцята партія ядер."""
    return build_cores(_specs())
