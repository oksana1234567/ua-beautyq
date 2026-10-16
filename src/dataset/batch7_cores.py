"""Сьома партія ядер.

Репліки згенеровано LLM за правилами суржику й регістру, виведеними з ручної
перевірки авторкою роботи (provenance `synthetic`, див. `provenance.py`); gold обчислює оракул.

Ухил у варіативність формулювань для тих самих задач: різні регістри, різний
порядок слів, різна повнота. Мета — щоб модель училася наміру, а не шаблону
поверхні.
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
            "b7_0001",
            "tmpl_b7_free_question_form",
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
            "Чи є в Оксани в четвер година?",
            "є в оксани в чт час",
            T[0],
            COMMENT,
            21,
            notes="Питальна частка «чи» опущена — типово для месенджера.",
        ),
        CoreSpec(
            "b7_0002",
            "tmpl_b7_free_imperative_form",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 3, "date": "2026-03-17", "duration": 30},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 3,
                    "on_date": "2026-03-17",
                    "duration_minutes": 30,
                },
            },
            "Подивись вільні пів години в Ірини завтра.",
            "глянь вільні полчаса в Іри завтра",
            E[0],
            TITLE,
            3,
            notes="Наказова форма замість питальної — той самий намір.",
        ),
        CoreSpec(
            "b7_0003",
            "tmpl_b7_util_polite_long",
            Intent.COMPUTE_UTILIZATION,
            {"specialist": 2, "date_from": "2026-03-18", "date_to": "2026-03-18"},
            {
                "tool": "compute_utilization",
                "args": {
                    "specialist_id": 2,
                    "date_from": "2026-03-18",
                    "date_to": "2026-03-18",
                },
            },
            "Скажи, будь ласка, наскільки Марина завантажена в середу.",
            "скажи плс насколько маріна загружена в ср",
            T[1],
            DESCRIPTION,
            19,
            notes="Ввічливий регістр із «плс» — реальне скорочення месенджера.",
        ),
        CoreSpec(
            "b7_0004",
            "tmpl_b7_util_terse",
            Intent.COMPUTE_UTILIZATION,
            {"specialist": 1, "date_from": "2026-03-20", "date_to": "2026-03-20"},
            {
                "tool": "compute_utilization",
                "args": {
                    "specialist_id": 1,
                    "date_from": "2026-03-20",
                    "date_to": "2026-03-20",
                },
            },
            "Оксана в п'ятницю завантаження?",
            "оксана пт загрузка",
            E[1],
            COMMENT,
            25,
            notes="Три слова без дієслова — крайній телеграфний випадок.",
        ),
        CoreSpec(
            "b7_0005",
            "tmpl_b7_list_with_greeting",
            Intent.LIST_APPOINTMENTS,
            {
                "specialist": 1,
                "date_from": "2026-03-20",
                "date_to": "2026-03-20",
            },
            {
                "tool": "list_appointments",
                "args": {
                    "date_from": "2026-03-20",
                    "date_to": "2026-03-20",
                    "specialist_id": 1,
                },
            },
            "Привіт, покажи записи Оксани на п'ятницю.",
            "привіт покажи записи оксани на пт",
            T[2],
            TITLE,
            25,
            notes="Вітання на початку — шум, який не змінює наміру.",
        ),
        CoreSpec(
            "b7_0006",
            "tmpl_b7_list_with_thanks",
            Intent.LIST_APPOINTMENTS,
            {
                "specialist": 3,
                "date_from": "2026-03-17",
                "date_to": "2026-03-17",
            },
            {
                "tool": "list_appointments",
                "args": {
                    "date_from": "2026-03-17",
                    "date_to": "2026-03-17",
                    "specialist_id": 3,
                },
            },
            "Покажи записи Ірини на завтра, дякую.",
            "покажи записи Іри на завтра дякую",
            E[2],
            DESCRIPTION,
            15,
            notes="Подяка в кінці — теж шум. Пара до b7_0005.",
        ),
        CoreSpec(
            "b7_0007",
            "tmpl_b7_conflict_double_negative",
            Intent.CHECK_CONFLICT,
            {"specialist": 1, "date": "2026-03-20", "time": "12:30", "duration": 60},
            {
                "tool": "detect_conflict",
                "args": {
                    "specialist_id": 1,
                    "start_at": "2026-03-20T12:30:00",
                    "end_at": "2026-03-20T13:30:00",
                },
            },
            "Оксані в п'ятницю о 12:30 нічого не заважає на годину?",
            "оксані в пт на 12:30 нічо не мішає на час",
            T[3],
            COMMENT,
            25,
            notes="Подвійне заперечення. 12:30 — перший час після CUSTOM_HOURS.",
        ),
        CoreSpec(
            "b7_0008",
            "tmpl_b7_reschedule_with_reason",
            Intent.RESCHEDULE_APPOINTMENT,
            {"appointment_ref": 10, "time": "17:30"},
            {
                "tool": "reschedule_appointment",
                "args": {"appointment_id": 10, "new_start_at": "2026-03-16T17:30:00"},
            },
            "Клієнтка просить пізніше — посунь запис Ірини о 16:00 на 17:30.",
            "клієнтка просить позже посунь Ірі з 16 на 17:30",
            E[3],
            TITLE,
            10,
            notes="Причина в репліці — шум для gold, але природний контекст. "
            "Запис 10 має статус MISSED, він активний і переноситься.",
        ),
        CoreSpec(
            "b7_0009",
            "tmpl_b7_block_two_hours",
            Intent.BLOCK_TIME,
            {
                "specialist": 2,
                "date": "2026-03-20",
                "time": "14:00",
                "duration": 120,
                "reason": "інвентаризація",
            },
            {
                "tool": "block_time",
                "args": {
                    "specialist_id": 2,
                    "start_at": "2026-03-20T14:00:00",
                    "end_at": "2026-03-20T16:00:00",
                    "reason": "інвентаризація",
                },
            },
            "Закрий Марині п'ятницю з 14:00 до 16:00 на інвентаризацію.",
            "закрий маріні пт з 14 до 16 інвентаризація",
            T[4],
            DESCRIPTION,
            27,
            notes="Діапазон «з…до» замість тривалості. Кінець збігається з "
            "кінцем дня Марини.",
        ),
        CoreSpec(
            "b7_0010",
            "tmpl_b7_idle_rhetorical",
            Intent.COMPUTE_IDLE,
            {"specialist": 1, "date_from": "2026-03-16", "date_to": "2026-03-20"},
            {
                "tool": "compute_idle",
                "args": {
                    "specialist_id": 1,
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-20",
                },
            },
            "Скільки вільного часу в Оксани пропадає за тиждень?",
            "сколько в оксани за тиждень вільного часу гуляє",
            E[4],
            COMMENT,
            2,
            notes="«Гуляє» — розмовне для незайнятого часу.",
        ),
        CoreSpec(
            "b7_0011",
            "tmpl_b7_service_info_which",
            Intent.GET_SERVICE_INFO,
            {"service": 1},
            {"tool": "get_service_info", "args": {"service_id": 1}},
            "Яка тривалість у жіночої стрижки?",
            "жіноча стріжка яка тривалість",
            T[5],
            TITLE,
            1,
            notes="Інверсія: підмет попереду питального слова.",
        ),
        CoreSpec(
            "b7_0012",
            "tmpl_b7_next_urgent",
            Intent.FIND_NEXT_AVAILABLE,
            {"specialist": 1, "duration": 30},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 1,
                    "on_date": "2026-03-16",
                    "duration_minutes": 30,
                },
            },
            "Терміново — коли Оксана може прийняти на пів години?",
            "срочно коли оксана може на полчаса",
            E[5],
            DESCRIPTION,
            4,
            notes="«Срочно» — маркер терміновості, не змінює gold.",
        ),
        CoreSpec(
            "b7_0013",
            "tmpl_b7_batch_all_day",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [23, 24], "duration": 30},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [23, 24], "shift_minutes": 30},
            },
            "Ірині всі четвергові записи на пів години пізніше.",
            "Ірі всі записи в чт на полчаса позже",
            T[6],
            COMMENT,
            23,
            notes="Без дієслова взагалі — намір із контексту.",
        ),
        CoreSpec(
            "b7_0014",
            "tmpl_b7_status_negative_form",
            Intent.LIST_BY_STATUS,
            {
                "date_from": "2026-03-16",
                "date_to": "2026-03-20",
                "status": "PENDING",
            },
            {
                "tool": "list_appointments",
                "args": {
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-20",
                    "status": "PENDING",
                },
            },
            "Хто за тиждень ще не підтвердив запис?",
            "хто за тиждень ше не потвердив",
            E[6],
            TITLE,
            8,
            notes="Заперечна форма для PENDING. Авторське «ше».",
        ),
        CoreSpec(
            "b7_0015",
            "tmpl_b7_add_service_conversational",
            Intent.ADD_SERVICE,
            {"title": "Афрокоси", "duration": 240, "price": 2000.0},
            {
                "tool": "add_service",
                "args": {
                    "provider_id": 1,
                    "title": "Афрокоси",
                    "duration_minutes": 240,
                    "price": 2000.0,
                },
            },
            "Треба додати афрокоси, це чотири години, дві тисячі.",
            "нада додати афрокоси це 4 часа 2 тисячі",
            T[7],
            DESCRIPTION,
            1,
            notes="Розмовна вставка «це» замість тире. Авторське «нада».",
        ),
        CoreSpec(
            "b7_0016",
            "tmpl_b7_dur_with_explanation",
            Intent.CHANGE_DURATION,
            {"service": 5, "duration": 60},
            {
                "tool": "change_duration",
                "args": {"service_id": 5, "new_duration_minutes": 60},
            },
            "Брови треба зробити годинними, майстри не встигають.",
            "брові треба на час майстри не встигають",
            E[0],
            COMMENT,
            5,
            notes="Пояснення після коми — шум для gold.",
        ),
        CoreSpec(
            "b7_0017",
            "tmpl_b7_free_negative_check",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 2, "date": "2026-03-20", "duration": 120},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 2,
                    "on_date": "2026-03-20",
                    "duration_minutes": 120,
                },
            },
            "Невже в Марини в п'ятницю немає двох годин?",
            "невже в маріни в пт нема 2 часов",
            T[0],
            TITLE,
            27,
            notes="Риторичне заперечення — намір той самий, пошук вікон.",
        ),
        CoreSpec(
            "b7_0018",
            "tmpl_b7_conflict_with_client_name",
            Intent.CHECK_CONFLICT,
            {"specialist": 3, "date": "2026-03-19", "time": "16:00", "duration": 60},
            {
                "tool": "detect_conflict",
                "args": {
                    "specialist_id": 3,
                    "start_at": "2026-03-19T16:00:00",
                    "end_at": "2026-03-19T17:00:00",
                },
            },
            "Хочу записати Олю до Ірини в четвер о 16:00 — вільно?",
            "хочу записати олю до Іри в чт на 16 вільно",
            E[1],
            DESCRIPTION,
            23,
            notes="ПАСТКА: згадка клієнтки може штовхнути до out_of_scope "
            "(створення запису), але питання саме про конфлікт.",
        ),
        CoreSpec(
            "b7_0019",
            "tmpl_b7_list_range_words",
            Intent.LIST_APPOINTMENTS,
            {"date_from": "2026-03-16", "date_to": "2026-03-18"},
            {
                "tool": "list_appointments",
                "args": {"date_from": "2026-03-16", "date_to": "2026-03-18"},
            },
            "Покажи записи з понеділка по середу.",
            "покажи записи з пн по ср",
            T[1],
            COMMENT,
            17,
            notes="Діапазон днів словами, обидва скорочені.",
        ),
        CoreSpec(
            "b7_0020",
            "tmpl_b7_oos_reminder",
            Intent.OUT_OF_SCOPE,
            {},
            {},
            "Нагадай мені завтра зателефонувати постачальнику.",
            "нагадай мені завтра подзвонити постачальнику",
            E[2],
            TITLE,
            1,
            notes="Нагадування для себе — не в каталозі.",
        ),
    ]


def build_batch7_cores() -> list[Core]:
    """Сьома партія ядер."""
    return build_cores(_specs())
