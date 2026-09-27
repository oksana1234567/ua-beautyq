"""Ядра, побудовані на фразах, написаних авторкою.

Спосіб збору — елісітація (elicitation): авторці показано чисту фразу-стимул
і бажаний регістр, вона написала, як сказала б сама. Якщо зміст її репліки
відійшов від стимулу, чисту відповідність узгоджено з реплікою. На відміну від
синтетичних ядер, суржикова форма тут — авторське мовлення, а не генерація
(provenance `native_speaker`).

Ці ядра закривають найслабші інтенти (`compute_idle` — 2 ядра,
`reschedule_batch` — 2) і несуть вісь регістру швидкого письма
(`register.py`), якої в синтетичних ядрах не було зовсім.

Джерело: data/surzhyk_from_native.tsv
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
        # ============ compute_idle ============
        CoreSpec(
            "nat_0001",
            "tmpl_nat_idle_monday",
            Intent.COMPUTE_IDLE,
            {"specialist": 2, "date_from": "2026-03-16", "date_to": "2026-03-16"},
            {
                "tool": "compute_idle",
                "args": {
                    "specialist_id": 2,
                    "date_from": "2026-03-16",
                    "date_to": "2026-03-16",
                },
            },
            "Скільки в Марини вільного часу в понеділок?",
            "Скільки в Маріни є вільно в понеділок",
            T[0],
            COMMENT,
            6,
            notes="Авторка. Регістр: без знака питання в кінці.",
        ),
        CoreSpec(
            "nat_0002",
            "tmpl_nat_idle_windows",
            Intent.FIND_FREE_SLOTS,
            {"specialist": 2, "date": "2026-03-16", "duration": 60},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 2,
                    "on_date": "2026-03-16",
                    "duration_minutes": 60,
                },
            },
            "Які вільні вікна в Марини в понеділок?",
            "Які вікна в Маріни в понеділок",
            E[0],
            TITLE,
            1,
            notes="Авторка, альтернативне формулювання того самого наміру — "
            "але через «вікна» це вже find_free_slots, не compute_idle.",
        ),
        CoreSpec(
            "nat_0003",
            "tmpl_nat_idle_two_days",
            Intent.COMPUTE_IDLE,
            {"specialist": 1, "date_from": "2026-03-18", "date_to": "2026-03-19"},
            {
                "tool": "compute_idle",
                "args": {
                    "specialist_id": 1,
                    "date_from": "2026-03-18",
                    "date_to": "2026-03-19",
                },
            },
            "Порахуй простій Оксани за середу й четвер.",
            "Посчітай простой Оксани за середу й четверг",
            T[1],
            DESCRIPTION,
            1,
            notes="Авторка вжила «простой» — формальний термін ЖИВЕ в мовленні "
            "в русифікованій формі, хоча в літературній мові його майже не вживають.",
        ),
        CoreSpec(
            "nat_0004",
            "tmpl_nat_idle_gaps",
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
            "Скільки в Оксани вільного часу за тиждень?",
            "Провір скільки в Оксани дирок в графіку за тиждень",
            E[1],
            COMMENT,
            11,
            notes="Авторка: «дирки в графіку» — розмовний синонім простою. "
            "Регістр: без коми після «провір», без крапки.",
        ),
        CoreSpec(
            "nat_0005",
            "tmpl_nat_util_friday",
            Intent.COMPUTE_UTILIZATION,
            {"specialist": 2, "date_from": "2026-03-20", "date_to": "2026-03-20"},
            {
                "tool": "compute_utilization",
                "args": {
                    "specialist_id": 2,
                    "date_from": "2026-03-20",
                    "date_to": "2026-03-20",
                },
            },
            "Марина багато завантажена в п'ятницю?",
            "Маріна багато работає в пятницю",
            T[2],
            TITLE,
            3,
            notes="ПАСТКА мови: авторка формулює завантаження через «работає». "
            "Регістр: пропущений апостроф (пятницю), «Маріна» замість «Марина».",
        ),
        # ============ reschedule_batch ============
        CoreSpec(
            "nat_0006",
            "tmpl_nat_batch_wednesday",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [17, 18], "duration": 60},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [17, 18], "shift_minutes": 60},
            },
            "Посунь усі середові записи Оксани на годину пізніше.",
            "Посунь усі записи Оксани в середу на годину пізніше",
            E[2],
            DESCRIPTION,
            2,
            expects_refusal=True,
            notes="ПАСТКА: запис 18 закінчується о 18:00 — зсув на годину вийде "
            "за межі робочого дня. Оракул відмовляє.",
        ),
        CoreSpec(
            "nat_0007",
            "tmpl_nat_batch_tuesday_earlier",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [15, 16], "duration": -60},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [15, 16], "shift_minutes": -60},
            },
            "Перенеси обидва вівторкові записи Ірини на годину раніше.",
            "Перенеси два записи по вівторках в Іри на часок раніше",
            T[3],
            COMMENT,
            15,
            expects_refusal=True,
            notes="ПАСТКА: запис 15 починається о 12:00, Ірина працює з 12:00 — "
            "зсув на 60 хв раніше виводить за графік. Авторка: «часок» (≈ година) — "
            "здрібніле, «в Іри» — скорочене ім'я. Регістр: без крапки.",
        ),
        CoreSpec(
            "nat_0008",
            "tmpl_nat_batch_thursday",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [21, 22], "duration": 60},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [21, 22], "shift_minutes": 60},
            },
            "Зсунь четвергові записи Оксани на годину пізніше.",
            "Перестав записи Оксани по четвергах на час вперед",
            E[3],
            TITLE,
            2,
            expects_refusal=True,
            notes="ПАСТКА подвійна: (1) «на час вперед» неоднозначне — авторка "
            "має на увазі пізніше; (2) запис 22 кінчається о 18:00, зсув виводить "
            "за графік. Обидві причини задокументовані.",
        ),
        CoreSpec(
            "nat_0009",
            "tmpl_nat_batch_friday",
            Intent.RESCHEDULE_BATCH,
            {"appointment_ref": [27], "duration": 30},
            {
                "tool": "reschedule_batch",
                "args": {"appointment_ids": [27], "shift_minutes": 30},
            },
            "Треба посунути всі п'ятничні записи Марини на пів години пізніше.",
            "Нада посунути всі записи по пятницях в Маріни на пол часа",
            T[4],
            DESCRIPTION,
            3,
            notes="Авторка: «нада», «пол часа», пропущений апостроф. У пʼятницю "
            "в Марини єдиний запис №27. Мітку виправлено 26.09.2026 за автоматичною "
            "перевіркою узгодженості (раніше помилково вказано записи Оксани).",
        ),
        # ============ find_next_available ============
        CoreSpec(
            "nat_0010",
            "tmpl_nat_next_manicure",
            Intent.FIND_NEXT_AVAILABLE,
            {"specialist": 2, "service": 3, "duration": 90},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 2,
                    "on_date": "2026-03-16",
                    "duration_minutes": 90,
                },
            },
            "Коли Марина зможе взяти манікюр найближчим часом?",
            "Коли Маріна може взяти манікюр найближче",
            E[4],
            COMMENT,
            8,
            notes="Авторка. Тривалість із послуги (манікюр 90 хв).",
        ),
        CoreSpec(
            "nat_0011",
            "tmpl_nat_next_longest",
            Intent.FIND_NEXT_AVAILABLE,
            {"specialist": 1, "duration": 90},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 1,
                    "on_date": "2026-03-19",
                    "duration_minutes": 90,
                },
            },
            "Коли в Оксани найближче вікно хоча б на півтори години?",
            "Коли саме довше вікно в Оксани найближче",
            T[5],
            TITLE,
            1,
            notes="ВАЖЛИВО: авторка уточнила задачу — адмін шукає не перше-ліпше "
            "вікно, а таке, куди ВЛІЗЕ послуга. Четвер — перший день із вікном "
            "на 90 хв в Оксани.",
        ),
        CoreSpec(
            "nat_0012",
            "tmpl_nat_next_haircut",
            Intent.FIND_NEXT_AVAILABLE,
            {"specialist": 3, "service": 1, "duration": 60},
            {
                "tool": "find_free_slots",
                "args": {
                    "specialist_id": 3,
                    "on_date": "2026-03-16",
                    "duration_minutes": 60,
                },
            },
            "Коли Ірина найшвидше зможе прийняти на стрижку?",
            "Коли саме швидше є в Іри на стрижку",
            E[5],
            DESCRIPTION,
            1,
            notes="Авторка: описка «шивдше» збережена як є — реальні помилки "
            "набору є частиною явища (typing effort economy).",
        ),
        # ============ change_duration ============
        CoreSpec(
            "nat_0013",
            "tmpl_nat_dur_manicure_longer",
            Intent.CHANGE_DURATION,
            {"service": 3, "duration": 120},
            {
                "tool": "change_duration",
                "args": {"service_id": 3, "new_duration_minutes": 120},
            },
            "Зроби манікюр на дві години замість півтори.",
            "Зміни манікюр щоб було дві години а не полтора",
            T[6],
            COMMENT,
            20,
            notes="Авторка: підрядне «щоб було» замість прямої вказівки. "
            "Регістр: без коми перед «а».",
        ),
        CoreSpec(
            "nat_0014",
            "tmpl_nat_dur_coloring_shorter",
            Intent.CHANGE_DURATION,
            {"service": 2, "duration": 120},
            {
                "tool": "change_duration",
                "args": {"service_id": 2, "new_duration_minutes": 120},
            },
            "Скороти фарбування до двох годин.",
            "Скороти покраску щоб було два часа",
            E[6],
            TITLE,
            2,
            notes="Авторка: «два часа» — русизм у числівниковій конструкції.",
        ),
        CoreSpec(
            "nat_0015",
            "tmpl_nat_dur_brows",
            Intent.CHANGE_DURATION,
            {"service": 5, "duration": 60},
            {
                "tool": "change_duration",
                "args": {"service_id": 5, "new_duration_minutes": 60},
            },
            "Постав бровам тривалість годину.",
            "Постав брови шоб було час",
            T[7],
            DESCRIPTION,
            5,
            notes="Авторка: «шоб було час» — та сама конструкція, що в nat_0013. "
            "Стабільний патерн, не випадковість.",
        ),
    ]


def build_native_cores() -> list[Core]:
    """Ядра на фразах авторки."""
    return build_cores(_specs())
