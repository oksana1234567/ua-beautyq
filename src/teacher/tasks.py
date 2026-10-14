"""Генератор нових задач для навчального набору студента.

Задача = намір + еталонний виклик + опис людською мовою (для генератора фраз).
Еталон задає КОД випадковою підстановкою майстра, дня, часу, запису, послуги;
ефект рахує симулятор. Модель еталон не створює й не бачить.

Захист від протікання тесту: задача відкидається, якщо її еталонний виклик
збігається з еталоном будь-якого тестового ядра (крім інформації про послугу,
де можливих еталонів лише 5); фрази, схожі на тестові, відкидає phrases.py.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta

from src.dataset.build import build_dataset, split_of
from src.dataset.gold import execute_toolcall
from src.dataset.splits import Split
from src.simulator import ScheduleSimulator, build_adversarial_seed
from src.simulator.state import AppointmentStatus

SEED = build_adversarial_seed()
MONDAY = date(2026, 3, 16)
WEEK = [MONDAY + timedelta(days=i) for i in range(5)]
DAYS = ["понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота", "неділя"]
NAMES = {sp.id: sp.name for sp in SEED.specialists.values()}
GEN = {name: name[:-1] + "и" for name in NAMES.values()}  # Оксана → Оксани
STATUS_UA = {"PENDING": "не підтверджені", "CONFIRMED": "підтверджені", "CANCELLED": "скасовані",
             "COMPLETED": "завершені", "MISSED": "клієнт не прийшов"}
REASONS = ["навчання", "прибирання", "особисті справи", "зустріч з постачальником", "фотозйомка", "лікар", "обід"]
NEW_SERVICES = ["Педикюр", "Чоловіча стрижка", "Дитяча стрижка", "Ламінування вій", "Корекція брів",
                "Масаж голови", "Догляд за волоссям", "Покриття гель-лаком", "Нарощування вій", "Пілінг обличчя"]
OOS_TOPICS = [
    ("not_supported", "подзвонити клієнтці й попередити про перенесення"),
    ("not_supported", "видалити клієнтку з бази"),
    ("not_supported", "дати номер телефону клієнтки"),
    ("not_supported", "сказати, яка завтра погода"),
    ("not_yet", "надіслати клієнтам нагадування про записи"),
    ("not_yet", "порахувати, скільки майстриня заробила за тиждень"),
    ("not_yet", "змінити ціну послуги"),
    ("not_yet", "записати нову клієнтку на послугу"),
    ("not_yet", "скасувати запис клієнтки"),
    ("not_yet", "експортувати розклад у таблицю"),
    ("not_yet", "показати історію процедур клієнтки"),
    ("not_yet", "замовити матеріали в постачальника"),
    ("not_supported", "написати клієнтці в месенджер"),
    ("not_supported", "показати, де живе клієнтка"),
    ("not_supported", "порадити фарбу для волосся"),
    ("not_supported", "увімкнути музику в салоні"),
    ("not_yet", "надіслати клієнтці смс з підтвердженням"),
    ("not_yet", "показати виручку салону за місяць"),
    ("not_yet", "нарахувати зарплату майстрам"),
    ("not_yet", "змінити графік роботи майстрині на наступний місяць"),
    ("not_yet", "додати нову майстриню"),
    ("not_yet", "показати відгуки клієнтів"),
    ("not_yet", "зробити знижку постійній клієнтці"),
    ("not_yet", "порівняти завантаженість з минулим місяцем"),
    ("not_yet", "показати, скільки витратили на матеріали"),
]


def _d(x: date) -> str:
    return f"{DAYS[x.weekday()]} {x:%d.%m}"


def _dt(x: datetime) -> str:
    return f"{_d(x.date())} {x:%H:%M}"


def _who(sid: int | None) -> str:
    return NAMES[sid] if sid else "усі майстри (по салону)"


@dataclass
class Task:
    task_id: str
    intent: str
    gold_toolcall: dict
    description: str
    expects_refusal: bool = False
    oos_reason: str = ""


def _appt_desc(a) -> str:
    svc = SEED.services[a.service_id].title.lower() if a.service_id in SEED.services else "запис"
    return f"запис {GEN[NAMES[a.specialist_id]]} {_d(a.start_at.date())} о {a.start_at:%H:%M} ({svc}, {a.start_at:%H:%M}–{a.end_at:%H:%M})"


def _active_this_week():
    return [a for a in SEED.appointments.values()
            if a.status != AppointmentStatus.CANCELLED and a.start_at.date() >= MONDAY]


def make_task(rng: random.Random, intent: str, idx: int) -> Task | None:
    sid = rng.choice([1, 2, 3])
    day = rng.choice(WEEK)
    t = f"{intent}_{idx:05d}"
    if intent == "find_free_slots":
        svc = rng.choice(list(SEED.services.values()) + [None])
        dur = svc.duration_minutes if svc else rng.choice([30, 60, 90, 120])
        who = rng.choice([sid, sid, None])
        what = f"під {svc.title.lower()}" if svc else f"на {dur} хв"
        return Task(t, intent, {"tool": "find_free_slots", "args": {"specialist_id": who, "on_date": day.isoformat(), "duration_minutes": dur}},
                    f"Дізнатися вільні вікна: {_who(who)}, {_d(day)}, {what}")
    if intent == "check_conflict":
        start = datetime.combine(day, time(rng.randint(9, 19), rng.choice([0, 30])))
        dur = rng.choice([30, 60, 60, 90, 120])
        end = start + timedelta(minutes=dur)
        return Task(t, intent, {"tool": "detect_conflict", "args": {"specialist_id": sid, "start_at": start.isoformat(), "end_at": end.isoformat()}},
                    f"Перевірити, чи вільна {NAMES[sid]} {_d(day)} з {start:%H:%M} на {dur} хв (чи не буде накладки)")
    if intent in ("compute_idle", "compute_utilization"):
        who = rng.choice([sid, sid, None])
        if rng.random() < 0.5:
            d0 = d1 = day
            period = _d(day)
        else:
            i = rng.randint(0, 3); j = rng.randint(i + 1, 4)
            d0, d1 = WEEK[i], WEEK[j]
            period = "увесь тиждень" if (i, j) == (0, 4) else f"з {_d(d0)} по {_d(d1)}"
        tool = intent
        what = "скільки вільного часу (простій)" if intent == "compute_idle" else "наскільки завантажена у відсотках"
        return Task(t, intent, {"tool": tool, "args": {"specialist_id": who, "date_from": d0.isoformat(), "date_to": d1.isoformat()}},
                    f"Дізнатися, {what}: {_who(who)}, {period}")
    if intent in ("list_appointments", "list_by_status"):
        who = rng.choice([sid, None])
        args = {"date_from": day.isoformat(), "date_to": day.isoformat(), "specialist_id": who}
        period = _d(day)
        if rng.random() < 0.3:
            args["date_from"], args["date_to"] = WEEK[0].isoformat(), WEEK[4].isoformat(); period = "цей тиждень"
        desc = f"Показати записи: {_who(who)}, {period}"
        if intent == "list_by_status":
            st = rng.choice(["PENDING", "CONFIRMED", "CANCELLED"])
            args["status"] = st
            desc += f", лише {STATUS_UA[st]}"
        return Task(t, intent, {"tool": "list_appointments", "args": args}, desc)
    if intent == "get_service_info":
        svc = rng.choice(list(SEED.services.values()))
        aspect = rng.choice(["тривалість", "ціну", "усю інформацію"])
        return Task(t, intent, {"tool": "get_service_info", "args": {"service_id": svc.id}},
                    f"Дізнатися {aspect} послуги «{svc.title}»")
    if intent == "reschedule_appointment":
        a = rng.choice(_active_this_week())
        new_day = a.start_at.date() if rng.random() < 0.7 else rng.choice(WEEK)
        new = datetime.combine(new_day, time(rng.randint(9, 19), rng.choice([0, 30])))
        if new == a.start_at:
            return None
        return Task(t, intent, {"tool": "reschedule_appointment", "args": {"appointment_id": a.id, "new_start_at": new.isoformat()}},
                    f"Перенести {_appt_desc(a)} на {_dt(new)}")
    if intent == "reschedule_batch":
        groups = {}
        for a in _active_this_week():
            groups.setdefault((a.specialist_id, a.start_at.date()), []).append(a)
        (gsid, gday), apps = rng.choice([g for g in groups.items() if len(g[1]) >= 2])
        shift = rng.choice([30, 60, -30, -60, 90])
        side = "пізніше" if shift > 0 else "раніше"
        return Task(t, intent, {"tool": "reschedule_batch", "args": {"appointment_ids": sorted(a.id for a in apps), "shift_minutes": shift}},
                    f"Посунути всі записи {GEN[NAMES[gsid]]} на {_d(gday)} ({len(apps)} шт.) на {abs(shift)} хв {side}")
    if intent == "block_time":
        start = datetime.combine(day, time(rng.randint(9, 19), rng.choice([0, 30])))
        dur = rng.choice([30, 60, 60, 90, 120, 180])
        reason = rng.choice(REASONS)
        return Task(t, intent, {"tool": "block_time", "args": {"specialist_id": sid, "start_at": start.isoformat(),
                    "end_at": (start + timedelta(minutes=dur)).isoformat(), "reason": reason}},
                    f"Закрити час: {NAMES[sid]}, {_d(day)} з {start:%H:%M} на {dur} хв, причина — {reason}")
    if intent == "add_service":
        title = rng.choice(NEW_SERVICES)
        dur = rng.choice([30, 45, 60, 90, 120])
        price = rng.choice([None, 300.0, 450.0, 600.0, 800.0, 1200.0])
        p = "ціна не названа" if price is None else f"{price:g} грн"
        return Task(t, intent, {"tool": "add_service", "args": {"provider_id": 1, "title": title, "duration_minutes": dur, "price": price}},
                    f"Додати послугу «{title}», {dur} хв, {p}")
    if intent == "change_duration":
        svc = rng.choice(list(SEED.services.values()))
        new = rng.choice([30, 45, 60, 90, 120, 150, 180])
        return Task(t, intent, {"tool": "change_duration", "args": {"service_id": svc.id, "new_duration_minutes": new}},
                    f"Змінити тривалість послуги «{svc.title}» (зараз {svc.duration_minutes} хв) на {new} хв")
    if intent == "out_of_scope":
        reason, topic = rng.choice(OOS_TOPICS)
        return Task(t, intent, {}, f"Попросити асистента {topic}", oos_reason=reason)
    raise ValueError(intent)


# Частки намірів у навчальному наборі: рівномірніше, ніж у датасеті, з
# більшою вагою для дій, де помилка дорожча.
MIX = {
    "find_free_slots": 12, "check_conflict": 9, "compute_idle": 6, "compute_utilization": 7,
    "list_appointments": 8, "list_by_status": 6, "get_service_info": 5, "reschedule_appointment": 10,
    "reschedule_batch": 7, "block_time": 9, "add_service": 6, "change_duration": 6, "out_of_scope": 9,
}


def _canon(tc: dict) -> str:
    args = {k: v for k, v in tc.get("args", {}).items() if v is not None}
    return json.dumps({"tool": tc.get("tool"), "args": args}, sort_keys=True, ensure_ascii=False)


# Одна й та сама дія може мати до MAX_REPEAT різних фраз (перефразування);
# частка задач, де правильна відповідь — відмова, тримається близько REFUSAL_SHARE.
MAX_REPEAT = 3
MAX_REPEAT_BY = {"get_service_info": 12}  # 5 послуг × різні питання (ціна, тривалість, усе)
REFUSAL_SHARE = 0.15


def generate(n: int, seed: int = 2026) -> list[Task]:
    rng = random.Random(seed)
    test_gold = {_canon(c.gold_toolcall) for c in build_dataset() if split_of(c) == Split.TEST and c.gold_toolcall}
    intents = list(MIX)
    weights = [MIX[i] for i in intents]
    quota = {i: round(n * MIX[i] / sum(weights)) for i in intents}
    tasks, used, idx = [], {}, 0
    count = {i: 0 for i in intents}
    refusals = 0
    while len(tasks) < n and idx < n * 200:
        idx += 1
        open_ = [i for i in intents if count[i] < quota[i]] or intents
        intent = rng.choices(open_, [MIX[i] for i in open_])[0]
        task = make_task(rng, intent, idx)
        if task is None:
            continue
        key = _canon(task.gold_toolcall) if task.gold_toolcall else "oos:" + task.description
        # Інформація про послугу має лише 5 можливих еталонів, і всі є в тесті;
        # для неї протікання контролюється на рівні фраз (phrases.py), не еталону.
        blocked = key in test_gold and intent != "get_service_info"
        if blocked or used.get(key, 0) >= MAX_REPEAT_BY.get(intent, MAX_REPEAT):
            continue
        if task.gold_toolcall:
            effect = execute_toolcall(ScheduleSimulator(build_adversarial_seed()), task.gold_toolcall)
            task.expects_refusal = not effect.ok
            if task.expects_refusal and refusals >= REFUSAL_SHARE * (len(tasks) + 1):
                continue
        used[key] = used.get(key, 0) + 1
        refusals += task.expects_refusal
        count[intent] += 1
        tasks.append(task)
    return tasks


def to_json(task: Task) -> dict:
    return asdict(task)


# --- v4 (docs/15_v4_plan.md §2) ---------------------------------------------------------------
# Нові задачі v4 — там, де студенти найбільше відстають від вчителя на живих репліках (час і
# тривалість, нова послуга, межа «поза можливостями»), плюс приклади конвенції «загрузка = записи».
# Генератор v1 (MIX, OOS_TOPICS, generate) не змінюється: від нього залежить відтворюваність Е1.

OOS_NEAR_MISS = [
    ("not_yet", "надіслати клієнтці нагадування про запис на завтра"),
    ("not_yet", "скинути звіт по виручці за тиждень"),
    ("not_yet", "змінити ціну манікюру"),
    ("not_yet", "записати нову клієнтку на манікюр на завтра"),
    ("not_yet", "скасувати запис клієнтки на четвер"),
    ("not_yet", "показати, скільки заробила кожна майстриня за тиждень"),
    ("not_yet", "відмітити, що клієнтка оплатила сертифікатом"),
    ("not_yet", "додати клієнтку в лист очікування на суботу"),
    ("not_supported", "написати клієнтці у вайбер, що запис підтверджено"),
    ("not_supported", "подзвонити майстрині й спитати, чи вона вийде"),
]
OOS_TOPICS_V4 = [t for t in OOS_TOPICS if "експортувати розклад" not in t[1]] + OOS_NEAR_MISS

MIX_V4 = {
    "reschedule_appointment": 16, "block_time": 12, "check_conflict": 10, "reschedule_batch": 6,
    "find_free_slots": 5, "change_duration": 12, "add_service": 10, "list_load": 8, "compute_utilization": 4,
    "out_of_scope": 17,
}


def make_task_v4(rng: random.Random, intent: str, idx: int) -> Task | None:
    if intent == "list_load":
        task = make_task(rng, "list_appointments", idx)
        who = task.gold_toolcall["args"]["specialist_id"]
        a = task.gold_toolcall["args"]
        period = "цей тиждень" if a["date_from"] != a["date_to"] else _d(date.fromisoformat(a["date_from"]))
        task.description = f"Подивитися, наскільки зайнята {_who(who)}, {period} — показати записи, без відсотків"
        return task
    if intent == "out_of_scope":
        reason, topic = rng.choice(OOS_NEAR_MISS if rng.random() < 0.6 else OOS_TOPICS_V4)
        return Task(f"{intent}_{idx:05d}", intent, {}, f"Попросити асистента {topic}", oos_reason=reason)
    return make_task(rng, intent, idx)


def generate_v4(n: int, seed: int, blocked: set[str]) -> list[Task]:
    """Як generate, але з MIX_V4 і без еталонів із `blocked` (усе, що бачили моделі чи тести)."""
    rng = random.Random(seed)
    intents = list(MIX_V4)
    quota = {i: round(n * MIX_V4[i] / sum(MIX_V4.values())) for i in intents}
    tasks, used, idx, refusals = [], {}, 0, 0
    count = {i: 0 for i in intents}
    while len(tasks) < n and idx < n * 400:
        idx += 1
        open_ = [i for i in intents if count[i] < quota[i]] or intents
        intent = rng.choices(open_, [MIX_V4[i] for i in open_])[0]
        task = make_task_v4(rng, intent, idx)
        if task is None:
            continue
        key = _canon(task.gold_toolcall) if task.gold_toolcall else "oos:" + task.description
        if (task.gold_toolcall and key in blocked) or used.get(key, 0) >= MAX_REPEAT:
            continue
        if task.gold_toolcall:
            task.expects_refusal = not execute_toolcall(ScheduleSimulator(build_adversarial_seed()), task.gold_toolcall).ok
            if task.expects_refusal and refusals >= REFUSAL_SHARE * (len(tasks) + 1):
                continue
        used[key] = used.get(key, 0) + 1
        refusals += task.expects_refusal
        count[intent] += 1
        task.task_id = f"v4_{task.task_id}"
        tasks.append(task)
    return tasks
