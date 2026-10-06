"""Другий людський тестовий набір (docs/14_human2_plan.md): 150 нових ситуацій.

Як і в першому наборі (`human_heldout.py`), незалежні адміністраторки пишуть, як
сформулювали б ситуацію в робочому чаті; кожна ситуація має одну еталонну дію,
яку задає код і перевіряє симулятор. Ситуації описано звичайною мовою, без
номерів записів і назв інструментів. Правила розмітки — ті самі, що в корпусі:

- поточний момент — понеділок 16.03.2026; «завтра» — вівторок; дні тижня — цей тиждень;
- тривалість не названа — 60 хв; «зранку», «ввечері» — вільні вікна за весь день;
- запит без майстрині про читання — по всьому салону, без specialist_id;
- ціна не названа при додаванні послуги — price = null.

Відкидаються ситуації, дія яких неможлива (відмова системи), еталони яких
збігаються з еталоном першого людського набору, і дублікати еталонів у наборі.
Вибір детермінований (seed 5151).
"""

from __future__ import annotations

import json
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path

from src.simulator import ScheduleSimulator, build_adversarial_seed
from src.simulator.state import AppointmentStatus

from .gold import execute_toolcall

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "human2"
SEED = build_adversarial_seed()
MONDAY = date(2026, 3, 16)
WEEK = [MONDAY + timedelta(days=i) for i in range(5)]

NAME = {1: "Оксана", 2: "Марина", 3: "Ірина"}
GEN = {1: "Оксани", 2: "Марини", 3: "Ірини"}
DAT = {1: "Оксані", 2: "Марині", 3: "Ірині"}
# Обставина часу: «сьогодні», «завтра», «у середу»…
DAY = {0: "сьогодні", 1: "завтра", 2: "у середу", 3: "у четвер", 4: "у п'ятницю"}
DAY_ALT = {0: "у понеділок", 1: "у вівторок", 2: "у середу", 3: "у четвер", 4: "у п'ятницю"}
DAY_ADJ = {0: "сьогоднішній", 1: "завтрашній", 2: "середовий", 3: "четверговий", 4: "п'ятничний"}
DAY_ADJ_PL = {0: "сьогоднішні", 1: "завтрашні", 2: "середові", 3: "четвергові", 4: "п'ятничні"}
DAY_ACC = {0: "понеділок", 1: "вівторок", 2: "середу", 3: "четвер", 4: "п'ятницю"}
DAY_FROM = {0: "понеділка", 1: "вівторка", 2: "середи", 3: "четверга", 4: "п'ятниці"}
SVC_ACC = {1: "стрижку", 2: "фарбування", 3: "манікюр", 4: "укладку", 5: "оформлення брів"}
SVC_NOM = {1: "стрижка", 2: "фарбування", 3: "манікюр", 4: "укладка", 5: "оформлення брів"}
DUR = {30: "пів години", 45: "45 хвилин", 60: "годину", 90: "півтори години", 120: "дві години",
       150: "дві з половиною години", 180: "три години", 240: "чотири години"}
DUR_TO = {30: "пів години", 45: "45 хвилин", 60: "години", 90: "півтори години", 120: "двох годин",
          150: "двох з половиною годин", 180: "трьох годин"}
REASONS = {"навчання": "навчання", "прибирання": "прибирання", "особисті справи": "особисті справи",
           "лікар": "лікаря", "фотозйомка": "фотозйомку", "майстер-клас": "майстер-клас", "обід": "обід"}
NEW_SERVICES = ["Ламінування вій", "Корекція брів", "Масаж голови", "Дитяча стрижка", "Пілінг обличчя",
                "Покриття гель-лаком", "Нарощування вій", "Догляд за волоссям", "Депіляція", "Макіяж"]
# Теми поза можливостями асистента (без тем першого набору: дзвінок про перенос, заробіток
# за місяць, видалення клієнтки, смс про знижку).
OOS = [
    "Попросити написати клієнтці у вайбер, що майстриня захворіла",
    "Попросити дати номер телефону клієнтки, яка була вчора на манікюрі",
    "Попросити скасувати запис клієнтки на завтра",
    "Попросити записати нову клієнтку на стрижку",
    "Попросити змінити ціну на манікюр",
    "Попросити показати, скільки салон заробив за тиждень",
    "Попросити нарахувати майстриням зарплату",
    "Попросити замовити в постачальника фарбу",
    "Попросити показати відгуки клієнток",
    "Попросити зробити постійній клієнтці знижку",
    "Попросити вивантажити розклад у таблицю",
    "Попросити нагадати всім клієнткам про завтрашні записи",
    "Попросити додати в салон нову майстриню",
    "Попросити показати, скільки витратили на матеріали",
    "Попросити підказати, яку фарбу краще взяти для блонду",
    "Попросити показати історію процедур клієнтки",
]

QUOTA = {"find_free_slots": 18, "check_conflict": 14, "compute_idle": 9, "compute_utilization": 10,
         "list_appointments": 12, "list_by_status": 9, "get_service_info": 8, "reschedule_appointment": 15,
         "reschedule_batch": 10, "block_time": 14, "add_service": 9, "change_duration": 8, "out_of_scope": 14}


def _t(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def _hm(t: time | datetime) -> str:
    return f"{t.hour}:{t.minute:02d}"


def _dt(d: date, h: int, m: int = 0) -> datetime:
    return datetime.combine(d, time(h, m))


def _active(day: date | None = None):
    return sorted((a for a in SEED.appointments.values()
                   if a.status != AppointmentStatus.CANCELLED and a.start_at.date() >= MONDAY
                   and (day is None or a.start_at.date() == day)), key=lambda a: a.start_at)


def _period(rng, d: int) -> tuple[str, date, date]:
    if rng.random() < 0.55:
        return DAY[d] if rng.random() < 0.7 else DAY_ALT[d], WEEK[d], WEEK[d]
    if rng.random() < 0.5:
        return rng.choice(["за цей тиждень", "за тиждень"]), WEEK[0], WEEK[4]
    i = rng.randint(0, 3); j = rng.randint(i + 1, 4)
    return f"з {DAY_FROM[i]} по {DAY_ACC[j]}", WEEK[i], WEEK[j]


def candidate(rng: random.Random, intent: str) -> tuple[str, dict | None]:
    sid = rng.choice([1, 2, 3]); d = rng.randint(0, 4); day = WEEK[d]
    if intent == "find_free_slots":
        k = rng.randint(0, 5)
        if k == 0:
            svc = rng.randint(1, 5)
            return (f"Дізнатись, чи є в {GEN[sid]} вільне місце {DAY[d]} на {SVC_ACC[svc]}",
                    _t("find_free_slots", specialist_id=sid, on_date=day.isoformat(), duration_minutes=SEED.services[svc].duration_minutes))
        if k == 1:
            return (f"Дізнатись, які вільні години в {GEN[sid]} {DAY_ALT[d]}",
                    _t("find_free_slots", specialist_id=sid, on_date=day.isoformat(), duration_minutes=60))
        if k == 2:
            svc = rng.choice([2, 3])
            return (f"Дізнатись, чи влізе {SVC_NOM[svc]} до {GEN[sid]} {DAY[d]}",
                    _t("find_free_slots", specialist_id=sid, on_date=day.isoformat(), duration_minutes=SEED.services[svc].duration_minutes))
        if k == 3:
            svc = rng.randint(1, 5)
            return (f"Спитати, куди можна поставити {SVC_ACC[svc]} {DAY[d]} у будь-якої майстрині",
                    _t("find_free_slots", on_date=day.isoformat(), duration_minutes=SEED.services[svc].duration_minutes))
        if k == 4:
            dur = rng.choice([90, 120, 180])
            return (f"Дізнатись, чи знайдеться в {GEN[sid]} {DAY[d]} вікно на {DUR[dur]}",
                    _t("find_free_slots", specialist_id=sid, on_date=day.isoformat(), duration_minutes=dur))
        part = rng.choice(["зранку", "ввечері", "після обіду"])
        return (f"Дізнатись, чи є в {GEN[sid]} щось вільне {DAY[d]} {part}",
                _t("find_free_slots", specialist_id=sid, on_date=day.isoformat(), duration_minutes=60))
    if intent == "check_conflict":
        start = _dt(day, rng.randint(9, 18), rng.choice([0, 30]))
        k = rng.randint(0, 2)
        if k == 0:
            dur = rng.choice([30, 60, 90, 120])
            return (f"Спитати, чи можна поставити клієнтку до {GEN[sid]} {DAY[d]} о {_hm(start)} на {DUR[dur]}",
                    _t("detect_conflict", specialist_id=sid, start_at=start.isoformat(), end_at=(start + timedelta(minutes=dur)).isoformat()))
        if k == 1:
            svc = rng.randint(1, 5); dur = SEED.services[svc].duration_minutes
            return (f"Перевірити, чи не буде накладки, якщо записати {SVC_ACC[svc]} до {GEN[sid]} {DAY[d]} о {_hm(start)}",
                    _t("detect_conflict", specialist_id=sid, start_at=start.isoformat(), end_at=(start + timedelta(minutes=dur)).isoformat()))
        dur = rng.choice([60, 120])
        end = start + timedelta(minutes=dur)
        return (f"Дізнатись, чи вільна {NAME[sid]} {DAY[d]} з {_hm(start)} до {_hm(end)}",
                _t("detect_conflict", specialist_id=sid, start_at=start.isoformat(), end_at=end.isoformat()))
    if intent in ("compute_idle", "compute_utilization"):
        who = rng.choice([sid, sid, None]); period, d0, d1 = _period(rng, d)
        if intent == "compute_idle":
            text = (f"Дізнатись, скільки годин простою в {GEN[who]} {period}" if who
                    else f"Дізнатись, скільки годин простою по салону {period}")
        else:
            text = (rng.choice([f"Дізнатись, наскільки завантажена {NAME[who]} {period}",
                                f"Дізнатись завантаження {GEN[who]} у відсотках {period}"]) if who
                    else f"Дізнатись, яке завантаження по салону {period}")
        return text, _t(intent, specialist_id=who, date_from=d0.isoformat(), date_to=d1.isoformat())
    if intent == "list_appointments":
        k = rng.randint(0, 2)
        if k == 0:
            return (f"Подивитись усі записи {DAY[d]}", _t("list_appointments", date_from=day.isoformat(), date_to=day.isoformat()))
        if k == 1:
            return (f"Подивитись, що в {GEN[sid]} {DAY_ALT[d]}",
                    _t("list_appointments", date_from=day.isoformat(), date_to=day.isoformat(), specialist_id=sid))
        return (f"Подивитись розклад {GEN[sid]} на цей тиждень",
                _t("list_appointments", date_from=WEEK[0].isoformat(), date_to=WEEK[4].isoformat(), specialist_id=sid))
    if intent == "list_by_status":
        st = rng.choice(["PENDING", "CONFIRMED", "CANCELLED"])
        what = {"PENDING": "ще не підтверджені записи", "CONFIRMED": "підтверджені записи", "CANCELLED": "скасовані записи"}[st]
        who = rng.choice([sid, None])
        week = rng.random() < 0.5
        d0, d1 = (WEEK[0], WEEK[4]) if week else (day, day)
        when = "за тиждень" if week else DAY[d]
        text = f"Подивитись {what} {GEN[who]} {when}" if who else f"Подивитись {what} {when}"
        args = {"date_from": d0.isoformat(), "date_to": d1.isoformat(), "status": st}
        if who:
            args["specialist_id"] = who
        return text, _t("list_appointments", **args)
    if intent == "get_service_info":
        svc = rng.randint(1, 5)
        k = rng.randint(0, 2)
        text = [f"Дізнатись, скільки триває {SVC_NOM[svc]}", f"Дізнатись ціну на {SVC_ACC[svc]}",
                f"Дізнатись, скільки коштує і скільки йде {SVC_NOM[svc]}"][k]
        return text, _t("get_service_info", service_id=svc)
    if intent == "reschedule_appointment":
        a = rng.choice(_active())
        ad = (a.start_at.date() - MONDAY).days
        same = [x for x in _active(a.start_at.date()) if x.specialist_id == a.specialist_id]
        new_day = a.start_at.date() if rng.random() < 0.7 else rng.choice(WEEK)
        new = _dt(new_day, rng.randint(9, 18), rng.choice([0, 0, 30]))
        if new == a.start_at:
            return "", None
        svc = SVC_ACC.get(a.service_id, "запис")
        where = f"на {_hm(new)}" if new_day == a.start_at.date() else f"на {DAY_ACC[(new_day - MONDAY).days]} о {_hm(new)}"
        if len(same) == 1:
            text = rng.choice([f"Перенести {DAY_ADJ[ad]} запис {GEN[a.specialist_id]} {where}",
                               f"Перенести запис {GEN[a.specialist_id]} {DAY[ad]} ({svc} о {_hm(a.start_at)}) {where}"])
        else:
            text = rng.choice([f"Перенести запис {GEN[a.specialist_id]} {DAY[ad]} о {_hm(a.start_at)} {where}",
                               f"Посунути {svc} {GEN[a.specialist_id]} {DAY[ad]} з {_hm(a.start_at)} {where}"])
        return text, _t("reschedule_appointment", appointment_id=a.id, new_start_at=new.isoformat())
    if intent == "reschedule_batch":
        groups = {}
        for a in _active():
            groups.setdefault((a.specialist_id, a.start_at.date()), []).append(a)
        (gsid, gday), apps = rng.choice(sorted((g for g in groups.items() if len(g[1]) >= 2), key=lambda g: (g[0][1], g[0][0])))
        shift = rng.choice([30, 60, -30, -60, 90])
        gd = (gday - MONDAY).days
        side = "пізніше" if shift > 0 else "раніше"
        allw = "обидва" if len(apps) == 2 else "усі"
        return (f"Посунути {allw} {DAY_ADJ_PL[gd]} записи {GEN[gsid]} на {DUR[abs(shift)]} {side}",
                _t("reschedule_batch", appointment_ids=sorted(a.id for a in apps), shift_minutes=shift))
    if intent == "block_time":
        start = _dt(day, rng.randint(9, 18), rng.choice([0, 0, 30]))
        dur = rng.choice([30, 60, 60, 90, 120, 180])
        reason = rng.choice(list(REASONS))
        end = start + timedelta(minutes=dur)
        text = rng.choice([f"Закрити {DAT[sid]} {DAY[d]} з {_hm(start)} до {_hm(end)} — {reason}",
                           f"Заблокувати {DAT[sid]} {DUR[dur]} {DAY[d]} о {_hm(start)} на {REASONS[reason]}"])
        return text, _t("block_time", specialist_id=sid, start_at=start.isoformat(), end_at=end.isoformat(), reason=reason)
    if intent == "add_service":
        title = rng.choice(NEW_SERVICES); dur = rng.choice([30, 45, 60, 90, 120])
        price = rng.choice([None, 300.0, 450.0, 500.0, 700.0, 900.0, 1200.0])
        p = "" if price is None else f", {price:g} грн"
        return f"Додати нову послугу: {title.lower()}, {DUR[dur]}{p}", _t("add_service", provider_id=1, title=title, duration_minutes=dur, price=price)
    if intent == "change_duration":
        svc = rng.randint(1, 5); old = SEED.services[svc].duration_minutes
        new = rng.choice([v for v in (30, 45, 60, 90, 120, 150, 180) if v != old])
        verb = "Скоротити" if new < old else "Подовжити"
        return f"{verb} {SVC_ACC[svc]} до {DUR_TO[new]}", _t("change_duration", service_id=svc, new_duration_minutes=new)
    raise ValueError(intent)


def _canon(tc: dict | None) -> str:
    if tc is None:
        return ""
    return json.dumps({"tool": tc["tool"], "args": {k: v for k, v in tc["args"].items() if v is not None}},
                      sort_keys=True, ensure_ascii=False)


def build(seed: int = 5151) -> list[dict]:
    from .human_heldout import SITUATIONS
    old_gold = {_canon(g) for _, g, _ in SITUATIONS.values() if g}
    rng = random.Random(seed)
    out, seen_gold, seen_text = [], set(), set()
    for intent, n in QUOTA.items():
        if intent == "out_of_scope":
            for text in rng.sample(OOS, n):
                out.append({"intent": intent, "situation": text, "gold_toolcall": None})
            continue
        got, tries = 0, 0
        while got < n and tries < 5000:
            tries += 1
            text, gold = candidate(rng, intent)
            if gold is None or text in seen_text:
                continue
            key = _canon(gold)
            if key in seen_gold and intent != "get_service_info":
                continue
            if key in old_gold and intent != "get_service_info":
                continue
            if not execute_toolcall(ScheduleSimulator(build_adversarial_seed()), gold).ok:
                continue
            seen_gold.add(key); seen_text.add(text); got += 1
            out.append({"intent": intent, "situation": text, "gold_toolcall": gold})
        assert got == n, (intent, got)
    rng.shuffle(out)
    for i, s in enumerate(out, 1):
        s["situation_id"] = f"t{i:03d}"
    return out


def assignment(situations: list[dict], annotators: int = 5, per_situation: int = 3, seed: int = 5151) -> dict[int, list[str]]:
    """Ситуація i → помічниці i, i+1, i+2 (mod 5): кожна отримує 3/5 ситуацій, порядок перемішано."""
    rng = random.Random(seed)
    out = {a: [] for a in range(annotators)}
    for i, s in enumerate(situations):
        for k in range(per_situation):
            out[(i + k) % annotators].append(s["situation_id"])
    for a in out:
        rng.shuffle(out[a])
    return out


def main() -> None:
    sits = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "situations.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sits), encoding="utf-8")
    (OUT / "assignment.json").write_text(json.dumps(assignment(sits), ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(sits))


if __name__ == "__main__":
    main()
