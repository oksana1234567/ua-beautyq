"""Автоматична перевірка узгодженості міток UA-BEAUTYQ.

Оракул гарантує правильний результат ЗАДАНОГО виклику, але не те, що виклик
відповідає реченню. Цей скрипт звіряє з еталонним викликом те, що однозначно
видно в чистій репліці: майстра, день, тривалість і час. Розбіжність — кандидат
на помилку мітки; відсутність ознаки в репліці — не перевіряється.

Запуск: .venv/bin/python scripts/check_labels.py [--json]
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.build import build_dataset
from src.simulator.seed import FROZEN_NOW, build_adversarial_seed

STATE = build_adversarial_seed()
TODAY = FROZEN_NOW.date()

NAMES = {
    1: r"оксан\w*",
    2: r"марин\w*",
    3: r"ірин\w*|\bіри\b|\bіра\b|\bірі\b",
}
WEEKDAYS = [
    r"понеділ\w*",
    r"вівтор\w*",
    r"серед\w*",
    r"четвер\w*",
    r"п.ятниц\w*",
    r"субот\w*",
    r"неділ\w*",
]
DURATIONS = [
    (r"півтор\w* годин\w*|півторагодин\w*|\bпівтори\b(?! тисяч)", 90),
    (r"\bпів ?годин\w*|півгодин\w*", 30),
    (r"\bдві годин\w*|\b2 годин\w*|двогодин\w*", 120),
    (r"\bтри годин\w*|\b3 годин\w*", 180),
    (r"\bчотири годин\w*|\b4 годин\w*", 240),
    (r"\bгодину\b|\bна годину\b", 60),
    (r"\b(\d{2,3}) хвилин\w*", None),
]


def parse_dt(value) -> datetime:
    return datetime.fromisoformat(str(value))


def mentioned_specialists(text: str) -> set[int]:
    return {sid for sid, pat in NAMES.items() if re.search(pat, text)}


def mentioned_days(text: str) -> set[date]:
    days = set()
    if re.search(r"сьогодн\w*", text):
        days.add(TODAY)
    if re.search(r"\bзавтра\b", text) and not re.search(r"післязавтра", text):
        days.add(TODAY + timedelta(days=1))
    if re.search(r"післязавтра", text):
        days.add(TODAY + timedelta(days=2))
    # «минулої п'ятниці», «в прошлу ср» — день минулого тижня.
    past = -7 if re.search(r"минул\w*|прошл\w*", text) else 0
    for i, pat in enumerate(WEEKDAYS):
        if re.search(pat, text):
            days.add(TODAY + timedelta(days=(i - TODAY.weekday()) % 7 + past))
    return days


def mentioned_duration(text: str) -> int | None:
    # «X замість Y»: нова тривалість — X, тому все після «замість» відкидається.
    text = re.split(r"\bзамість\b", text)[0]
    found = set()
    for pat, minutes in DURATIONS:
        m = re.search(pat, text)
        if m:
            found.add(int(m.group(1)) if minutes is None else minutes)
            break
    return found.pop() if len(found) == 1 else None


def label_specialists(args: dict) -> set[int]:
    ids = set()
    if args.get("specialist_id") is not None:
        ids.add(args["specialist_id"])
    for aid in [args.get("appointment_id")] + list(args.get("appointment_ids") or []):
        if aid in STATE.appointments:
            ids.add(STATE.appointments[aid].specialist_id)
    return ids


def label_days(args: dict) -> set[date]:
    days = set()
    if args.get("on_date"):
        days.add(date.fromisoformat(str(args["on_date"])))
    for key in ("start_at", "new_start_at"):
        if args.get(key):
            days.add(parse_dt(args[key]).date())
    if args.get("date_from") and args.get("date_to") and args["date_from"] == args["date_to"]:
        days.add(date.fromisoformat(str(args["date_from"])))
    return days


def label_duration(args: dict) -> int | None:
    for key in ("duration_minutes", "new_duration_minutes"):
        if args.get(key):
            return int(args[key])
    if args.get("start_at") and args.get("end_at"):
        return int((parse_dt(args["end_at"]) - parse_dt(args["start_at"])).total_seconds() // 60)
    return None


def coverage(cores) -> dict[str, int]:
    """Скільки ядер мають у репліці однозначну ознаку для кожної перевірки."""
    counts = {"майстер": 0, "день": 0, "тривалість": 0}
    for core in cores:
        tc = core.gold_toolcall
        if not tc:
            continue
        text = core.conditions["clean_benign"].utterance.lower()
        args = tc["args"]
        counts["майстер"] += len(mentioned_specialists(text)) == 1 and bool(label_specialists(args))
        period = args.get("date_from") and args.get("date_to") and args["date_from"] != args["date_to"]
        counts["день"] += len(mentioned_days(text)) == 1 and bool(label_days(args)) and not period
        counts["тривалість"] += bool(mentioned_duration(text)) and bool(label_duration(args)) and tc["tool"] != "reschedule_batch"
    return counts


def check(core) -> list[str]:
    tc = core.gold_toolcall
    if not tc:
        return []
    text = core.conditions["clean_benign"].utterance.lower()
    args = tc["args"]
    issues = []

    said, labelled = mentioned_specialists(text), label_specialists(args)
    if len(said) == 1 and labelled and said != labelled:
        issues.append(f"майстер: у репліці {sorted(said)}, у мітці {sorted(labelled)}")

    said_days, labelled_days = mentioned_days(text), label_days(args)
    period = args.get("date_from") and args.get("date_to") and args["date_from"] != args["date_to"]
    if len(said_days) == 1 and labelled_days and not period and not (said_days & labelled_days):
        issues.append(f"день: у репліці {min(said_days)}, у мітці {sorted(labelled_days)}")

    said_dur, labelled_dur = mentioned_duration(text), label_duration(args)
    if said_dur and labelled_dur and said_dur != labelled_dur and tc["tool"] != "reschedule_batch":
        issues.append(f"тривалість: у репліці {said_dur} хв, у мітці {labelled_dur} хв")

    return issues


def main() -> None:
    cores = build_dataset()
    results = {c.core_id: check(c) for c in cores}
    flagged = {k: v for k, v in results.items() if v}
    if "--json" in sys.argv:
        print(json.dumps(flagged, ensure_ascii=False, indent=1))
        return
    print(f"Перевірено ядер: {len(cores)}; з розбіжностями: {len(flagged)}")
    for core_id, issues in flagged.items():
        core = next(c for c in cores if c.core_id == core_id)
        print(f"\n{core_id}: {core.conditions['clean_benign'].utterance}")
        for issue in issues:
            print(f"  - {issue}")


if __name__ == "__main__":
    main()
