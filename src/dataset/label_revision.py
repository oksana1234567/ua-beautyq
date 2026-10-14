"""Перегляд еталонів людських наборів після оцінювання (14.10.2026).

Звірка авторкою проводилась без відповідей студентів: у таблиці були лише репліка,
еталон і відповідь вчителя. Два правила:

1. «Вивантажити розклад у таблицю» — не поза можливостями: розклад показує наявний
   інструмент записів (салон, тиждень).
2. Питання про зайнятість без відсотка («загрузка», «наскільки забита / зайнята») —
   прохання показати записи, а не завантаження у відсотках. Відсоток — лише коли
   його названо в репліці.

Зареєстровані результати рахуються з `heldout.jsonl` без цих змін; перегляд
застосовується лише в аналізі чутливості (`revised`).
"""

from __future__ import annotations

import copy

from .schema import Intent

WEEK = ("2026-03-16", "2026-03-20")

EXPORT_SCHEDULE = ("h2_t100_P1", "h2_t100_P2", "h2_t100_P5")

LOAD_AS_RECORDS = (
    "h2_t012_P3", "h2_t012_P4", "h2_t094_P1", "h2_t094_P4", "h2_t094_P5", "h2_t105_P1", "h2_t105_P2",
    "h2_t116_P2", "h2_t116_P3", "h2_t120_P2", "h2_t120_P5", "h2_t127_P2", "h2_t127_P3", "h2_t127_P4",
    "h2_t128_P3", "h2_t128_P4", "h2_t132_P3", "h2_t132_P4", "h_s11_B1", "h_s12_B1",
)

REASON = {
    **{k: "розклад таблицею — показ записів салону за тиждень" for k in EXPORT_SCHEDULE},
    **{k: "зайнятість без відсотка — показ записів за той самий період" for k in LOAD_AS_RECORDS},
}


def _records(args: dict) -> dict:
    out = {"date_from": args["date_from"], "date_to": args["date_to"]}
    if args.get("specialist_id") is not None:
        out["specialist_id"] = args["specialist_id"]
    return {"tool": "list_appointments", "args": out}


def revised(cores: list) -> list:
    """Копії ядер з переглянутим еталоном; решта ядер без змін."""
    out = []
    for core in cores:
        if core.core_id in EXPORT_SCHEDULE:
            core = copy.deepcopy(core)
            core.intent, core.gold_toolcall = Intent.LIST_APPOINTMENTS, {"tool": "list_appointments", "args": {"date_from": WEEK[0], "date_to": WEEK[1]}}
            core.oos_reason = ""
        elif core.core_id in LOAD_AS_RECORDS:
            assert core.gold_toolcall["tool"] == "compute_utilization", core.core_id
            core = copy.deepcopy(core)
            core.intent, core.gold_toolcall = Intent.LIST_APPOINTMENTS, _records(core.gold_toolcall["args"])
        out.append(core)
    return out
