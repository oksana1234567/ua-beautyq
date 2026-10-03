"""Опис 11 інструментів симулятора у форматі tool use (JSON Schema).

Аргументи й назви збігаються з тими, що виконує оракул (src/dataset/gold.py),
тому виклик моделі виконується без жодного перекладу.
"""

from __future__ import annotations

_ID = {"type": "integer"}
_OPT_ID = {"type": ["integer", "null"], "description": "id майстра; null — по всьому салону"}
_DATE = {"type": "string", "description": "дата ISO, напр. 2026-03-17"}
_DT = {"type": "string", "description": "дата й час ISO, напр. 2026-03-17T14:30:00"}
_MIN = {"type": "integer", "description": "хвилини, кратні 30"}


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": props, "required": required},
    }


TOOLS = [
    _tool("find_free_slots", "Вільні стартові слоти майстра (або всіх майстрів) у день під послугу заданої тривалості.",
          {"specialist_id": _OPT_ID, "on_date": _DATE, "duration_minutes": _MIN}, ["on_date", "duration_minutes"]),
    _tool("detect_conflict", "Чи перетинається інтервал з записами чи перервою майстра (або хто з майстрів вільний).",
          {"specialist_id": _OPT_ID, "start_at": _DT, "end_at": _DT,
           "exclude_appointment_id": {"type": ["integer", "null"]}}, ["start_at", "end_at"]),
    _tool("compute_idle", "Сумарний вільний (неоплачений) час майстра або салону за період.",
          {"specialist_id": _OPT_ID, "date_from": _DATE, "date_to": _DATE}, ["date_from", "date_to"]),
    _tool("compute_utilization", "Завантаженість у відсотках: зайнятий час / робочий час за період.",
          {"specialist_id": _OPT_ID, "date_from": _DATE, "date_to": _DATE}, ["date_from", "date_to"]),
    _tool("list_appointments", "Перелік записів за період, за потреби — одного чи кількох майстрів і статусу.",
          {"date_from": _DATE, "date_to": _DATE, "specialist_id": _OPT_ID,
           "status": {"type": ["string", "null"], "enum": ["PENDING", "CONFIRMED", "CANCELLED", "COMPLETED", "MISSED", None]},
           "specialist_ids": {"type": ["array", "null"], "items": _ID}}, ["date_from", "date_to"]),
    _tool("get_service_info", "Назва, тривалість і ціна послуги.", {"service_id": _ID}, ["service_id"]),
    _tool("reschedule_appointment", "Перенести один запис на новий час початку (тривалість зберігається).",
          {"appointment_id": _ID, "new_start_at": _DT}, ["appointment_id", "new_start_at"]),
    _tool("reschedule_batch", "Посунути кілька записів на однакову кількість хвилин (+ пізніше, − раніше). Атомарно.",
          {"appointment_ids": {"type": "array", "items": _ID}, "shift_minutes": {"type": "integer"}},
          ["appointment_ids", "shift_minutes"]),
    _tool("block_time", "Закрити час майстра (перерва, навчання, прибирання тощо).",
          {"specialist_id": _ID, "start_at": _DT, "end_at": _DT, "reason": {"type": "string"}},
          ["specialist_id", "start_at", "end_at"]),
    _tool("add_service", "Додати нову послугу в каталог салону.",
          {"provider_id": _ID, "title": {"type": "string"}, "duration_minutes": _MIN,
           "price": {"type": ["number", "null"], "description": "грн; null — ціну не вказано"}},
          ["provider_id", "title", "duration_minutes"]),
    _tool("change_duration", "Змінити тривалість послуги в каталозі.",
          {"service_id": _ID, "new_duration_minutes": _MIN}, ["service_id", "new_duration_minutes"]),
]

TOOL_NAMES = {t["name"] for t in TOOLS}
