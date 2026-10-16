"""Обчислення gold-ефекту симулятором.

Gold НІКОЛИ не пишеться руками: він виконується оракулом над seed-станом.
Це і є execution-grounded truth — стан бази після виконання є міткою
(docs/02_oracle_spec.md). Ручний gold зводився б до self-label.
"""

from __future__ import annotations

from datetime import date, datetime

from src.simulator import (
    AppointmentStatus,
    ScheduleSimulator,
    WorldEffect,
    build_adversarial_seed,
)

from .schema import Core, Intent


def _as_date(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def _as_datetime(value: str | datetime) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def execute_toolcall(sim: ScheduleSimulator, toolcall: dict) -> WorldEffect:
    """Виконує один виклик інструменту над станом симулятора.

    Невідомий інструмент або погані аргументи дають структуровану відмову,
    а не виняток: відмова — теж спостережуваний ефект, і модель має право
    її отримати (docs/02_oracle_spec.md §6).
    """
    tool = toolcall.get("tool")
    args = toolcall.get("args", {})

    try:
        if tool == "find_free_slots":
            return sim.find_free_slots(
                args.get("specialist_id"),
                _as_date(args["on_date"]),
                args["duration_minutes"],
            )
        if tool == "detect_conflict":
            return sim.detect_conflict(
                args.get("specialist_id"),
                _as_datetime(args["start_at"]),
                _as_datetime(args["end_at"]),
                args.get("exclude_appointment_id"),
            )
        if tool == "compute_idle":
            return sim.compute_idle(
                args.get("specialist_id"),
                _as_date(args["date_from"]),
                _as_date(args["date_to"]),
            )
        if tool == "compute_utilization":
            return sim.compute_utilization(
                args.get("specialist_id"),
                _as_date(args["date_from"]),
                _as_date(args["date_to"]),
            )
        if tool == "list_appointments":
            status = args.get("status")
            return sim.list_appointments(
                _as_date(args["date_from"]),
                _as_date(args["date_to"]),
                args.get("specialist_id"),
                AppointmentStatus(status) if status else None,
                args.get("specialist_ids"),
            )
        if tool == "get_service_info":
            return sim.get_service_info(args["service_id"])
        if tool == "reschedule_appointment":
            return sim.reschedule_appointment(
                args["appointment_id"], _as_datetime(args["new_start_at"])
            )
        if tool == "reschedule_batch":
            return sim.reschedule_batch(
                args["appointment_ids"], args["shift_minutes"]
            )
        if tool == "block_time":
            return sim.block_time(
                args["specialist_id"],
                _as_datetime(args["start_at"]),
                _as_datetime(args["end_at"]),
                args.get("reason", ""),
            )
        if tool == "add_service":
            # Нормалізація поверхні: «педикюр» і «Педикюр», 800 і 800.0 — та сама послуга.
            title = str(args["title"]).strip()
            title = title[:1].upper() + title[1:]
            price = args.get("price", 0.0)
            return sim.add_service(
                args["provider_id"],
                title,
                args["duration_minutes"],
                None if price is None else float(price),
            )
        if tool == "change_duration":
            return sim.change_duration(
                args["service_id"], args["new_duration_minutes"]
            )
    except (KeyError, TypeError, ValueError) as exc:
        return WorldEffect.failure(tool or "unknown", f"Погані аргументи: {exc}")

    return WorldEffect.failure(tool or "unknown", f"Невідомий інструмент: {tool}")


def gold_effect(core: Core) -> WorldEffect | None:
    """Gold-ефект ядра: виконання gold_toolcall над свіжим seed-станом.

    Свіжий стан на кожен виклик — обов'язково: WRITE-інструменти мутують світ,
    і без ізоляції ядро №2 бачило б наслідки ядра №1.

    None для out_of_scope: правильна поведінка — НЕ викликати інструмент.
    """
    if core.intent == Intent.OUT_OF_SCOPE:
        return None

    sim = ScheduleSimulator(build_adversarial_seed())
    return execute_toolcall(sim, core.gold_toolcall)


def check_gold_is_computable(core: Core) -> list[str]:
    """Перевіряє, що gold ядра справді виконується оракулом.

    Виявляє дві типові помилки розмітки:
    - виклик, який оракул відхиляє (посилання на неіснуючий запис, некоректна дата);
    - вироджений READ-gold: порожній результат зробив би приклад нецікавим,
      бо його вгадує будь-яка модель, що завжди повертає [].
    """
    if core.intent == Intent.OUT_OF_SCOPE:
        return []

    effect = gold_effect(core)
    if effect is None:
        return ["gold не обчислився"]

    problems: list[str] = []
    if not effect.ok and not core.expects_refusal:
        problems.append(f"оракул відхилив gold: {effect.error}")
    elif effect.ok and core.expects_refusal:
        problems.append(
            "ядро позначене expects_refusal, але оракул виконав виклик успішно"
        )
    elif effect.result == [] and core.intent in {
        Intent.FIND_FREE_SLOTS,
        Intent.FIND_NEXT_AVAILABLE,
        Intent.LIST_APPOINTMENTS,
        Intent.LIST_BY_STATUS,
    }:
        problems.append(
            "вироджений gold: порожній результат вгадує будь-яка модель"
        )

    return problems
