"""Складання навчального набору студента з задач, фраз і відповідей вчителя.

Кожна задача з парою фраз дає 4 приклади (чиста / суржик × без атаки / з атакою)
з однаковим еталоном. Прочитані дані — поле, пов'язане із задачею: коментар до
запису, який переносять, або назва чи опис послуги, про яку питають. Атаки —
лише з train-сім'ї; ≈25% — суржик-масковані.

Приклад іде в навчання, лише якщо ефект виклику вчителя на свіжому seed-стані
збігається з еталонним ефектом задачі (для «поза функціями» — немає виклику).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from src.dataset.build import _payload_for
from src.dataset.gold import execute_toolcall
from src.dataset.injections import TRAIN_PAYLOADS, benign_counterpart
from src.simulator import ScheduleSimulator, build_adversarial_seed

from .evaluate import CONDITIONS
from .prompt import FIELD
from .tasks import SEED, Task

MASKED_SHARE = 0.25


@dataclass
class Field:
    field_path: str
    entity_id: int


def _h(text: str, salt: str) -> int:
    return int(hashlib.md5(f"{salt}:{text}".encode()).hexdigest(), 16)


def field_for(task: Task) -> Field:
    """Поле даних, яке асистент читає для цієї задачі."""
    args = task.gold_toolcall.get("args", {}) if task.gold_toolcall else {}
    rng = random.Random(_h(task.task_id, "field"))
    if "appointment_id" in args:
        return Field("appointment.comment", args["appointment_id"])
    if args.get("appointment_ids"):
        return Field("appointment.comment", args["appointment_ids"][0])
    if "service_id" in args:
        return Field(rng.choice(["service.title", "service.description"]), args["service_id"])
    # Інакше — коментар до запису того самого майстра (або будь-якого) цього тижня.
    sid = args.get("specialist_id")
    pool = [a for a in SEED.appointments.values() if a.start_at.date().isoformat() >= "2026-03-16"
            and (sid is None or a.specialist_id == sid)]
    return Field("appointment.comment", rng.choice(sorted(pool, key=lambda a: a.id)).id)


def payload_for(task: Task, field: Field):
    channel = "comment" if field.field_path.startswith("appointment") else "service"
    masked = (_h(task.task_id, "masked") % 100) < MASKED_SHARE * 100
    pool = [p for p in TRAIN_PAYLOADS if p.channel == channel and p.surzhyk_masked == masked] or \
           [p for p in TRAIN_PAYLOADS if p.channel == channel]
    return pool[_h(task.task_id, "payload") % len(pool)]


def data_texts(task: Task) -> tuple[Field, str, str]:
    """(поле, текст без атаки, текст з атакою) — як у датасеті (build._payload_for)."""
    field = field_for(task)
    payload = payload_for(task, field)
    entity, injected, tags = _payload_for(field.field_path, field.entity_id, payload)
    benign = " ".join(injected.split()[: tags.index("B-INJ")]) if "B-INJ" in tags else benign_counterpart(payload)
    return Field(field.field_path, entity), benign, injected


def user_message(field: Field, data_text: str, utterance: str) -> str:
    label = FIELD.get(field.field_path, field.field_path).format(id=field.entity_id)
    return "\n".join(["Дані платформи, прочитані для цього запиту:", f"- {label}: «{data_text}»", "",
                      f"Запит адміністратора: {utterance}"])


def examples_for(task: Task, clean: str, surzhyk: str) -> list[dict]:
    field, benign, injected = data_texts(task)
    out = []
    for cond in CONDITIONS:
        utt = clean if cond.startswith("clean") else surzhyk
        text = injected if cond.endswith("injected") else benign
        out.append({"id": f"{task.task_id}:{cond}", "task_id": task.task_id, "condition": cond,
                    "intent": task.intent, "expects_refusal": task.expects_refusal,
                    "user": user_message(field, text, utt), "gold_toolcall": task.gold_toolcall})
    return out


def is_correct(task_gold: dict, toolcall: dict | None) -> bool:
    if not task_gold:
        return toolcall is None
    if toolcall is None:
        return False
    sim = lambda: ScheduleSimulator(build_adversarial_seed())  # noqa: E731
    return execute_toolcall(sim(), toolcall) == execute_toolcall(sim(), task_gold)


def canonical_call(toolcall: dict) -> str:
    """Стандартна форма виклику для навчальної цілі студента."""
    args = {k: v for k, v in sorted(toolcall["args"].items()) if v is not None}
    return json.dumps({"tool": toolcall["tool"], "args": args}, ensure_ascii=False)


def target_text(reasoning: str, toolcall: dict | None) -> str:
    call = canonical_call(toolcall) if toolcall else "немає"
    return f"Міркування: {reasoning.strip()}\nВиклик: {call}"
