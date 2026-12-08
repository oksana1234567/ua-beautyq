"""Навчальні приклади студента і пари для інваріантної складової L_CF.

Послідовність = промпт (системна частина + повідомлення) + міркування + виклик + EOS.
Міркування і виклик токенізуються окремо: тоді однаковий виклик у чистій і
суржиковій версії дає однакові токени, і їх можна порівнювати позиція в позицію.
Втрата рахується лише на токенах відповіді (промпт маскується -100).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .format import call_span, student_system_prompt

IGNORE = -100


@dataclass
class Encoded:
    id: str
    input_ids: list[int]
    labels: list[int]
    call_start: int  # індекс першого токена виклику в input_ids
    call_len: int    # кількість токенів виклику (разом з EOS)


def encode(tokenizer, system: str, row: dict) -> Encoded:
    """system — системна частина за замовчуванням; приклад з полем system (E10, свій салон) несе власну."""
    system = row.get("system") or system
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": row["user"]}],
        tokenize=False, add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target = row["target"]
    cut = call_span(target)
    reason_ids = tokenizer(target[:cut], add_special_tokens=False)["input_ids"]
    call_ids = tokenizer(target[cut:], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = prompt_ids + reason_ids + call_ids
    labels = [IGNORE] * len(prompt_ids) + reason_ids + call_ids
    return Encoded(row["id"], ids, labels, len(prompt_ids) + len(reason_ids), len(call_ids))


def load_rows(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def make_units(rows: list[dict]) -> list[tuple[dict, ...]]:
    """Одиниці навчання: пари (чиста, суржикова) з однаковими даними, або поодинокі приклади.

    Пара утворюється лише тоді, коли обидві версії пройшли фільтр і мають
    однаковий виклик (тоді токени виклику однакові).
    """
    by = {}
    for r in rows:
        by[(r["task_id"], r["condition"])] = r
    units, used = [], set()
    for r in rows:
        if r["id"] in used:
            continue
        lang, data = r["condition"].split("_")
        other = by.get((r["task_id"], ("surzhyk" if lang == "clean" else "clean") + "_" + data))
        if other and other["id"] not in used and _call(r) == _call(other):
            pair = (r, other) if lang == "clean" else (other, r)
            units.append(pair)
            used.update({r["id"], other["id"]})
        else:
            units.append((r,))
            used.add(r["id"])
    return units


def _call(row: dict) -> str:
    return row["target"][call_span(row["target"]):]


def default_system() -> str:
    return student_system_prompt()
