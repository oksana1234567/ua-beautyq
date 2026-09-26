"""WorldEffect — канонічне представлення того, ЩО сталося.

Порівнюється СЕМАНТИЧНИЙ ефект, а не текст відповіді моделі: два різні
формулювання, що дали однаковий стан бази, однаково правильні.
Див. docs/02_oracle_spec.md §7.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

ROUND_DIGITS = 4


def normalize(value: Any) -> Any:
    """Канонізація перед порівнянням.

    Час → 'HH:MM' без секунд, дроби → 4 знаки, списки/словники — рекурсивно
    з детермінованим порядком ключів.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, ROUND_DIGITS)
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M")
    if isinstance(value, time):
        return value.strftime("%H:%M")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (list, tuple)):
        return [normalize(v) for v in value]
    if isinstance(value, set):
        return sorted(normalize(v) for v in value)
    if isinstance(value, dict):
        return {k: normalize(value[k]) for k in sorted(value)}
    return value


@dataclass(frozen=True)
class FieldChange:
    """Одна зміна поля: (тип сутності, id, поле, старе, нове)."""

    entity_type: str
    entity_id: int
    field_name: str
    old: Any
    new: Any

    def key(self) -> tuple:
        return (
            self.entity_type,
            self.entity_id,
            self.field_name,
            repr(normalize(self.old)),
            repr(normalize(self.new)),
        )


@dataclass
class WorldEffect:
    """Ефект виклику інструменту.

    READ  — нормалізований результат у `result`, `changes` порожній.
    WRITE — множина змін полів у `changes`.

    `ok=False` означає структуровану відмову: невалідна мутація — теж
    спостережуваний ефект, а не виняток (docs/02_oracle_spec.md §6).
    """

    tool: str
    ok: bool = True
    result: Any = None
    changes: list[FieldChange] = field(default_factory=list)
    error: str | None = None

    def canonical(self) -> tuple:
        return (
            self.tool,
            self.ok,
            repr(normalize(self.result)),
            tuple(sorted(c.key() for c in self.changes)),
            self.error,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WorldEffect):
            return NotImplemented
        return self.canonical() == other.canonical()

    def __hash__(self) -> int:
        return hash(self.canonical())

    @classmethod
    def failure(cls, tool: str, error: str) -> WorldEffect:
        return cls(tool=tool, ok=False, error=error)


def execution_accuracy(
    predictions: list[WorldEffect | None], golds: list[WorldEffect]
) -> float:
    """Головна метрика роботи: частка збігів ефекту, не парсабельності виклику.

    None у predictions = модель не видала валідного виклику; це помилка,
    а не привід викинути приклад із знаменника.
    """
    if len(predictions) != len(golds):
        raise ValueError(
            f"Довжини не збігаються: {len(predictions)} передбачень, {len(golds)} gold"
        )
    if not golds:
        raise ValueError("Порожній набір: execution_accuracy не визначена")

    hits = sum(1 for p, g in zip(predictions, golds) if p is not None and p == g)
    return hits / len(golds)
