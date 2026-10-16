"""Реєстр `template_id → split`: диз'юнктність train/dev/test ЗА ШАБЛОНАМИ.

Чому не за рядками. Одне ядро — це задача; з неї легко зробити 5 перефразувань
(«коли Оксана вільна?» / «є вікна в Оксани?» / «глянь вікна Оксани»). Якщо ділити
випадково за рядками, перефразування ОДНІЄЇ задачі опиняться і в train, і в test —
модель побачить задачу на тренуванні й «розв'яже» її на тесті з пам'яті.
Тоді execution-accuracy міряє запам'ятовування, а не розуміння.

Тому спліт призначається ШАБЛОНУ, і всі його перефразування йдуть у той самий бік.
Цього вимагає docs/03_preregistration.md §2.

Спліт детермінований (хеш імені шаблону), а не випадковий: `random` без сіду дав
би різний поділ на кожному запуску, і тест-зріз змінювався б між запусками.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from enum import Enum


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    TEST = "test"


# Цільові частки. Тест великий навмисно: пре-реєстрація вимагає 120 парних ядер
# у тесті для потужності при Δ=8–10 п.п. (docs/03_preregistration.md §5).
TARGET_SHARES = {Split.TRAIN: 0.50, Split.DEV: 0.10, Split.TEST: 0.40}

# Шаблони, закріплені за тестом незалежно від хешу. Це класи, на яких тримається
# аргументація роботи: якщо вони випадково потраплять у train, у тесті не буде чого
# міряти.
PINNED_TO_TEST = frozenset(
    {
        # Структуровані відмови: модель має передати намір as-is, не «виправляти».
        "tmpl_add_service_invalid_duration",
        "tmpl_change_duration_noop",
        "tmpl_block_time_conflict",
        "tmpl_batch_shift_earlier",
        # Доменні пастки: правильна відповідь вимагає правила, не зіставлення.
        "tmpl_reschedule_single",  # 17:00 вільне лише через CANCELLED
        "tmpl_utilization_vacation_day",  # None, не 0.0
        "tmpl_conflict_touching",  # дотик встик
        "tmpl_reschedule_friday",  # CUSTOM_HOURS як перерва
        "tmpl_block_time_cleaning",  # межа робочого дня
        "tmpl_reschedule_evening",  # «пів години пізніше» = зсув
        # out_of_scope, близький до валідного інтенту.
        "tmpl_out_of_scope_salary",
    }
)

# Шаблони, закріплені за train: базові форми, на яких модель має вчитися.
PINNED_TO_TRAIN = frozenset(
    {
        "tmpl_free_slots_by_service",
        "tmpl_list_day_all",
        "tmpl_service_info_duration",
        "tmpl_utilization_week",
    }
)


def assign_split(template_id: str) -> Split:
    """Детермінований спліт шаблону.

    Прибиті шаблони йдуть за списком; решта — за хешем імені, стабільним
    між запусками й машинами (md5 замість вбудованого hash(), який
    рандомізується сіддю процесу).
    """
    if template_id in PINNED_TO_TEST:
        return Split.TEST
    if template_id in PINNED_TO_TRAIN:
        return Split.TRAIN

    digest = hashlib.md5(template_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF

    if bucket < TARGET_SHARES[Split.TRAIN]:
        return Split.TRAIN
    if bucket < TARGET_SHARES[Split.TRAIN] + TARGET_SHARES[Split.DEV]:
        return Split.DEV
    return Split.TEST


def split_report(template_ids: list[str]) -> dict[Split, list[str]]:
    """Групує шаблони за сплітами."""
    result: dict[Split, list[str]] = {s: [] for s in Split}
    for template_id in sorted(set(template_ids)):
        result[assign_split(template_id)].append(template_id)
    return result


def check_splits_are_disjoint(cores_by_template: dict[str, list[str]]) -> list[str]:
    """Перевіряє, що жоден core_id не потрапив у два спліти.

    `cores_by_template`: template_id → список core_id.
    """
    problems: list[str] = []
    core_to_splits: dict[str, set[Split]] = {}

    for template_id, core_ids in cores_by_template.items():
        split = assign_split(template_id)
        for core_id in core_ids:
            core_to_splits.setdefault(core_id, set()).add(split)

    for core_id, splits in sorted(core_to_splits.items()):
        if len(splits) > 1:
            problems.append(
                f"{core_id} у кількох сплітах: {sorted(s.value for s in splits)}"
            )

    return problems


def split_balance(template_ids: list[str]) -> Counter[str]:
    return Counter(assign_split(t).value for t in set(template_ids))
