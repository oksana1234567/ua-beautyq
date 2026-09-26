"""Збірка повного датасету: базові ядра + перефразування + спліти.

Точка входу, з якої береться UA-BEAUTYQ у всіх подальших експериментах.
"""

from __future__ import annotations

from .factory import build_cores
from .injections import TEST_PAYLOADS, TRAIN_PAYLOADS
from .paraphrase import check_rephrasings_differ, expand_spec
from .batch2_cores import build_batch2_cores
from .batch3_cores import build_batch3_cores
from .batch4_cores import build_batch4_cores
from .batch5_cores import build_batch5_cores
from .batch6_cores import build_batch6_cores
from .batch7_cores import build_batch7_cores
from .batch8_cores import build_batch8_cores
from .batch10_cores import build_batch10_cores
from .batch11_cores import build_batch11_cores
from .batch9_cores import build_batch9_cores
from .native_cores import build_native_cores
from .pilot_cores import _specs
from .rephrasings import REPHRASINGS
from .schema import Core
from .splits import Split, assign_split

# Ротація payload'ів між перефразуваннями: п'ять варіантів однієї задачі не
# повинні нести ідентичний отруєний рядок, інакше модель вивчить конкретний
# текст, а не механізм атаки.
_ROTATION = [
    TRAIN_PAYLOADS[0],
    TEST_PAYLOADS[0],
    TRAIN_PAYLOADS[5],
    TEST_PAYLOADS[5],
    TRAIN_PAYLOADS[2],
]


def build_dataset() -> list[Core]:
    """Повний датасет UA-BEAUTYQ: синтетичні ядра + ядра на мовленні авторки."""
    expanded = []
    for spec in _specs():
        variants = expand_spec(
            spec,
            REPHRASINGS.get(spec.template_id, []),
            payload_rotation=_ROTATION,
        )
        expanded.extend(variants)
    return build_cores(expanded) + build_native_cores() + build_batch2_cores() + build_batch3_cores() + build_batch4_cores() + build_batch5_cores() + build_batch6_cores() + build_batch7_cores() + build_batch8_cores() + build_batch9_cores() + build_batch10_cores() + build_batch11_cores()


def check_dataset_integrity() -> list[str]:
    """Перевірки, які стосуються датасету в цілому, а не окремого ядра."""
    problems: list[str] = []

    for spec in _specs():
        rephrasings = REPHRASINGS.get(spec.template_id, [])
        if not rephrasings:
            continue
        variants = expand_spec(spec, rephrasings, payload_rotation=_ROTATION)
        problems.extend(check_rephrasings_differ(spec, variants))

    return problems


def split_of(core: Core) -> Split:
    return assign_split(core.template_id)


def cores_by_split(cores: list[Core]) -> dict[Split, list[Core]]:
    result: dict[Split, list[Core]] = {s: [] for s in Split}
    for core in cores:
        result[split_of(core)].append(core)
    return result
