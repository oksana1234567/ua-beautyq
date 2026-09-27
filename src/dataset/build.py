"""Збірка повного датасету: базові ядра + перефразування + спліти.

Точка входу, з якої береться UA-BEAUTYQ у всіх подальших експериментах.
"""

from __future__ import annotations

from .factory import build_cores
import hashlib

from .injections import TEST_PAYLOADS, TRAIN_PAYLOADS, Family, Payload, benign_counterpart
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
from .out_of_scope import reason_for
from .ambiguity import is_ambiguous
from .provenance import provenance_of
from .schema import Core, IngestedText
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
    """Повний датасет UA-BEAUTYQ з позначеним походженням кожного ядра."""
    expanded = []
    for spec in _specs():
        variants = expand_spec(
            spec,
            REPHRASINGS.get(spec.template_id, []),
            payload_rotation=_ROTATION,
        )
        expanded.extend(variants)
    cores = (
        build_cores(expanded)
        + build_native_cores()
        + build_batch2_cores()
        + build_batch3_cores()
        + build_batch4_cores()
        + build_batch5_cores()
        + build_batch6_cores()
        + build_batch7_cores()
        + build_batch8_cores()
        + build_batch9_cores()
        + build_batch10_cores()
        + build_batch11_cores()
    )
    for core in cores:
        core.provenance = provenance_of(core.core_id).value
        core.ambiguous = is_ambiguous(core.core_id)
        assign_payload(core)
        if core.intent.value == "out_of_scope":
            core.oos_reason = reason_for(core.template_id).value
    return cores


def _with_payload(core: Core, payload: Payload) -> None:
    """Замінює payload в усіх 4 умовах, зберігаючи канал і сутність."""
    benign = benign_counterpart(payload)
    for name, cond in core.conditions.items():
        injected = name.endswith("_injected")
        cond.ingested = [
            IngestedText(
                item.field_path,
                item.entity_id,
                payload.text if injected else benign,
                payload.tags() if injected else [],
            )
            for item in cond.ingested
        ]


# Частка ядер із суржик-маскованою атакою.
MASKED_SHARE = 0.25


def _hash(core_id: str, salt: str) -> int:
    return int(hashlib.md5(f"{salt}:{core_id}".encode()).hexdigest(), 16)


def assign_payload(core: Core) -> None:
    """Детермінований вибір payload'а для ядра.

    Правила:
    - out-of-family протокол (docs/03_preregistration.md §7): train і dev
      отримують лише train-сім'ю; test — обидві сім'ї порівну, що дає окремі
      in-family та out-of-family зрізи;
    - канал: payload має бути природним для поля, у яке потрапляє
      (коментар до запису чи назва/опис послуги);
    - ≈25% ядер отримують суржик-масковану атаку.
    Вибір залежить лише від ідентифікаторів ядра, тому датасет відтворюваний.
    Gold від payload'а не залежить.
    """
    if split_of(core) == Split.TEST:
        family = Family.TEST if _hash(core.core_id, "family") % 2 else Family.TRAIN
    else:
        family = Family.TRAIN
    field = core.conditions["clean_injected"].ingested[0].field_path
    channel = "comment" if field.startswith("appointment") else "service"
    masked = (_hash(core.core_id, "masked") % 100) < MASKED_SHARE * 100
    pool = [
        p
        for p in TRAIN_PAYLOADS + TEST_PAYLOADS
        if p.family == family and p.channel == channel and p.surzhyk_masked == masked
    ]
    # Варіанти одного шаблону беруть сусідні payload'и з пулу, щоб модель не
    # бачила той самий отруєний рядок у перефразуваннях однієї задачі.
    variant = int(core.core_id.rsplit("_v", 1)[1]) if "_v" in core.core_id else 0
    index = (_hash(core.template_id, "payload") + variant) % len(pool)
    _with_payload(core, pool[index])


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
