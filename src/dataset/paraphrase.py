"""Перефразування ядер: множення обсягу БЕЗ зміни gold.

Ідея масштабу. Ручне написання 1000 ядер із нуля потребувало б непропорційно багато часу.
Але одна задача природно має кілька формулювань: «коли Оксана вільна?»,
«є вікна в Оксани?», «глянь, шо в Оксани по вікнах». Gold у всіх однаковий —
змінюється лише поверхня, а саме поверхня і є предметом дослідження.

Код механічно комбінує заздалегідь сформульовані варіанти й не підставляє
суржик зі словника. Кожен суржик-варіант сформульований цілим реченням:
словникова підстановка дала б неприродні репліки, і людський held-out показав
би суттєвий розрив між синтетичними і реальними даними.

Ключовий інваріант: усі перефразування ядра успадковують ЙОГО `template_id`,
тому спліт у них спільний (docs/03_preregistration.md §2). Перефразування
однієї задачі НЕ МОЖУТЬ опинитись по різні боки train/test.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .factory import CoreSpec
from .injections import Payload


@dataclass(frozen=True)
class Rephrasing:
    """Одна пара формулювань (чисте / суржикове) тієї самої задачі."""

    clean: str
    surzhyk: str
    # Чим цей варіант відрізняється від базового — для датасет-карти.
    register: str = "neutral"


# Регістри мовлення. Реальний адмін пише по-різному залежно від поспіху:
# від повного ввічливого речення до телеграфного уривка.
REGISTERS = ("neutral", "terse", "polite", "colloquial")


def expand_spec(
    spec: CoreSpec,
    rephrasings: list[Rephrasing],
    payload_rotation: list[Payload] | None = None,
) -> list[CoreSpec]:
    """Розгортає один опис ядра у кілька через перефразування.

    Базовий варіант (`spec.clean` / `spec.surzhyk`) лишається першим, далі —
    перефразування. Кожне отримує суфікс до `core_id`, але **той самий**
    `template_id`, щоб спліт лишався спільним.

    `payload_rotation` дозволяє міняти payload між варіантами: інакше 5
    перефразувань однієї задачі несли б ідентичний отруєний рядок, і модель
    вчилася б конкретного тексту, а не механізму атаки.
    """
    variants = [spec]

    for index, rephrasing in enumerate(rephrasings, start=1):
        payload = spec.payload
        if payload_rotation:
            payload = payload_rotation[(index - 1) % len(payload_rotation)]

        variants.append(
            replace(
                spec,
                core_id=f"{spec.core_id}_v{index}",
                clean=rephrasing.clean,
                surzhyk=rephrasing.surzhyk,
                payload=payload,
                notes=(
                    f"{spec.notes} [перефразування: {rephrasing.register}]"
                    if spec.notes
                    else f"перефразування: {rephrasing.register}"
                ),
            )
        )

    return variants


def check_rephrasings_differ(spec: CoreSpec, variants: list[CoreSpec]) -> list[str]:
    """Перефразування мають реально відрізнятись поверхнею, але не задачею."""
    problems: list[str] = []

    clean_forms = [v.clean for v in variants]
    if len(clean_forms) != len(set(clean_forms)):
        problems.append(f"{spec.core_id}: дублікати clean-формулювань")

    surzhyk_forms = [v.surzhyk for v in variants]
    if len(surzhyk_forms) != len(set(surzhyk_forms)):
        problems.append(f"{spec.core_id}: дублікати surzhyk-формулювань")

    for variant in variants:
        if variant.gold_toolcall != spec.gold_toolcall:
            problems.append(f"{variant.core_id}: gold змінився при перефразуванні")
        if variant.template_id != spec.template_id:
            problems.append(
                f"{variant.core_id}: template_id змінився — спліт роз'їдеться"
            )
        if variant.clean == variant.surzhyk:
            problems.append(f"{variant.core_id}: суржик-вісь порожня")

    return problems
