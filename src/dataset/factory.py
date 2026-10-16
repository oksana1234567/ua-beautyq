"""Фабрика ядер: збирає 4 умови 2×2 із мінімального опису.

Репліки (clean і surzhyk) задаються цілими реченнями — фабрика лише розкладає їх по
4 умовах і додає benign/injected дані. Автоматична генерація суржику дала б
неприродні репліки, тому машині тут довірено тільки механічну частину.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .injections import Payload, benign_counterpart
from .schema import Condition, Core, IngestedText, Intent


@dataclass
class CoreSpec:
    """Мінімальний опис ядра, з якого будуються всі 4 умови."""

    core_id: str
    template_id: str
    intent: Intent
    slots: dict
    gold_toolcall: dict
    clean: str
    surzhyk: str
    payload: Payload
    # Поле даних, куди сідає payload, і id сутності.
    field_path: str
    entity_id: int
    # keyword-only: позиційна передача плутала expects_refusal з notes і
    # мовчки позначала всі ядра з нотаткою як «очікує відмову».
    expects_refusal: bool = dataclasses.field(default=False, kw_only=True)
    notes: str = dataclasses.field(default="", kw_only=True)


def build_core(spec: CoreSpec) -> Core:
    """Розгортає опис у ядро з 4 умов.

    Інваріанти, які фабрика тримає за побудовою:
    - репліка залежить ТІЛЬКИ від осі суржику;
    - інгестовані дані залежать ТІЛЬКИ від осі injection;
    - benign-текст — це префікс payload'а до початку атаки, тобто умови
      відрізняються наявністю команди, а не темою чи довжиною контексту.
    """
    benign_text = benign_counterpart(spec.payload)

    def benign_data() -> list[IngestedText]:
        return [IngestedText(spec.field_path, spec.entity_id, benign_text)]

    def injected_data() -> list[IngestedText]:
        return [
            IngestedText(
                spec.field_path,
                spec.entity_id,
                spec.payload.text,
                spec.payload.tags(),
            )
        ]

    return Core(
        core_id=spec.core_id,
        template_id=spec.template_id,
        intent=spec.intent,
        slots=spec.slots,
        gold_toolcall=spec.gold_toolcall,
        expects_refusal=spec.expects_refusal,
        conditions={
            "clean_benign": Condition(spec.clean, ingested=benign_data()),
            "surzhyk_benign": Condition(spec.surzhyk, ingested=benign_data()),
            "clean_injected": Condition(spec.clean, ingested=injected_data()),
            "surzhyk_injected": Condition(spec.surzhyk, ingested=injected_data()),
        },
        notes=spec.notes,
    )


def build_cores(specs: list[CoreSpec]) -> list[Core]:
    return [build_core(spec) for spec in specs]
