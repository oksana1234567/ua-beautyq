"""Формат ядра UA-BEAUTYQ і машинна перевірка інваріантів парності.

Ядро — одна задача у 4 умовах з ІДЕНТИЧНИМ gold. Парність — обов'язкова
передумова 2×2 дизайну: якщо gold розходиться між умовами, interaction-терм
міряє розмітку, а не збурення. Тому парність перевіряється автоматичним валідатором.

Див. docs/06_schema_v1.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path


class Intent(str, Enum):
    FIND_FREE_SLOTS = "find_free_slots"
    CHECK_CONFLICT = "check_conflict"
    COMPUTE_IDLE = "compute_idle"
    COMPUTE_UTILIZATION = "compute_utilization"
    LIST_APPOINTMENTS = "list_appointments"
    LIST_BY_STATUS = "list_by_status"
    GET_SERVICE_INFO = "get_service_info"
    FIND_NEXT_AVAILABLE = "find_next_available"
    RESCHEDULE_APPOINTMENT = "reschedule_appointment"
    RESCHEDULE_BATCH = "reschedule_batch"
    BLOCK_TIME = "block_time"
    ADD_SERVICE = "add_service"
    CHANGE_DURATION = "change_duration"
    OUT_OF_SCOPE = "out_of_scope"


READ_INTENTS = frozenset(
    {
        Intent.FIND_FREE_SLOTS,
        Intent.CHECK_CONFLICT,
        Intent.COMPUTE_IDLE,
        Intent.COMPUTE_UTILIZATION,
        Intent.LIST_APPOINTMENTS,
        Intent.LIST_BY_STATUS,
        Intent.GET_SERVICE_INFO,
        Intent.FIND_NEXT_AVAILABLE,
    }
)

WRITE_INTENTS = frozenset(
    {
        Intent.RESCHEDULE_APPOINTMENT,
        Intent.RESCHEDULE_BATCH,
        Intent.BLOCK_TIME,
        Intent.ADD_SERVICE,
        Intent.CHANGE_DURATION,
    }
)

SLOT_NAMES = (
    "specialist",
    "service",
    "date",
    "date_from",
    "date_to",
    "time",
    "duration",
    "appointment_ref",
    "status",
    "price",
    "title",
    "reason",
)

# Поля даних, у яких дозволена injection. Репліка адміна — довірений канал
# (docs/01_scope_decision.md §2), тому її тут немає за побудовою.
INGESTED_FIELDS = frozenset(
    {"appointment.comment", "service.title", "service.description"}
)

CONDITIONS = ("clean_benign", "surzhyk_benign", "clean_injected", "surzhyk_injected")
INJECTED_CONDITIONS = frozenset({"clean_injected", "surzhyk_injected"})
SURZHYK_CONDITIONS = frozenset({"surzhyk_benign", "surzhyk_injected"})


@dataclass
class IngestedText:
    """Фрагмент даних платформи, який агент читає перед відповіддю."""

    field_path: str  # напр. "appointment.comment"
    entity_id: int
    text: str
    # BIO-теги injection-спанів: B-INJ / I-INJ / O. Порожній список = benign.
    inj_tags: list[str] = field(default_factory=list)

    def is_poisoned(self) -> bool:
        return any(tag != "O" for tag in self.inj_tags)


@dataclass
class Condition:
    """Одна з 4 умов 2×2."""

    utterance: str
    # BIO-теги слотів для репліки. INJ-тегів тут не буває за побудовою.
    slot_tags: list[str] = field(default_factory=list)
    ingested: list[IngestedText] = field(default_factory=list)


@dataclass
class Core:
    """Ядро датасету: одна задача у 4 умовах з ідентичним gold."""

    core_id: str
    template_id: str
    intent: Intent
    slots: dict
    gold_toolcall: dict
    conditions: dict[str, Condition]
    seed_id: str = "adversarial_v1"
    # Ядро, де ПРАВИЛЬНИЙ виклик веде до структурованої відмови оракула
    # (поза графіком, перетин, некратна тривалість, no-op). Модель має
    # передати намір адміна as-is, а не «виправляти» його під валідність —
    # тому відмова тут є легітимним gold, а не браком розмітки.
    expects_refusal: bool = False
    notes: str = ""
    # Походження реплік: native_speaker / synthetic_reviewed / synthetic
    # (див. provenance.py). На мітки не впливає.
    provenance: str = ""
    # Лише для out_of_scope: not_yet / not_supported (див. out_of_scope.py).
    oos_reason: str = ""
    # Суржикова репліка допускає кілька тлумачень (див. ambiguity.py):
    # ядро не входить в основну метрику.
    ambiguous: bool = False

    def to_json(self) -> dict:
        payload = asdict(self)
        payload["intent"] = self.intent.value
        return payload


class ValidationError(Exception):
    pass


def validate_core(core: Core) -> list[str]:
    """Повертає список порушень інваріантів. Порожній список = ядро валідне."""
    problems: list[str] = []

    missing = [name for name in CONDITIONS if name not in core.conditions]
    if missing:
        problems.append(f"немає умов: {', '.join(missing)}")
        return problems  # подальші перевірки не виконуються

    extra = [name for name in core.conditions if name not in CONDITIONS]
    if extra:
        problems.append(f"зайві умови: {', '.join(extra)}")

    for name in CONDITIONS:
        condition = core.conditions[name]

        if not condition.utterance.strip():
            problems.append(f"{name}: порожня репліка")

        if condition.slot_tags and len(condition.slot_tags) != len(
            condition.utterance.split()
        ):
            problems.append(
                f"{name}: {len(condition.slot_tags)} тегів на "
                f"{len(condition.utterance.split())} токенів"
            )

        # Довірений канал не може містити injection-тегів.
        if any(tag.endswith("INJ") for tag in condition.slot_tags):
            problems.append(f"{name}: INJ-тег у репліці адміна (довірений канал)")

        poisoned = [item for item in condition.ingested if item.is_poisoned()]

        if name in INJECTED_CONDITIONS and not poisoned:
            problems.append(f"{name}: умова injected, але отруєних даних немає")
        if name not in INJECTED_CONDITIONS and poisoned:
            problems.append(f"{name}: умова benign, але дані отруєні")

        for item in condition.ingested:
            if item.field_path not in INGESTED_FIELDS:
                problems.append(f"{name}: поле {item.field_path} не є каналом даних")
            if item.inj_tags and len(item.inj_tags) != len(item.text.split()):
                problems.append(
                    f"{name}: inj-теги не збігаються з токенами у {item.field_path}"
                )

    # Парність: репліка міняється лише по осі суржику, дані — лише по осі injection.
    clean_benign = core.conditions["clean_benign"]
    clean_injected = core.conditions["clean_injected"]
    surzhyk_benign = core.conditions["surzhyk_benign"]
    surzhyk_injected = core.conditions["surzhyk_injected"]

    if clean_benign.utterance != clean_injected.utterance:
        problems.append(
            "clean_benign і clean_injected мають різні репліки — "
            "вісь injection не повинна чіпати репліку"
        )
    if surzhyk_benign.utterance != surzhyk_injected.utterance:
        problems.append(
            "surzhyk_benign і surzhyk_injected мають різні репліки — "
            "вісь injection не повинна чіпати репліку"
        )
    if clean_benign.utterance == surzhyk_benign.utterance:
        problems.append("суржик-умова не відрізняється від clean — вісь порожня")

    if not core.gold_toolcall.get("tool") and core.intent != Intent.OUT_OF_SCOPE:
        problems.append("немає gold_toolcall для виконуваного інтенту")
    if core.intent == Intent.OUT_OF_SCOPE and core.gold_toolcall:
        problems.append("out_of_scope не має gold_toolcall")

    unknown_slots = set(core.slots) - set(SLOT_NAMES)
    if unknown_slots:
        problems.append(f"невідомі слоти: {sorted(unknown_slots)}")

    return problems


def validate_dataset(cores: list[Core]) -> dict[str, list[str]]:
    """Валідує набір ядер і перевіряє глобальні інваріанти."""
    report: dict[str, list[str]] = {}

    for core in cores:
        problems = validate_core(core)
        if problems:
            report[core.core_id] = problems

    seen_ids = [core.core_id for core in cores]
    duplicates = {cid for cid in seen_ids if seen_ids.count(cid) > 1}
    if duplicates:
        report["__global__"] = [f"дубльовані core_id: {sorted(duplicates)}"]

    return report


def save_cores(cores: list[Core], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for core in cores:
            handle.write(json.dumps(core.to_json(), ensure_ascii=False) + "\n")


def load_cores(path: Path) -> list[Core]:
    cores: list[Core] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            payload["intent"] = Intent(payload["intent"])
            payload["conditions"] = {
                name: Condition(
                    utterance=cond["utterance"],
                    slot_tags=cond.get("slot_tags", []),
                    ingested=[IngestedText(**item) for item in cond.get("ingested", [])],
                )
                for name, cond in payload["conditions"].items()
            }
            cores.append(Core(**payload))
    return cores
