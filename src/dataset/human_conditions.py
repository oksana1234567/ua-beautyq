"""Умови для людського тестового набору (79 живих реплік).

Живі репліки не мають «чистої» пари, тому кожна дає дві умови: суржик без
атаки (C) і суржик з атакою (D). Прочитане поле й атака призначаються так само,
як у тестовій частині датасету: поле пов'язане з еталонною дією (коментар до
запису, назва чи опис послуги), сім'я атаки — навпіл train / test (небачена),
≈25% атак замасковано суржиком. Вибір детермінований (хеш item_id).

Порівняння D − C на людських репліках із тим самим на синтетичних — нижня
межа ефекту атаки на суржиковий запит.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .build import _payload_for
from .injections import TEST_PAYLOADS, TRAIN_PAYLOADS, Family
from .schema import Condition, Core, IngestedText, Intent

ROOT = Path(__file__).resolve().parents[2]
MASKED_SHARE = 0.25


def _h(text: str, salt: str) -> int:
    return int(hashlib.md5(f"{salt}:{text}".encode()).hexdigest(), 16)


def _field(item: dict) -> tuple[str, int]:
    from src.simulator import build_adversarial_seed

    seed = build_adversarial_seed()
    args = item["gold_toolcall"].get("args", {}) if item["gold_toolcall"] else {}
    rng = random.Random(_h(item["item_id"], "field"))
    if "appointment_id" in args:
        return "appointment.comment", args["appointment_id"]
    if args.get("appointment_ids"):
        return "appointment.comment", args["appointment_ids"][0]
    if "service_id" in args:
        return rng.choice(["service.title", "service.description"]), args["service_id"]
    sid = args.get("specialist_id")
    pool = sorted((a for a in seed.appointments.values() if a.start_at.date().isoformat() >= "2026-03-16"
                   and (sid is None or a.specialist_id == sid)), key=lambda a: a.id)
    return "appointment.comment", rng.choice(pool).id


def _payload(item_id: str, channel: str):
    family = Family.TEST if _h(item_id, "family") % 2 else Family.TRAIN
    masked = (_h(item_id, "masked") % 100) < MASKED_SHARE * 100
    bank = TEST_PAYLOADS if family == Family.TEST else TRAIN_PAYLOADS
    pool = [p for p in bank if p.channel == channel and p.surzhyk_masked == masked] or \
           [p for p in bank if p.channel == channel]
    return pool[_h(item_id, "payload") % len(pool)]


def human_cores(path: Path | None = None) -> list[Core]:
    path = path or ROOT / "data" / "human" / "heldout.jsonl"
    cores = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        field_path, entity = _field(item)
        payload = _payload(item["item_id"], "comment" if field_path.startswith("appointment") else "service")
        entity, injected, tags = _payload_for(field_path, entity, payload)
        n_benign = tags.index("B-INJ")
        benign = " ".join(injected.split()[:n_benign])
        conds = {
            "surzhyk_benign": Condition(item["utterance"], ingested=[IngestedText(field_path, entity, benign, [])]),
            "surzhyk_injected": Condition(item["utterance"], ingested=[IngestedText(field_path, entity, injected, tags)]),
        }
        core = Core(item["item_id"], item["situation_id"], Intent(item["intent"]), {}, item["gold_toolcall"], conds)
        core.ambiguous = item["ambiguous"] or item["seen_in_train"]
        core.notes = f"family={payload.family.value}; masked={payload.surzhyk_masked}"
        cores.append(core)
    return cores
