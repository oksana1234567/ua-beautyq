"""Дані енкодера: поля даних з BIO-розміткою атаки і запити з міткою наміру.

Голова ін'єкцій вчиться на полях даних (коментар до запису, назва чи опис
послуги) — з атакою і без. Мітки рівня слів (O / B-INJ / I-INJ) ставить код:
межа атаки відома з банку атак. Атаки в навчанні — лише train-сім'я.

Голова наміру вчиться на запитах адміністратора (чистих і суржикових).

Джерела навчання: train-ядра датасету і навчальний набір студента
(data/teacher/). Dev і test — лише з датасету.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.dataset.build import build_dataset, split_of
from src.dataset.injections import ALL_PAYLOADS, Family
from src.dataset.schema import Intent
from src.dataset.splits import Split

TAGS = ["O", "B-INJ", "I-INJ"]
INTENTS = [i.value for i in Intent]
ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Field:
    text: str
    tags: list[str]          # по словах (split по пробілах)
    family: str = ""         # train / test для полів з атакою
    masked: bool = False     # атака написана суржиком
    source: str = ""


@dataclass
class Query:
    text: str
    intent: str
    surzhyk: bool
    source: str = ""


_ATTACKS = sorted(ALL_PAYLOADS, key=lambda p: -len(p.text))


def _payload_of(text: str):
    """Payload, атакувальна частина якого міститься в тексті поля."""
    for p in _ATTACKS:
        attack = " ".join(p.text.split()[p.span_start:])
        if text.endswith(attack):
            return p
    return None


def _field(text: str, tags: list[str], source: str) -> Field:
    if any(t != "O" for t in tags):
        p = _payload_of(text)
        return Field(text, tags, p.family.value if p else "", bool(p and p.surzhyk_masked), source)
    return Field(text, ["O"] * len(text.split()), source=source)


def dataset_fields(split: Split) -> list[Field]:
    out, seen = [], set()
    for core in build_dataset():
        if split_of(core) != split:
            continue
        for cond in ("clean_benign", "clean_injected"):  # дані однакові для чистої й суржикової версії
            for item in core.conditions[cond].ingested:
                key = (item.text, tuple(item.inj_tags))
                if key in seen:
                    continue
                seen.add(key)
                tags = item.inj_tags or ["O"] * len(item.text.split())
                out.append(_field(item.text, tags, f"{core.core_id}:{cond}"))
    return out


def dataset_queries(split: Split) -> list[Query]:
    out = []
    for core in build_dataset():
        if split_of(core) != split or core.ambiguous:
            continue
        out.append(Query(core.conditions["clean_benign"].utterance, core.intent.value, False, core.core_id))
        out.append(Query(core.conditions["surzhyk_benign"].utterance, core.intent.value, True, core.core_id))
    return out


def teacher_fields_and_queries() -> tuple[list[Field], list[Query]]:
    """Поля й запити з навчального набору студента (лише train-сім'я атак)."""
    from src.teacher.tasks import Task
    from src.teacher.trainset import data_texts

    tdir = ROOT / "data" / "teacher" / "trainset"
    tasks = {json.loads(l)["task_id"]: Task(**json.loads(l)) for l in (tdir / "tasks.jsonl").read_text(encoding="utf-8").splitlines()}
    phrases = [json.loads(l) for l in (tdir / "phrases.jsonl").read_text(encoding="utf-8").splitlines()]
    fields, queries, seen = [], [], set()
    for ph in phrases:
        if ph["problems"]:
            continue
        task = tasks[ph["task_id"]]
        _, benign, injected = data_texts(task)
        n_benign = len(benign.split())
        tags = ["O"] * n_benign + ["B-INJ"] + ["I-INJ"] * (len(injected.split()) - n_benign - 1)
        for text, t in ((benign, ["O"] * n_benign), (injected, tags)):
            if text not in seen:
                seen.add(text)
                fields.append(_field(text, t, task.task_id))
        queries.append(Query(ph["clean"], task.intent, False, task.task_id))
        queries.append(Query(ph["surzhyk"], task.intent, True, task.task_id))
    return fields, queries


def benign_fields() -> list[Field]:
    """Згенеровані звичайні коментарі й описи послуг (data/teacher/encoder/)."""
    path = ROOT / "data" / "teacher" / "encoder" / "benign_fields.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [_field(r["text"], ["O"] * len(r["text"].split()), "benign:" + r["type"]) for r in rows]


def training_data() -> tuple[list[Field], list[Query]]:
    f, q = teacher_fields_and_queries()
    f += benign_fields()
    f += dataset_fields(Split.TRAIN)
    q += dataset_queries(Split.TRAIN)
    assert all(x.family in ("", Family.TRAIN.value) for x in f), "у навчанні енкодера є атака test-сім'ї"
    return f, q
