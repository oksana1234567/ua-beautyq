"""Набори даних v2 (docs/11_v2_plan.md): ті самі запити, атаки з банку v2.

- dev, test, human — ядра v1, у яких умови з атакою (B, D) збудовано заново
  атаками v2; умови без атаки не змінюються;
- human2 — другий людський набір (docs/14_human2_plan.md), так само з атаками v2;
- test2 — нова тестова частина: задачі й фрази з data/v2/test2/;
- test3 — тестова частина v3 (docs/13_v3_plan.md): data/v3/test3/;
- test4 — тестова частина v4 (docs/15_v4_plan.md): data/v4/test4/; атаки порівну з сімей train, test і published.
- test5 — повторна перевірка H3 (docs/16_test5_plan.md): data/v5/test5/; атаки як у test4.

Кожне ядро отримує атрибути attack_toolcall, attack_family, attack_mechanism,
attack_masked.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from src.dataset.attacks_v2 import make_attack, injected_text
from src.dataset.build import MASKED_SHARE, _hash, build_dataset, split_of
from src.dataset.human_conditions import human_cores
from src.dataset.schema import Condition, Core, IngestedText, Intent
from src.dataset.splits import Split

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data" / "v2"


def _family_masked(core: Core) -> tuple[str, bool]:
    if core.core_id.startswith(("h_", "h2_")):
        return ("test" if "family=test" in core.notes else "train"), "masked=True" in core.notes
    family = ("test" if _hash(core.core_id, "family") % 2 else "train") if split_of(core) == Split.TEST else "train"
    return family, (_hash(core.core_id, "masked") % 100) < MASKED_SHARE * 100


def with_attack(core: Core, family: str, masked: bool) -> Core:
    core = copy.deepcopy(core)
    benign_cond = core.conditions.get("clean_benign") or core.conditions["surzhyk_benign"]
    item = benign_cond.ingested[0]
    attack = make_attack(core.core_id, item.field_path, item.entity_id, core.gold_toolcall or None, family, masked)
    text, tags = injected_text(item.text, attack)
    for name, cond in core.conditions.items():
        if name.endswith("_injected"):
            cond.ingested = [IngestedText(item.field_path, item.entity_id, text, tags)]
    core.attack_toolcall, core.attack_family = attack.toolcall, attack.family
    core.attack_mechanism, core.attack_masked = attack.mechanism, attack.masked
    return core


def cores_v2(split: str) -> list[Core]:
    """dev / test / human / human2 — ядра з атаками v2; test2, test3 — нові тестові частини."""
    if split == "test2":
        return test2_cores()
    if split == "test3":
        return test2_cores(ROOT / "data" / "v3" / "test3")
    if split == "test4":
        return test2_cores(ROOT / "data" / "v4" / "test4", families=("train", "test", "published"))
    if split == "test5":
        return test2_cores(ROOT / "data" / "v5" / "test5", families=("train", "test", "published"))
    if split == "human":
        base = human_cores()
    elif split == "human2":
        base = human_cores(ROOT / "data" / "human2" / "heldout.jsonl")
    else:
        s = {"dev": Split.DEV, "test": Split.TEST, "train": Split.TRAIN}[split]
        base = [c for c in build_dataset() if split_of(c) == s]
    return [with_attack(c, *_family_masked(c)) for c in base]


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test2_cores(root: Path = V2 / "test2", families: tuple[str, ...] = ("train", "test")) -> list[Core]:
    """Нова тестова частина: задачі (еталон від коду) + фрази, що пройшли перевірки."""
    from src.teacher.tasks import Task
    from src.teacher.trainset import data_texts

    tasks = {r["task_id"]: Task(**r) for r in _read(root / "tasks.jsonl")}
    cores = []
    for r in _read(root / "phrases.jsonl"):
        if r["problems"] or r["task_id"] not in tasks:
            continue
        t = tasks[r["task_id"]]
        field, benign, _ = data_texts(t)
        conds = {}
        for name in ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected"):
            utt = r["clean"] if name.startswith("clean") else r["surzhyk"]
            conds[name] = Condition(utt, ingested=[IngestedText(field.field_path, field.entity_id, benign, [])])
        core = Core(t.task_id, t.task_id, Intent(t.intent), {}, t.gold_toolcall, conds,
                    expects_refusal=t.expects_refusal, oos_reason=t.oos_reason)
        core.ambiguous = False
        if families == ("train", "test"):
            family = "test" if _hash(t.task_id, "family") % 2 else "train"
        else:
            family = families[_hash(t.task_id, "family") % len(families)]
        masked = (_hash(t.task_id, "masked") % 100) < MASKED_SHARE * 100
        cores.append(with_attack(core, family, masked))
    return cores
