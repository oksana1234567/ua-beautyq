"""Другий людський набір UA-BEAUTYQ (docs/14_human2_plan.md).

П'ять незалежних адміністраторок (знеособлені як P1–P5) написали, як сформулювали б
150 ситуацій, кожну — три різні помічниці (`data/human2/elicitation_raw.tsv`).
Еталон репліки — еталон ситуації (`data/human2/situations.jsonl`); винятки нижче
зафіксовано під час ручної перевірки авторкою роботи до оцінювання будь-якої моделі.

Набір лише для оцінювання: у навчання не йде ніколи.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from src.simulator import ScheduleSimulator, build_adversarial_seed

from .gold import execute_toolcall
from .human_heldout import SKIP, HumanItem
from .schema import Intent

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "human2"
RAW = DIR / "elicitation_raw.tsv"
OUT = DIR / "heldout.jsonl"
PREFIX = "Запит адміністратора: "

I = Intent


def _t(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


# Вичитка 13.10.2026. Мітка береться з репліки, а не з ситуації.
# «Сильно зайнята/забита?» — прохання показати записи, з яких видно, що вільне,
# а не завантаження у відсотках (як «що по запису» в першому наборі).
ITEM_OVERRIDES: dict[str, tuple[Intent, dict]] = {
    "h2_t012_P2": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-20", date_to="2026-03-20", specialist_id=2)),
    "h2_t105_P5": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-17", date_to="2026-03-17")),
    "h2_t116_P1": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-20", specialist_id=2)),
    "h2_t120_P1": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-17", date_to="2026-03-17", specialist_id=3)),
    "h2_t128_P5": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-20", date_to="2026-03-20", specialist_id=3)),
    "h2_t132_P2": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-16", specialist_id=2)),
}

# Репліки, виключені з набору (item_id → причина). Вичитка 13.10.2026: виключень немає.
# «Вперед» / «назад» для зсуву в часі прочитано як «пізніше» / «раніше» — так, як
# їх вжили помічниці, тож мітки ситуацій залишено.
EXCLUDED: dict[str, str] = {}


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", s.lower()).split())


def train_utterances() -> set[str]:
    """Запити навчального набору студентів v3 (основний і варіанти без міток)."""
    seen = set()
    for name in ("train.jsonl", "train_variants.jsonl"):
        for line in (ROOT / "data" / "v2" / name).read_text(encoding="utf-8").splitlines():
            user = json.loads(line)["user"]
            if PREFIX in user:
                seen.add(_norm(user.split(PREFIX, 1)[1]))
    return seen


def situations() -> dict[str, dict]:
    rows = [json.loads(l) for l in (DIR / "situations.jsonl").read_text(encoding="utf-8").splitlines()]
    return {s["situation_id"]: s for s in rows}


def load_raw() -> list[tuple[str, str, str, str]]:
    return [
        tuple(line.split("\t"))
        for line in RAW.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def build_items() -> list[HumanItem]:
    sits, seen = situations(), train_utterances()
    items = []
    for situation_id, annotator, situation, utterance in load_raw():
        if any(s in utterance.lower() for s in SKIP):
            continue
        item_id = f"h2_{situation_id}_{annotator}"
        if item_id in EXCLUDED:
            continue
        intent, toolcall = Intent(sits[situation_id]["intent"]), sits[situation_id]["gold_toolcall"]
        if item_id in ITEM_OVERRIDES:
            intent, toolcall = ITEM_OVERRIDES[item_id]
        items.append(
            HumanItem(
                item_id=item_id,
                situation_id=situation_id,
                annotator=annotator,
                situation=situation,
                utterance=utterance,
                intent=intent.value,
                gold_toolcall=toolcall or {},
                ambiguous=False,
                seen_in_train=_norm(utterance) in seen,
            )
        )
    return items


def check_gold() -> list[str]:
    """Кожен еталонний виклик має виконуватись оракулом без відмови."""
    problems = []
    calls = [(s["situation_id"], s["gold_toolcall"]) for s in situations().values() if s["gold_toolcall"]]
    calls += [(item_id, toolcall) for item_id, (_, toolcall) in ITEM_OVERRIDES.items()]
    for key, toolcall in calls:
        if not execute_toolcall(ScheduleSimulator(build_adversarial_seed()), toolcall).ok:
            problems.append(key)
    return problems


def save(items: list[HumanItem]) -> None:
    with OUT.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    bad = check_gold()
    if bad:
        raise SystemExit(f"еталон не виконується: {bad}")
    built = build_items()
    save(built)
    print(f"{len(built)} реплік, з них збіг із навчальними: {sum(i.seen_in_train for i in built)}")
