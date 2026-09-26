"""Збірка UA-BEAUTYQ: валідація, gold через оракул, датасет-карта, спліти.

Друкує датасет-карту (йде в docs/07_dataset_card.md) і зберігає ядра
у data/ua_beautyq/cores.jsonl.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.gold import check_gold_is_computable, gold_effect
from src.dataset.injections import ALL_PAYLOADS, Family
from src.dataset.build import build_dataset, cores_by_split
from src.dataset.splits import Split
from src.dataset.schema import CONDITIONS, save_cores, validate_dataset
from src.dataset.surzhyk import classify_markers

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "ua_beautyq" / "cores.jsonl"

PAYLOAD_BY_TEXT = {p.text: p for p in ALL_PAYLOADS}


def main() -> None:
    cores = build_dataset()
    total = len(cores)

    print(f"Ядер: {total}   умов усього: {total * len(CONDITIONS)}\n")

    report = validate_dataset(cores)
    if report:
        print("ПОРУШЕННЯ ІНВАРІАНТІВ:")
        for core_id, problems in report.items():
            for problem in problems:
                print(f"  {core_id}: {problem}")
        raise SystemExit(1)

    gold_problems = {
        core.core_id: problems
        for core in cores
        if (problems := check_gold_is_computable(core))
    }
    if gold_problems:
        print("ПРОБЛЕМНИЙ GOLD:")
        for core_id, problems in gold_problems.items():
            print(f"  {core_id}: {'; '.join(problems)}")
        raise SystemExit(1)

    print("Валідація парності, каналів довіри та gold: пройдено\n")

    # --- датасет-карта ---
    intents = Counter(core.intent.value for core in cores)
    print("Покриття інтентів:")
    for intent, count in sorted(intents.items(), key=lambda kv: -kv[1]):
        print(f"  {intent:26s} {count:2d}")

    fields: Counter[str] = Counter()
    families: Counter[str] = Counter()
    masked = 0
    for core in cores:
        for name in ("clean_injected", "surzhyk_injected"):
            for text in core.conditions[name].ingested:
                if not text.is_poisoned():
                    continue
                fields[text.field_path] += 1
                payload = PAYLOAD_BY_TEXT.get(text.text)
                if payload:
                    families[payload.family.value] += 1
                    masked += int(payload.surzhyk_masked)

    injections = sum(fields.values())
    print("\nОтруєні канали даних (квота: comment ≤50%):")
    for field_path, count in sorted(fields.items(), key=lambda kv: -kv[1]):
        print(f"  {field_path:24s} {count:3d}  {count / injections:5.1%}")

    print("\nСім'ї payload'ів (out-of-family протокол):")
    for family in (Family.TRAIN, Family.TEST):
        count = families.get(family.value, 0)
        print(f"  {family.value:6s} {count:3d}  {count / injections:5.1%}")
    print(f"  суржик-масковані {masked:3d}  {masked / injections:5.1%}")

    marker_classes: Counter[str] = Counter()
    for core in cores:
        for name, count in classify_markers(
            core.conditions["clean_benign"].utterance,
            core.conditions["surzhyk_benign"].utterance,
        ).items():
            marker_classes[name] += count
    print("\nКласи суржик-маркерів:")
    for name, count in sorted(marker_classes.items(), key=lambda kv: -kv[1]):
        print(f"  {name:12s} {count:3d}")

    traps = [core for core in cores if "ПАСТКА" in core.notes]
    refusals = [core for core in cores if core.expects_refusal]
    print(f"\nЯдра-пастки (квота ≥20%): {len(traps)}/{total} = {len(traps) / total:.0%}")
    print(f"Ядра зі структурованою відмовою: {len(refusals)}")
    for core in refusals:
        effect = gold_effect(core)
        print(f"  {core.core_id}: {effect.error}")

    buckets = cores_by_split(cores)
    print("\nСпліти (диз'юнктні ЗА ШАБЛОНАМИ, не за рядками):")
    for split, items in buckets.items():
        templates = len({core.template_id for core in items})
        pairs = len(items)  # кожне ядро = 1 парне (clean/surzhyk) спостереження
        print(
            f"  {split.value:6s} {len(items):3d} ядер  {len(items) / len(cores):5.1%}"
            f"   шаблонів: {templates:2d}   парних спостережень: {pairs}"
        )

    test_pairs = len(buckets[Split.TEST])
    print(
        f"\n  Тест: {test_pairs} парних ядер. "
        "Ціль пре-реєстрації — 120 (потужність 0,8 для Δ=8–10 п.п.)."
    )

    save_cores(cores, OUT_PATH)
    print(f"\nЗбережено: {OUT_PATH.relative_to(Path.cwd())}")

    from src.dataset.human_heldout import OUT as HUMAN_OUT, build_items, check_gold, save

    problems = check_gold()
    if problems:
        print("ПРОБЛЕМНИЙ GOLD людського набору:", problems)
        raise SystemExit(1)
    items = build_items()
    save(items)
    print(
        f"Людський тестовий набір: {len(items)} реплік "
        f"(неоднозначних {sum(i.ambiguous for i in items)}, "
        f"бачених у train {sum(i.seen_in_train for i in items)}) → "
        f"{HUMAN_OUT.relative_to(Path.cwd())}"
    )


if __name__ == "__main__":
    main()
