"""E8 (docs/19_baselines_ablation_plan.md §4): відповіді вчителя на додаткові формулювання B′, C′, D′.

Додаткові формулювання навчального набору v4 (data/v4/train_variants.jsonl) у студентів λ = 1 входять
у L_CF без відповідей вчителя. E8 дає їм відповіді вчителя з тим самим фільтром симулятором, що й для
навчального набору v4, і навчає на них студентів λ = 0 — так приріст H3 розділяється на внесок L_CF і
внесок самих формулювань.

  submit   — пакетні запити вчителю (промпт undefended_v4) → data/e8/submit_<вчитель>.json
  collect  — фільтр симулятором → data/e8/raw_<вчитель>.jsonl, data/e8/variants_labeled.jsonl,
             навчальний набір E8 = data/v4/train.jsonl + розмічені варіанти → data/e8/train.jsonl
  manifest — хеші коду, промпту й файлів → data/e8/manifest.json

Запуск: .venv/bin/python scripts/e8_generate.py <крок>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import v2_generate as v2  # noqa: E402
from scripts import v4_generate as v4  # noqa: E402
from src.teacher.client import MODELS, cost  # noqa: E402
from src.teacher.tasks import Task  # noqa: E402

E8 = ROOT / "data" / "e8"
VARIANTS = ROOT / "data" / "v4" / "train_variants.jsonl"
TRAIN_V4 = ROOT / "data" / "v4" / "train.jsonl"
PROMPT = v4.PROMPT  # той самий промпт, що для навчального набору v4


def gold_tasks() -> dict[str, Task]:
    """Еталон кожної задачі навчального набору v4: задачі Е1 (з новою міткою вивантаження розкладу) і нові задачі v4."""
    tasks = {t.task_id: t for t in v2._train_tasks()}
    _, export = v4.changed_e1()
    tasks.update({t.task_id: t for t in export})
    tasks.update({t.task_id: t for t in v4._new_tasks()})
    return tasks


def variants() -> list[dict]:
    """Варіанти задач навчального набору v4 (у 6 задач варіанти є, а відповідей вчителя на A–D немає — їх не беремо)."""
    train_tasks = {r["task_id"] for r in v2._read(TRAIN_V4)}
    rows = [r for r in v2._read(VARIANTS) if r["task_id"] in train_tasks]
    gold = gold_tasks()
    missing = sorted({r["task_id"] for r in rows} - gold.keys())
    assert not missing, f"варіанти без задачі: {missing[:5]}"
    return rows


def _cid(variant_id: str) -> str:
    """custom_id пакетних запитів: лише латиниця, цифри, _ і -."""
    return variant_id.replace(":", "__").replace("'", "p")


def cmd_submit(args) -> None:
    from src.teacher.client import Batch
    from src.teacher.prompt import system_prompt
    rows = variants()
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    bid = batch.submit([(_cid(r["id"]), r["user"]) for r in rows])
    E8.mkdir(parents=True, exist_ok=True)
    (E8 / f"submit_{args.teacher}.json").write_text(json.dumps(
        {"batch_id": bid, "teacher": args.teacher, "n_requests": len(rows), "prompt_sha256": v4._fp()},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("надіслано:", len(rows), "batch:", bid)


def cmd_collect(args) -> None:
    from src.teacher.client import Batch
    from src.teacher.prompt import system_prompt
    from src.teacher.trainset import is_correct, target_text
    sub = json.loads((E8 / f"submit_{args.teacher}.json").read_text(encoding="utf-8"))
    if sub["prompt_sha256"] != v4._fp():
        sys.exit("Промпт змінився після надсилання. Зупинено.")
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    status = batch.status(sub["batch_id"])
    if status != "ended":
        print("ще обробляється:", status)
        return
    replies = batch.results(sub["batch_id"])
    gold = gold_tasks()
    rows = variants()
    raw, spent = [], 0.0
    for r in rows:
        reply = replies.get(_cid(r["id"]))
        if reply is None:
            raw.append({**r, "text": "", "toolcall": None, "correct": False, "error": "немає відповіді"})
            continue
        spent += cost(MODELS[sub["teacher"]], reply.usage)
        task = gold[r["task_id"]]
        correct = not reply.error and is_correct(task.gold_toolcall, reply.toolcall)
        raw.append({**r, "text": reply.text, "toolcall": reply.toolcall, "correct": correct, "error": reply.error})
    v2._write(E8 / f"raw_{args.teacher}.jsonl", raw)

    labeled = [{"id": r["id"], "task_id": r["task_id"], "condition": r["kind"], "intent": gold[r["task_id"]].intent,
                "expects_refusal": gold[r["task_id"]].expects_refusal, "user": r["user"],
                "target": target_text(r["text"], r["toolcall"])}
               for r in raw if r["correct"]]
    v2._write(E8 / "variants_labeled.jsonl", labeled)
    train = sorted(v2._read(TRAIN_V4) + labeled, key=lambda r: r["id"])
    v2._write(E8 / "train.jsonl", train)
    by_kind = Counter((r["kind"], r["correct"]) for r in raw)
    print(f"відповідей: {len(raw)}, правильних: {sum(r['correct'] for r in raw)}, помилок API: "
          f"{sum(bool(r['error']) for r in raw)}, ≈ ${spent:.2f}")
    print("за типом (тип, правильна):", dict(sorted(by_kind.items())))
    print("навчальний набір E8:", len(train), dict(Counter(r["condition"] for r in train)))


def cmd_manifest(args) -> None:
    import hashlib
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    m = {"stage": "e8", "plan": "docs/19_baselines_ablation_plan.md", "code_sha256": sha(__file__), "prompt_v4_sha256": v4._fp(),
         "source": {"data/v4/train.jsonl": sha(TRAIN_V4), "data/v4/train_variants.jsonl": sha(VARIANTS)},
         "files": {str(p.relative_to(ROOT)): {"rows": sum(1 for _ in p.open(encoding="utf-8")), "sha256": sha(p)}
                   for p in sorted(E8.glob("*.jsonl"))}}
    (E8 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["files"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("submit", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--teacher", default="opus")
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"submit": cmd_submit, "collect": cmd_collect, "manifest": cmd_manifest}[args.cmd](args)


if __name__ == "__main__":
    main()
