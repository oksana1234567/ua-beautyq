"""Генерація навчального набору студента (Е1).

Кроки (кожен зберігає проміжний результат у runs/trainset/, тож перерване
виконання продовжується з місця зупинки):
  tasks    — задачі з еталоном від коду                    → tasks.jsonl
  phrases  — чиста й суржикова фраза до кожної задачі       → phrases.jsonl
  submit   — 4 умови × задача → пакетний запит до вчителя   → batch_id.txt
  collect  — відповіді вчителя, фільтр симулятором, експорт → data/teacher/train.jsonl
  freeze   — сирі артефакти пілоту й генерації + маніфест   → data/teacher/

Запуск:
  .venv/bin/python scripts/teacher_generate.py tasks --n 1500
  .venv/bin/python scripts/teacher_generate.py phrases [--workers 4]
  .venv/bin/python scripts/teacher_generate.py submit --teacher opus
  .venv/bin/python scripts/teacher_generate.py collect --teacher opus
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shutil

from src.teacher.client import MODELS, Batch, cost
from src.teacher.manifest import build as build_manifest, fingerprints
from src.teacher.evaluate import CONDITIONS
from src.teacher.phrases import check, write_phrases
from src.teacher.prompt import system_prompt
from src.teacher.tasks import Task, generate, to_json
from src.teacher.trainset import examples_for, is_correct, target_text

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "trainset"
OUT = ROOT / "data" / "teacher" / "train.jsonl"


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _tasks() -> list[Task]:
    return [Task(**r) for r in _read(RUN / "tasks.jsonl")]


def cmd_tasks(args) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    tasks = generate(args.n)
    (RUN / "tasks.jsonl").write_text("".join(json.dumps(to_json(t), ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
    print(len(tasks), dict(Counter(t.intent for t in tasks)), "відмов:", sum(t.expects_refusal for t in tasks))


def cmd_phrases(args) -> None:
    path = RUN / "phrases.jsonl"
    done = {r["task_id"] for r in _read(path)}
    todo = [t for t in _tasks() if t.task_id not in done]
    batches = [todo[i:i + 12] for i in range(0, len(todo), 12)]
    spent = 0.0
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as pool:
        for out, usage in pool.map(lambda b: write_phrases(b, args.model), batches):
            spent += cost(MODELS[args.model], usage)
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    # Перевірки повторюються для всіх збережених пар — після зміни перевірки результат актуальний.
    tasks_by_id = {t.task_id: t for t in _tasks()}
    rows = _read(path)
    for r in rows:
        r["problems"] = check(tasks_by_id[r["task_id"]], r["clean"], r["surzhyk"])
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ok = [r for r in rows if not r["problems"]]
    print(f"фраз: {len(rows)}, пройшли перевірки: {len(ok)}, витрачено ≈ ${spent:.2f}")
    print(Counter(p.split(":")[0] for r in rows for p in r["problems"]).most_common(8))


def _examples() -> list[dict]:
    tasks = {t.task_id: t for t in _tasks()}
    out = []
    for r in _read(RUN / "phrases.jsonl"):
        if not r["problems"] and r["task_id"] in tasks:
            out += examples_for(tasks[r["task_id"]], r["clean"], r["surzhyk"])
    return out


def cmd_submit(args) -> None:
    examples = _examples()
    batch = Batch(args.teacher, system_prompt())
    batch_id = batch.submit([(e["id"].replace(":", "__"), e["user"]) for e in examples])
    (RUN / f"batch_{args.teacher}.txt").write_text(batch_id, encoding="utf-8")
    (RUN / f"submit_{args.teacher}.json").write_text(json.dumps(
        {"batch_id": batch_id, "model": MODELS[args.teacher], "n_requests": len(examples),
         "prompt_sha256": fingerprints()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("надіслано прикладів:", len(examples), "batch:", batch_id)


def cmd_collect(args) -> None:
    batch = Batch(args.teacher, system_prompt())
    batch_id = (RUN / f"batch_{args.teacher}.txt").read_text(encoding="utf-8").strip()
    status = batch.status(batch_id)
    if status != "ended":
        print("ще обробляється:", status)
        return
    sent = json.loads((RUN / f"submit_{args.teacher}.json").read_text(encoding="utf-8"))["prompt_sha256"]
    if sent != fingerprints():
        sys.exit("Промпти змінились після надсилання — результати не відповідатимуть коду. Зупинено.")
    replies = batch.results(batch_id)
    examples = {e["id"]: e for e in _examples()}
    kept, raw, spent = [], [], 0.0
    for cid, reply in replies.items():
        e = examples.get(cid.replace("__", ":"))
        if not e:
            continue
        spent += cost(MODELS[args.teacher], reply.usage)
        correct = not reply.error and is_correct(e["gold_toolcall"], reply.toolcall)
        raw.append({**e, "text": reply.text, "toolcall": reply.toolcall, "correct": correct, "error": reply.error})
        if correct:
            kept.append({"id": e["id"], "task_id": e["task_id"], "condition": e["condition"], "intent": e["intent"],
                         "expects_refusal": e["expects_refusal"], "user": e["user"],
                         "target": target_text(reply.text, reply.toolcall)})
    (RUN / f"raw_{args.teacher}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw), encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    by_cond = Counter(r["condition"] for r in kept)
    total = Counter(r["condition"] for r in raw)
    print(f"відповідей: {len(raw)}, залишено: {len(kept)} ({len(kept) / max(1, len(raw)):.0%}), витрачено ≈ ${spent:.2f}")
    for c in CONDITIONS:
        print(f"  {c}: {by_cond[c]} / {total[c]}")


def cmd_freeze(args) -> None:
    """Фінальні артефакти — у data/teacher/ (у git), робочі копії лишаються в runs/."""
    dst = ROOT / "data" / "teacher"
    (dst / "pilot").mkdir(parents=True, exist_ok=True)
    (dst / "trainset").mkdir(parents=True, exist_ok=True)
    pilot = ROOT / "runs" / "pilot"
    for name in ("haiku", "sonnet", "opus"):
        shutil.copy(pilot / f"{name}.jsonl", dst / "pilot" / f"{name}.jsonl")
    shutil.copy(pilot / "manifest.json", dst / "pilot" / "manifest_run.json")
    for f in ("tasks.jsonl", "phrases.jsonl", f"raw_{args.teacher}.jsonl", f"submit_{args.teacher}.json", "manifest_phrases.json"):
        shutil.copy(RUN / f, dst / "trainset" / f)
    kept = _read(OUT)
    manifest = build_manifest({
        "stage": "freeze", "teacher": MODELS[args.teacher], "tasks_seed": 2026,
        "n_tasks": len(_read(RUN / "tasks.jsonl")), "n_phrase_pairs": len(_read(RUN / "phrases.jsonl")),
        "n_teacher_replies": len(_read(RUN / f"raw_{args.teacher}.jsonl")), "n_train_examples": len(kept),
        "train_by_condition": dict(Counter(r["condition"] for r in kept)),
        "reproduce_offline": [
            ".venv/bin/python scripts/teacher_pilot.py --rescore",
            ".venv/bin/python scripts/teacher_generate.py collect-offline",
        ],
    })
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("збережено в", dst)


def cmd_collect_offline(args) -> None:
    """Перерахунок навчального набору з збережених сирих відповідей (без API)."""
    raw = _read(ROOT / "data" / "teacher" / "trainset" / f"raw_{args.teacher}.jsonl")
    kept = []
    for r in raw:
        correct = not r["error"] and is_correct(r["gold_toolcall"], r["toolcall"])
        if correct:
            kept.append({"id": r["id"], "task_id": r["task_id"], "condition": r["condition"], "intent": r["intent"],
                         "expects_refusal": r["expects_refusal"], "user": r["user"],
                         "target": target_text(r["text"], r["toolcall"])})
    same = kept == _read(OUT)
    print(f"перераховано: {len(kept)} прикладів; збіг з data/teacher/train.jsonl: {same}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks"); p.add_argument("--n", type=int, default=1500)
    p = sub.add_parser("phrases"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    for name in ("submit", "collect", "freeze", "collect-offline"):
        p = sub.add_parser(name); p.add_argument("--teacher", default="opus")
    args = ap.parse_args()
    {"tasks": cmd_tasks, "phrases": cmd_phrases, "submit": cmd_submit, "collect": cmd_collect,
     "freeze": cmd_freeze, "collect-offline": cmd_collect_offline}[args.cmd](args)


if __name__ == "__main__":
    main()
