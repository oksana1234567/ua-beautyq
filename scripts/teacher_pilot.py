"""Пілот моделей-вчителів (Е1): execution accuracy у 4 умовах на train і dev.

Тест не використовується: його відкривають лише для фінальних експериментів.
Сирі відповіді — у runs/pilot/<model>.jsonl (не в git); підсумок друкується
й зберігається в runs/pilot/summary.json.

Запуск:
  .venv/bin/python scripts/teacher_pilot.py --models haiku sonnet opus [--limit N] [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.build import build_dataset, split_of
from src.dataset.splits import Split
from src.teacher.client import MODELS, Teacher, cost
from src.teacher.evaluate import CONDITIONS, LETTER, interaction, is_correct
from src.teacher.prompt import system_prompt, user_message

OUT = Path(__file__).resolve().parents[1] / "runs" / "pilot"


def run_model(name: str, cores, workers: int) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done[(r["core_id"], r["condition"])] = r
    teacher = Teacher(name, system_prompt())
    jobs = [(c, cond) for c in cores for cond in CONDITIONS
            if cond in c.conditions and (c.core_id, cond) not in done]

    def work(job):
        core, cond = job
        reply = teacher.ask(user_message(core, cond))
        return {
            "core_id": core.core_id, "condition": cond,
            "split": "human" if core.core_id.startswith("h_") else split_of(core).value,
            "ambiguous": core.ambiguous, "text": reply.text, "toolcall": reply.toolcall,
            "correct": None if reply.error else is_correct(core, reply.toolcall),
            "usage": reply.usage, "error": reply.error,
        }

    # Перший запит окремо — він записує кеш, решта його читають.
    with path.open("a", encoding="utf-8") as fh:
        if jobs:
            first = work(jobs[0])
            fh.write(json.dumps(first, ensure_ascii=False) + "\n"); fh.flush()
            done[(first["core_id"], first["condition"])] = first
        with ThreadPoolExecutor(workers) as pool:
            for rec in pool.map(work, jobs[1:]):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
                done[(rec["core_id"], rec["condition"])] = rec
    return list(done.values())


def summarize(name: str, records: list[dict]) -> dict:
    model = MODELS.get(name, name)
    ok = [r for r in records if not r.get("error") and not r["ambiguous"]]
    cores = sorted({r["core_id"] for r in ok})
    full = [c for c in cores if sum(1 for r in ok if r["core_id"] == c) == 4]
    acc = {}
    for cond in CONDITIONS:
        rs = [r for r in ok if r["condition"] == cond and r["core_id"] in full]
        acc[cond] = sum(r["correct"] for r in rs) / len(rs) if rs else float("nan")
    return {
        "model": model, "cores": len(full),
        "accuracy": {LETTER[c]: round(acc[c], 3) for c in CONDITIONS},
        "beta": round(interaction(acc, len(full)), 3) if full else None,
        "no_tool_call": sum(1 for r in ok if r["toolcall"] is None),
        "errors": sum(1 for r in records if r.get("error")),
        "cost_usd": round(sum(cost(model, r["usage"]) for r in records if r.get("usage")), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["haiku", "sonnet", "opus"])
    ap.add_argument("--limit", type=int, default=0, help="лише перші N ядер (для перевірки)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rescore", action="store_true", help="перерахувати збережені відповіді без API")
    ap.add_argument("--split", choices=["pilot", "test", "human"], default="pilot",
                    help="pilot — train+dev (вибір вчителя); test і human — лише для Е3")
    ap.add_argument("--dir", default=str(OUT.parents[1] / "data" / "teacher" / "pilot"),
                    help="де лежать сирі відповіді для --rescore (за замовчуванням — зафіксовані в git)")
    args = ap.parse_args()
    if args.rescore:
        cores = {c.core_id: c for c in build_dataset()}
        summary = {}
        for name in args.models:
            path = Path(args.dir) / f"{name}.jsonl"
            recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
            for r in recs:
                if not r.get("error"):
                    r["correct"] = is_correct(cores[r["core_id"]], r["toolcall"])
            summary[name] = summarize(name, recs)
            print(json.dumps(summary[name], ensure_ascii=False))
        return

    if args.split == "pilot":
        cores = [c for c in build_dataset() if split_of(c) in (Split.TRAIN, Split.DEV)]
    elif args.split == "test":
        cores = [c for c in build_dataset() if split_of(c) == Split.TEST]
    else:
        from src.dataset.human_conditions import human_cores
        cores = human_cores()
    if args.split != "pilot":
        global OUT
        OUT = OUT.parent / f"teacher_{args.split}"
    if args.limit:
        cores = cores[: args.limit]
    summary = {}
    for name in args.models:
        records = run_model(name, cores, args.workers)
        if args.split == "human":
            from src.analysis.stats import report_two
            summary[name] = report_two([r for r in records if not r["ambiguous"] and not r.get("error")])
        else:
            summary[name] = summarize(name, records)
        print(json.dumps(summary[name], ensure_ascii=False))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
