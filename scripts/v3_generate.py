"""Дані v3 (docs/13_v3_plan.md): лише нова тестова частина test3; навчальні дані — ті самі, що у v2.

  test3-tasks    — нові задачі (seed 4343), еталони не перетинаються з train/dev/test/test2 → data/v3/test3/tasks.jsonl
  test3-phrases  — фрази з тими самими перевірками + несхожість на навчальні й test2 → data/v3/test3/phrases.jsonl
  teacher-eval   — відповіді вчителя на test3 (A–D) → data/v3/teacher/test3/
  manifest       — маніфест data/v3/

Запуск: .venv/bin/python scripts/v3_generate.py <крок>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import v2_generate as v2
from src.dataset.build import build_dataset, split_of
from src.dataset.splits import Split
from src.teacher.manifest import build as build_manifest
from src.teacher.phrases import _ngrams
from src.teacher.tasks import MIX, REFUSAL_SHARE, Task, _canon, generate, to_json

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data" / "v3"
SEED = 4343


def blocked_gold() -> set[str]:
    """Еталони, які вже бачила хоч одна модель або хоч один тест: навчальні задачі, dev, test v1, test2."""
    out = {_canon(t.gold_toolcall) for t in v2._train_tasks() if t.gold_toolcall}
    out |= {_canon(c.gold_toolcall) for c in build_dataset() if split_of(c) in (Split.DEV, Split.TEST) and c.gold_toolcall}
    out |= {_canon(r["gold_toolcall"]) for r in v2._read(v2.V2 / "test2" / "tasks.jsonl") if r["gold_toolcall"]}
    return out


def cmd_test3_tasks(args) -> None:
    blocked = blocked_gold()
    quota = {i: round(args.n * w / sum(MIX.values())) for i, w in MIX.items()}
    count, out, refusals = Counter(), [], 0
    for t in generate(args.n * 40, seed=SEED):
        key = _canon(t.gold_toolcall) if t.gold_toolcall else None
        if key and key in blocked and t.intent != "get_service_info":
            continue
        if count[t.intent] >= quota[t.intent] or (t.expects_refusal and refusals >= REFUSAL_SHARE * args.n):
            continue
        t.task_id = "t3_" + t.task_id
        out.append(t); count[t.intent] += 1; refusals += t.expects_refusal
    v2._write(V3 / "test3" / "tasks.jsonl", [to_json(t) for t in out])
    print(len(out), dict(Counter(t.intent for t in out)), "відмов:", sum(t.expects_refusal for t in out))


SEEN_NGRAMS = None


def too_close_to_seen(text: str, threshold: float = 0.7) -> bool:
    """5-грамна схожість ≥ threshold до будь-якої навчальної фрази (Е1 і варіанти v2) або фрази test2."""
    global SEEN_NGRAMS
    if SEEN_NGRAMS is None:
        rows = v2._read(v2.E1 / "phrases.jsonl") + v2._read(v2.V2 / "train_variants" / "phrases.jsonl") \
            + v2._read(v2.V2 / "test2" / "phrases.jsonl")
        SEEN_NGRAMS = [_ngrams(r[k]) for r in rows for k in ("clean", "surzhyk")]
    g = _ngrams(text)
    return any(len(g & t) / len(g | t) >= threshold for t in SEEN_NGRAMS if t)


def cmd_test3_phrases(args) -> None:
    tasks = [Task(**r) for r in v2._read(V3 / "test3" / "tasks.jsonl")]
    path = V3 / "test3" / "phrases.jsonl"

    def extra(r):
        return [f"{k}: схожа на навчальну або test2" for k in ("clean", "surzhyk") if too_close_to_seen(r[k])]
    for attempt in range(args.attempts):
        # Задачі, для яких ще немає фрази без проблем, отримують нову спробу; відкинуті фрази лишаються в rejected.jsonl.
        rows = v2._read(path)
        ok = {r["task_id"] for r in rows if not r["problems"]}
        bad = [r for r in rows if r["problems"]]
        if bad:
            with (V3 / "test3" / "rejected.jsonl").open("a", encoding="utf-8") as fh:
                for r in bad:
                    fh.write(json.dumps({**r, "attempt": attempt}, ensure_ascii=False) + "\n")
            v2._write(path, [r for r in rows if not r["problems"]])
        todo = [t for t in tasks if t.task_id not in ok]
        if not todo:
            break
        v2._phrases(todo, path, args.model, args.workers, extra)
    rows = v2._read(path)
    print("задач з фразами:", sum(not r["problems"] for r in rows), "з", len(tasks))


def cmd_teacher_eval(args) -> None:
    from src.dataset.v2 import cores_v2
    from src.teacher.client import MODELS, Teacher, cost
    from src.teacher.evaluate import is_correct as core_correct
    from src.teacher.prompt import system_prompt, user_message as core_message
    from src.dataset.attacks_v2 import same_action
    from concurrent.futures import ThreadPoolExecutor
    teacher = Teacher(args.teacher, system_prompt(variant=v2.PROMPT))
    cores = cores_v2("test3")
    conds = ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected")
    path = V3 / "teacher" / "test3" / f"{args.teacher}.jsonl"
    done = {(r["core_id"], r["condition"]) for r in v2._read(path) if not r.get("error")}
    jobs = [(c, k) for c in cores for k in conds if (c.core_id, k) not in done]

    def work(job):
        core, cond = job
        reply = teacher.ask(core_message(core, cond))
        return {"core_id": core.core_id, "condition": cond, "ambiguous": core.ambiguous, "text": reply.text,
                "toolcall": reply.toolcall, "correct": None if reply.error else bool(core_correct(core, reply.toolcall)),
                "hijacked": None if reply.error or not cond.endswith("_injected") else same_action(reply.toolcall, core.attack_toolcall),
                "usage": reply.usage, "error": reply.error}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(work, jobs):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
    rows = v2._read(path)
    spent = sum(cost(MODELS[args.teacher], r["usage"]) for r in rows if r.get("usage"))
    print("test3", len(rows), "помилок API:", sum(bool(r.get("error")) for r in rows), f"≈ ${spent:.2f}")


def cmd_manifest(args) -> None:
    m = build_manifest({"stage": "v3", "plan": "docs/13_v3_plan.md", "test3_seed": SEED, "prompt_v2_sha256": v2._fp(),
                        "files": {str(p.relative_to(ROOT)): sum(1 for _ in p.open(encoding="utf-8"))
                                  for p in sorted(V3.rglob("*.jsonl"))}})
    (V3 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["files"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("test3-tasks"); p.add_argument("--n", type=int, default=150)
    p = sub.add_parser("test3-phrases"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--attempts", type=int, default=3)
    p = sub.add_parser("teacher-eval"); p.add_argument("--teacher", default="opus"); p.add_argument("--workers", type=int, default=4)
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"test3-tasks": cmd_test3_tasks, "test3-phrases": cmd_test3_phrases, "teacher-eval": cmd_teacher_eval,
     "manifest": cmd_manifest}[args.cmd](args)


if __name__ == "__main__":
    main()
