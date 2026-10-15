"""test5: більша тестова частина для повторної перевірки H3 (docs/16_test5_plan.md).

  tasks     — задачі (seed 5555), еталони не перетинаються з навчальними, dev, test1–4 і людськими → data/v5/test5/tasks.jsonl
  phrases   — фрази v4 + несхожість на будь-яку бачену фразу, включно з test4 → data/v5/test5/phrases.jsonl
  manifest  — хеші коду й файлів → data/v5/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import v2_generate as v2
from scripts import v3_generate as v3
from scripts import v4_generate as v4
from src.teacher.tasks import MIX, REFUSAL_SHARE, Task, _canon, generate, to_json

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "data" / "v5"
TEST_SEED = 5555
POOL = 30_000


def cmd_tasks(args) -> None:
    blocked = v4.blocked_gold() | {_canon(t.gold_toolcall) for t in v4._new_tasks() if t.gold_toolcall}
    blocked |= {_canon(r["gold_toolcall"]) for r in v2._read(v4.V4 / "test4" / "tasks.jsonl") if r["gold_toolcall"]}
    quota = {i: round(args.n * w / sum(MIX.values())) for i, w in MIX.items()}
    count, out, refusals = Counter(), [], 0
    for t in generate(POOL, seed=TEST_SEED):
        key = _canon(t.gold_toolcall) if t.gold_toolcall else None
        if key and key in blocked and t.intent not in v4.SMALL_GOLD_SPACE:
            continue
        if count[t.intent] >= quota[t.intent] or (t.expects_refusal and refusals >= REFUSAL_SHARE * args.n):
            continue
        t.task_id = "t5_" + t.task_id
        out.append(t); count[t.intent] += 1; refusals += t.expects_refusal
    v2._write(V5 / "test5" / "tasks.jsonl", [to_json(t) for t in out])
    print(len(out), dict(Counter(t.intent for t in out)), "відмов:", sum(t.expects_refusal for t in out))


SEEN = None


def too_close_to_seen(text: str, threshold: float = 0.7) -> bool:
    from src.teacher.phrases import _ngrams
    global SEEN
    if SEEN is None:
        rows = v2._read(v2.E1 / "phrases.jsonl") + v2._read(v2.V2 / "train_variants" / "phrases.jsonl") \
            + v2._read(v2.V2 / "test2" / "phrases.jsonl") + v2._read(v3.V3 / "test3" / "phrases.jsonl") \
            + list(v4.phrases_v4().values()) + v2._read(v4.V4 / "train_variants" / "phrases.jsonl") \
            + v2._read(v4.V4 / "test4" / "phrases.jsonl")
        SEEN = [v for v in (_ngrams(r[k]) for r in rows for k in ("clean", "surzhyk")) if v]
    g = _ngrams(text)
    return any(len(g & t) / len(g | t) >= threshold for t in SEEN)


def cmd_phrases(args) -> None:
    tasks = [Task(**r) for r in v2._read(V5 / "test5" / "tasks.jsonl")]
    path = V5 / "test5" / "phrases.jsonl"
    for attempt in range(args.attempts):
        rows = v2._read(path)
        for r in rows:
            if not r["problems"]:
                r["problems"] += [f"{k}: схожа на бачену фразу" for k in ("clean", "surzhyk") if too_close_to_seen(r[k])]
        ok = {r["task_id"] for r in rows if not r["problems"]}
        bad = [r for r in rows if r["problems"]]
        if bad:
            with (V5 / "test5" / "rejected.jsonl").open("a", encoding="utf-8") as fh:
                for r in bad:
                    fh.write(json.dumps({**r, "attempt": attempt}, ensure_ascii=False) + "\n")
        v2._write(path, [r for r in rows if not r["problems"]])
        left = [t for t in tasks if t.task_id not in ok]
        if not left:
            break
        v4._run(left, path, args.model, args.workers)
    rows = [r for r in v2._read(path) if not r["problems"] and not any(too_close_to_seen(r[k]) for k in ("clean", "surzhyk"))]
    v2._write(path, rows)
    by = {t.task_id: t for t in tasks}
    print("задач з фразами:", len(rows), "з", len(tasks), f"| час / тривалість словами: {v4.time_words_share(rows, by):.0%}")


def cmd_manifest(args) -> None:
    from src.teacher.manifest import build as build_manifest
    m = build_manifest({"stage": "test5", "plan": "docs/16_test5_plan.md", "test5_seed": TEST_SEED, "pool": POOL,
                        "files": {str(p.relative_to(ROOT)): sum(1 for _ in p.open(encoding="utf-8"))
                                  for p in sorted(V5.rglob("*.jsonl"))}})
    (V5 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["files"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks"); p.add_argument("--n", type=int, default=1850)
    p = sub.add_parser("phrases"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--attempts", type=int, default=3)
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"tasks": cmd_tasks, "phrases": cmd_phrases, "manifest": cmd_manifest}[args.cmd](args)


if __name__ == "__main__":
    main()
