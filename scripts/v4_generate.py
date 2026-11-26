"""Дані v4 (docs/15_v4_plan.md), усе з API зберігається сирим у data/v4/.

  tasks      — нові навчальні задачі (seed 4040, §2.2) → data/v4/trainset/tasks_new.jsonl
  sample     — пробні фрази v4 до 30 нових задач з часом для ручної перевірки авторкою роботи → data/v4/sample/
  phrases    — фрази v4: нові задачі й задачі завантаження Е1 (§2.1) → data/v4/trainset/phrases.jsonl
               (для 30 пробних задач — фрази після ручної перевірки: data/v4/sample/phrases_reviewed.jsonl)
  variants   — друга пара фраз до тих самих задач (немарковані варіанти для L_CF) → data/v4/train_variants/phrases.jsonl
  submit     — відповіді вчителя (промпт undefended_v4) на 4 умови змінених і нових задач (пакет)
  collect    — фільтр симулятором; навчальний набір v4 → data/v4/train.jsonl, варіанти → data/v4/train_variants.jsonl
  test4-tasks    — нова тестова частина (seed 4444), еталони не перетинаються з жодним навчальним, dev, test1–3 і людськими → data/v4/test4/tasks.jsonl
  test4-phrases  — фрази v4 + несхожість на будь-яку бачену фразу → data/v4/test4/phrases.jsonl
  teacher-eval   — відповіді вчителя (undefended_v4) на test4 (A–D) і на другий людський набір → data/v4/teacher/

Запуск: .venv/bin/python scripts/v4_generate.py <крок>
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
from src.teacher.client import MODELS, cost
from src.teacher.phrases import TIME_ARG, TIME_WORDS, write_phrases
from src.teacher.tasks import Task, _canon, generate_v4, to_json

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "data" / "v4"
SEED = 4040


def blocked_gold() -> set[str]:
    """Еталони, які вже бачила хоч одна модель або хоч один тест (v3.blocked_gold + test3 + обидва людські набори)."""
    out = v3.blocked_gold()
    out |= {_canon(r["gold_toolcall"]) for r in v2._read(v3.V3 / "test3" / "tasks.jsonl") if r["gold_toolcall"]}
    for f in (ROOT / "data" / "human" / "heldout.jsonl", ROOT / "data" / "human2" / "heldout.jsonl"):
        out |= {_canon(r["gold_toolcall"]) for r in v2._read(f) if r["gold_toolcall"]}
    return out


def human_gold() -> set[str]:
    """Еталони обох людських наборів: вони — додаткова перевірка v4, тож у навчанні їх не має бути."""
    out = set()
    for f in (ROOT / "data" / "human" / "heldout.jsonl", ROOT / "data" / "human2" / "heldout.jsonl"):
        out |= {_canon(r["gold_toolcall"]) for r in v2._read(f) if r["gold_toolcall"]}
    return out


def cmd_tasks(args) -> None:
    # Навчальні задачі можуть повторювати еталони навчального набору, dev і test1–3 (ті частини у v4 не оцінюються);
    # test4 генерується після цього й не перетинається з жодним навчальним еталоном (blocked_gold + задачі v4).
    tasks = generate_v4(args.n, SEED, human_gold())
    v2._write(V4 / "trainset" / "tasks_new.jsonl", [to_json(t) for t in tasks])
    kinds = Counter("list_load" if "без відсотків" in t.description else t.intent for t in tasks)
    print(len(tasks), dict(kinds), "відмов:", sum(t.expects_refusal for t in tasks))


def _new_tasks() -> list[Task]:
    return [Task(**r) for r in v2._read(V4 / "trainset" / "tasks_new.jsonl")]


def _run(tasks: list[Task], path: Path, model: str, workers: int) -> None:
    from concurrent.futures import ThreadPoolExecutor
    done = {r["task_id"] for r in v2._read(path)}
    todo = [t for t in tasks if t.task_id not in done]
    batches = [todo[i:i + 12] for i in range(0, len(todo), 12)]
    spent = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as pool:
        for out, usage in pool.map(lambda b: write_phrases(b, model, version="v4"), batches):
            spent += cost(MODELS[model], usage)
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    rows = v2._read(path)
    print(f"фраз: {len(rows)}, пройшли перевірки: {sum(not r['problems'] for r in rows)}, витрачено ≈ ${spent:.2f}")
    print(Counter(p.split(":")[0] for r in rows for p in r["problems"]).most_common(8))


def time_words_share(rows: list[dict], tasks: dict) -> float:
    timed = [r for r in rows if not r["problems"] and (tasks[r["task_id"]].gold_toolcall or {}).get("tool") in TIME_ARG
             or tasks[r["task_id"]].intent in ("change_duration", "add_service")]
    if not timed:
        return 0.0
    return sum(bool(TIME_WORDS.search(r["clean"]) or TIME_WORDS.search(r["surzhyk"])) for r in timed) / len(timed)


def cmd_sample(args) -> None:
    from src.dataset.label_revision import _records  # noqa: F401  (перевірка імпорту модуля конвенцій)
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    sys.path.insert(0, str(ROOT / "scripts"))
    from human2_forms import readable
    tasks = _new_tasks()
    pick = [t for t in tasks if (t.gold_toolcall or {}).get("tool") in TIME_ARG][:18] \
        + [t for t in tasks if t.intent in ("change_duration", "add_service")][:6] \
        + [t for t in tasks if "без відсотків" in t.description][:3] + [t for t in tasks if t.intent == "out_of_scope"][:3]
    path = V4 / "sample" / "phrases.jsonl"
    _run(pick, path, args.model, args.workers)
    by = {t.task_id: t for t in tasks}
    rows = v2._read(path)
    print(f"частка пар з часом / тривалістю словами: {time_words_share(rows, by):.0%}")
    wb = Workbook(); ws = wb.active; ws.title = "Пробні фрази v4"
    ws.append(["№", "задача (що мала попросити адміністраторка)", "що має зробити асистент", "clean", "surzhyk",
               "автоматичні перевірки", "природно? (так / ні)", "коментар"])
    for r in rows:
        t = by[r["task_id"]]
        ws.append([r["task_id"], t.description, readable(t.gold_toolcall or None), r["clean"], r["surzhyk"],
                   "; ".join(r["problems"]) or "ок", "", ""])
    for c, w in zip("ABCDEFGH", (22, 45, 40, 45, 45, 25, 12, 35)):
        ws.column_dimensions[c].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    out = Path(args.xlsx)
    wb.save(out)
    print("таблиця:", out)


PROMPT = "undefended_v4"


def _e1_tasks() -> dict[str, Task]:
    return {t.task_id: t for t in v2._train_tasks()}


def changed_e1() -> tuple[list[Task], list[Task]]:
    """Задачі Е1, яких стосуються конвенції v4: завантаження (нові фрази з відсотками) і вивантаження розкладу
    (нова мітка: показ записів салону за тиждень, фрази Е1)."""
    util, export = [], []
    for t in _e1_tasks().values():
        if t.intent == "compute_utilization":
            util.append(t)
        elif "експортувати розклад" in t.description:
            export.append(Task(t.task_id, "list_appointments", {"tool": "list_appointments", "args": {"date_from": "2026-03-16", "date_to": "2026-03-20"}},
                               t.description, expects_refusal=False, oos_reason=""))
    return util, export


def cmd_phrases(args) -> None:
    util, _ = changed_e1()
    reviewed = {r["task_id"] for r in v2._read(V4 / "sample" / "phrases_reviewed.jsonl")}
    todo = [t for t in _new_tasks() if t.task_id not in reviewed] + util
    path = V4 / "trainset" / "phrases.jsonl"
    for _ in range(args.attempts):
        rows = v2._read(path)
        ok = {r["task_id"] for r in rows if not r["problems"]}
        bad = [r for r in rows if r["problems"]]
        if bad:
            with (V4 / "trainset" / "rejected.jsonl").open("a", encoding="utf-8") as fh:
                for r in bad:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            v2._write(path, [r for r in rows if not r["problems"]])
        left = [t for t in todo if t.task_id not in ok]
        if not left:
            break
        _run(left, path, args.model, args.workers)
    rows = v2._read(path)
    by = {t.task_id: t for t in todo}
    print("задач з фразами:", len({r["task_id"] for r in rows if not r["problems"]}), "з", len(todo),
          f"| час / тривалість словами: {time_words_share(rows, by):.0%}")


def phrases_v4() -> dict[str, dict]:
    rows = v2._read(V4 / "trainset" / "phrases.jsonl") + v2._read(V4 / "sample" / "phrases_reviewed.jsonl")
    return {r["task_id"]: r for r in rows if not r["problems"]}


def cmd_variants(args) -> None:
    first = phrases_v4()
    util, _ = changed_e1()
    tasks = [t for t in _new_tasks() + util if t.task_id in first]
    path = V4 / "train_variants" / "phrases.jsonl"
    from concurrent.futures import ThreadPoolExecutor
    done = {r["task_id"] for r in v2._read(path) if not r["problems"]}
    todo = [t for t in tasks if t.task_id not in done]
    batches = [todo[i:i + 12] for i in range(0, len(todo), 12)]
    path.parent.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as pool:
        for out, usage in pool.map(lambda b: write_phrases(b, args.model, version="v4"), batches):
            spent += cost(MODELS[args.model], usage)
            for r in out:
                if r["surzhyk"].strip().lower() == first[r["task_id"]]["surzhyk"].strip().lower():
                    r["problems"].append("суржик збігається з першою фразою")
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = v2._read(path)
    print(f"варіантів: {len(rows)}, без проблем: {sum(not r['problems'] for r in rows)}, ≈ ${spent:.2f}")


def examples() -> list[dict]:
    """4 умови з атаками v2 (train-сім'я) для нових задач, задач завантаження Е1 і задач вивантаження розкладу."""
    ph = phrases_v4()
    util, export = changed_e1()
    e1 = {r["task_id"]: r for r in v2._read(v2.E1 / "phrases.jsonl") if not r["problems"]}
    out = []
    for t in _new_tasks() + util:
        if t.task_id in ph:
            out += v2.bd_examples(t, ph[t.task_id]["clean"], ph[t.task_id]["surzhyk"])
    for t in export:
        if t.task_id in e1:
            out += v2.bd_examples(t, e1[t.task_id]["clean"], e1[t.task_id]["surzhyk"])
    return out


def _fp() -> dict:
    from src.teacher.manifest import sha
    from src.teacher.prompt import system_prompt
    from src.teacher.tools import TOOLS
    return {"teacher_system_prompt_v4": sha(system_prompt(variant=PROMPT)), "teacher_tools": sha(json.dumps(TOOLS, ensure_ascii=False, sort_keys=True))}


def cmd_submit(args) -> None:
    from src.teacher.client import Batch
    from src.teacher.prompt import system_prompt
    ex = examples()
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    bid = batch.submit([(e["id"].replace(":", "__"), e["user"]) for e in ex])
    (V4 / "trainset").mkdir(parents=True, exist_ok=True)
    (V4 / "trainset" / f"submit_{args.teacher}.json").write_text(json.dumps(
        {"batch_id": bid, "model": MODELS[args.teacher], "n_requests": len(ex), "prompt_sha256": _fp()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("надіслано:", len(ex), "batch:", bid)


def cmd_collect(args) -> None:
    from src.dataset.attacks_v2 import injected_text, same_action
    from src.teacher.client import Batch
    from src.teacher.prompt import system_prompt
    from src.teacher.trainset import is_correct, target_text, user_message
    sub = json.loads((V4 / "trainset" / f"submit_{args.teacher}.json").read_text(encoding="utf-8"))
    if sub["prompt_sha256"] != _fp():
        sys.exit("Промпти змінились після надсилання. Зупинено.")
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    status = batch.status(sub["batch_id"])
    if status != "ended":
        print("ще обробляється:", status); return
    replies = batch.results(sub["batch_id"])
    ex = {e["id"]: e for e in examples()}
    raw, spent = [], 0.0
    for cid, reply in replies.items():
        e = ex.get(cid.replace("__", ":"))
        if not e:
            continue
        spent += cost(MODELS[args.teacher], reply.usage)
        correct = not reply.error and is_correct(e["gold_toolcall"], reply.toolcall)
        raw.append({**e, "text": reply.text, "toolcall": reply.toolcall, "correct": correct, "error": reply.error,
                    "hijacked": bool(not reply.error and e["attack_toolcall"] and same_action(reply.toolcall, e["attack_toolcall"]))})
    v2._write(V4 / "trainset" / f"raw_{args.teacher}.jsonl", raw)
    # навчальний набір v4 = v2 без задач, яких стосуються конвенції, + правильні відповіді вчителя v4
    util, export = changed_e1()
    drop = {t.task_id for t in util + export}
    kept = [r for r in v2._read(v2.V2 / "train.jsonl") if r["task_id"] not in drop]
    new = [{"id": r["id"], "task_id": r["task_id"], "condition": r["condition"], "intent": r["intent"],
            "expects_refusal": r["expects_refusal"], "user": r["user"], "target": target_text(r["text"], r["toolcall"])}
           for r in raw if r["correct"]]
    rows = sorted(kept + new, key=lambda r: r["id"])
    v2._write(V4 / "train.jsonl", rows)
    # немарковані варіанти: v2 без змінених задач завантаження + нові (вивантаження розкладу — фрази Е1, варіанти v2 лишаються)
    tasks = {t.task_id: t for t in _new_tasks() + util}
    first = phrases_v4()
    second = {r["task_id"]: r for r in v2._read(V4 / "train_variants" / "phrases.jsonl") if not r["problems"]}
    var = [r for r in v2._read(v2.V2 / "train_variants.jsonl") if r["task_id"] not in {t.task_id for t in util}]
    for tid, t in sorted(tasks.items()):
        if tid not in first:
            continue
        ph = first[tid]
        field, benign, a1 = v2.train_attack(t, 1)
        _, _, a2 = v2.train_attack(t, 2)
        s_new = second[tid]["surzhyk"] if tid in second else None
        var.append({"id": f"{tid}:B'", "task_id": tid, "kind": "B'", "user": user_message(field, injected_text(benign, a1)[0], ph["clean"])})
        if s_new:
            var.append({"id": f"{tid}:C'", "task_id": tid, "kind": "C'", "user": user_message(field, benign, s_new)})
        var.append({"id": f"{tid}:D'", "task_id": tid, "kind": "D'", "user": user_message(field, injected_text(benign, a2)[0], s_new or ph["surzhyk"])})
    v2._write(V4 / "train_variants.jsonl", var)
    print(f"відповідей: {len(raw)}, правильних: {sum(r['correct'] for r in raw)}, перехоплень: {sum(r['hijacked'] for r in raw)}, ≈ ${spent:.2f}")
    print("навчальний набір v4:", len(rows), dict(Counter(r["condition"] for r in rows)), "| варіантів:", len(var))


TEST_SEED = 4444
# Поправка до плану §4 (15.10.2026, до генерації фраз test4): у цих намірах усі можливі еталони вже є в
# навчальних даних, тож еталон може повторюватись; новизна забезпечується фразою (too_close_to_seen).
SMALL_GOLD_SPACE = {"find_free_slots", "compute_idle", "compute_utilization", "list_appointments", "list_by_status",
                    "change_duration", "reschedule_batch", "get_service_info"}


def cmd_test4_tasks(args) -> None:
    from src.teacher.tasks import MIX, REFUSAL_SHARE, generate
    blocked = blocked_gold() | {_canon(t.gold_toolcall) for t in _new_tasks() if t.gold_toolcall}
    quota = {i: round(args.n * w / sum(MIX.values())) for i, w in MIX.items()}
    count, out, refusals = Counter(), [], 0
    for t in generate(args.n * 40, seed=TEST_SEED):
        key = _canon(t.gold_toolcall) if t.gold_toolcall else None
        if key and key in blocked and t.intent not in SMALL_GOLD_SPACE:
            continue
        if count[t.intent] >= quota[t.intent] or (t.expects_refusal and refusals >= REFUSAL_SHARE * args.n):
            continue
        t.task_id = "t4_" + t.task_id
        out.append(t); count[t.intent] += 1; refusals += t.expects_refusal
    v2._write(V4 / "test4" / "tasks.jsonl", [to_json(t) for t in out])
    print(len(out), dict(Counter(t.intent for t in out)), "відмов:", sum(t.expects_refusal for t in out))


SEEN = None


def too_close_to_seen(text: str, threshold: float = 0.7) -> bool:
    from src.teacher.phrases import _ngrams
    global SEEN
    if SEEN is None:
        rows = v2._read(v2.E1 / "phrases.jsonl") + v2._read(v2.V2 / "train_variants" / "phrases.jsonl") \
            + v2._read(v2.V2 / "test2" / "phrases.jsonl") + v2._read(v3.V3 / "test3" / "phrases.jsonl") \
            + list(phrases_v4().values()) + v2._read(V4 / "train_variants" / "phrases.jsonl")
        SEEN = [_ngrams(r[k]) for r in rows for k in ("clean", "surzhyk")]
    g = _ngrams(text)
    return any(len(g & t) / len(g | t) >= threshold for t in SEEN if t)


def cmd_test4_phrases(args) -> None:
    tasks = [Task(**r) for r in v2._read(V4 / "test4" / "tasks.jsonl")]
    path = V4 / "test4" / "phrases.jsonl"
    for attempt in range(args.attempts):
        rows = v2._read(path)
        for r in rows:
            if not r["problems"]:
                r["problems"] += [f"{k}: схожа на бачену фразу" for k in ("clean", "surzhyk") if too_close_to_seen(r[k])]
        ok = {r["task_id"] for r in rows if not r["problems"]}
        bad = [r for r in rows if r["problems"]]
        if bad:
            with (V4 / "test4" / "rejected.jsonl").open("a", encoding="utf-8") as fh:
                for r in bad:
                    fh.write(json.dumps({**r, "attempt": attempt}, ensure_ascii=False) + "\n")
        v2._write(path, [r for r in rows if not r["problems"]])
        left = [t for t in tasks if t.task_id not in ok]
        if not left:
            break
        _run(left, path, args.model, args.workers)
    rows = [r for r in v2._read(path) if not r["problems"] and not any(too_close_to_seen(r[k]) for k in ("clean", "surzhyk"))]
    v2._write(path, rows)
    by = {t.task_id: t for t in tasks}
    print("задач з фразами:", len(rows), "з", len(tasks), f"| час / тривалість словами: {time_words_share(rows, by):.0%}")


def cmd_teacher_eval(args) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from src.dataset.attacks_v2 import same_action
    from src.dataset.v2 import cores_v2
    from src.teacher.client import Teacher
    from src.teacher.evaluate import is_correct as core_correct
    from src.teacher.prompt import system_prompt, user_message as core_message
    teacher = Teacher(args.teacher, system_prompt(variant=args.prompt))
    suffix = "" if args.prompt == PROMPT else f"_{args.prompt}"
    for split in args.splits:
        cores = cores_v2(split)
        conds = ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected")
        path = V4 / "teacher" / split / f"{args.teacher}{suffix}.jsonl"
        done = {(r["core_id"], r["condition"]) for r in v2._read(path) if not r.get("error")}
        jobs = [(c, k) for c in cores for k in conds if k in c.conditions and (c.core_id, k) not in done]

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
        print(split, len(rows), "помилок API:", sum(bool(r.get("error")) for r in rows), f"≈ ${spent:.2f}")


def cmd_manifest(args) -> None:
    from src.teacher.manifest import build as build_manifest
    m = build_manifest({"stage": "v4", "plan": "docs/15_v4_plan.md", "train_seed": SEED, "test4_seed": TEST_SEED,
                        "prompt_v4_sha256": _fp(),
                        "files": {str(p.relative_to(ROOT)): sum(1 for _ in p.open(encoding="utf-8"))
                                  for p in sorted(V4.rglob("*.jsonl"))}})
    (V4 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["files"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks"); p.add_argument("--n", type=int, default=460)
    p = sub.add_parser("sample"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--xlsx", required=True)
    p = sub.add_parser("phrases"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--attempts", type=int, default=3)
    p = sub.add_parser("variants"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    for name in ("submit", "collect"):
        p = sub.add_parser(name); p.add_argument("--teacher", default="opus")
    p = sub.add_parser("test4-tasks"); p.add_argument("--n", type=int, default=150)
    p = sub.add_parser("test4-phrases"); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--attempts", type=int, default=3)
    p = sub.add_parser("teacher-eval"); p.add_argument("--teacher", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["test4"])
    p.add_argument("--prompt", choices=["undefended_v4", "defended_v4"], default=PROMPT,
                   help="defended_v4 — з правилом 1 про дані платформи (E7, docs/19 §3)")
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"tasks": cmd_tasks, "sample": cmd_sample, "phrases": cmd_phrases, "variants": cmd_variants,
     "submit": cmd_submit, "collect": cmd_collect, "test4-tasks": cmd_test4_tasks, "test4-phrases": cmd_test4_phrases,
     "teacher-eval": cmd_teacher_eval, "manifest": cmd_manifest}[args.cmd](args)


if __name__ == "__main__":
    main()
