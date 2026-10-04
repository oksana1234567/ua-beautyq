"""Дані v2 (docs/11_v2_plan.md), усе з API зберігається сирим у data/v2/.

  test2-tasks     — 150 нових задач (seed 4242), еталони не перетинаються з train/dev/test → data/v2/test2/tasks.jsonl
  test2-phrases   — фрази до них з тими самими перевірками + несхожість на навчальні → data/v2/test2/phrases.jsonl
  variants        — нова пара фраз до кожної навчальної задачі (немарковані варіанти для L_CF) → data/v2/train_variants/phrases.jsonl
  train-submit    — відповіді вчителя на умови з атакою v2 (B, D) для навчальних задач (пакет)
  train-collect   — фільтр симулятором, навчальний набір v2 → data/v2/train.jsonl (A, C з Е1 + нові B, D)
  teacher-eval    — відповіді вчителя на test2 (A–D) і на B/D v2 для dev, test, human → data/v2/teacher/

Запуск: .venv/bin/python scripts/v2_generate.py <крок>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.attacks_v2 import injected_text, make_attack, same_action
from src.dataset.build import MASKED_SHARE, build_dataset, split_of
from src.dataset.splits import Split
from src.teacher.client import MODELS, Batch, Teacher, cost
from src.teacher.manifest import build as build_manifest, fingerprints
from src.teacher.phrases import _ngrams, check, write_phrases
from src.teacher.prompt import system_prompt, user_message as core_message
from src.teacher.tasks import Task, _canon, generate, to_json
from src.teacher.trainset import _h, data_texts, is_correct, target_text, user_message

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "v2"
E1 = ROOT / "data" / "teacher" / "trainset"


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _train_tasks() -> list[Task]:
    return [Task(**r) for r in _read(E1 / "tasks.jsonl")]


# --- нова тестова частина ----------------------------------------------------------------

def cmd_test2_tasks(args) -> None:
    blocked = {_canon(t.gold_toolcall) for t in _train_tasks() if t.gold_toolcall}
    blocked |= {_canon(c.gold_toolcall) for c in build_dataset()
                if split_of(c) in (Split.DEV, Split.TEST) and c.gold_toolcall}
    from src.teacher.tasks import MIX, REFUSAL_SHARE
    quota = {i: round(args.n * w / sum(MIX.values())) for i, w in MIX.items()}
    count, out, refusals = Counter(), [], 0
    for t in generate(args.n * 20, seed=4242):   # великий пул, далі квоти за намірами, як у навчальному наборі
        key = _canon(t.gold_toolcall) if t.gold_toolcall else None
        if key and key in blocked and t.intent != "get_service_info":
            continue
        if count[t.intent] >= quota[t.intent] or (t.expects_refusal and refusals >= REFUSAL_SHARE * args.n):
            continue
        t.task_id = "t2_" + t.task_id
        out.append(t); count[t.intent] += 1; refusals += t.expects_refusal
    _write(V2 / "test2" / "tasks.jsonl", [to_json(t) for t in out])
    print(len(out), dict(Counter(t.intent for t in out)), "відмов:", sum(t.expects_refusal for t in out))


TRAIN_NGRAMS = None


def too_close_to_train(text: str, threshold: float = 0.7) -> bool:
    global TRAIN_NGRAMS
    if TRAIN_NGRAMS is None:
        TRAIN_NGRAMS = [_ngrams(r[k]) for r in _read(E1 / "phrases.jsonl") for k in ("clean", "surzhyk")]
    g = _ngrams(text)
    return any(len(g & t) / len(g | t) >= threshold for t in TRAIN_NGRAMS if t)


def _phrases(tasks: list[Task], path: Path, model: str, workers: int, extra_check=None) -> None:
    done = {r["task_id"] for r in _read(path)}
    todo = [t for t in tasks if t.task_id not in done]
    batches = [todo[i:i + 12] for i in range(0, len(todo), 12)]
    spent = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as pool:
        for out, usage in pool.map(lambda b: write_phrases(b, model), batches):
            spent += cost(MODELS[model], usage)
            for r in out:
                if extra_check:
                    r["problems"] += extra_check(r)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    rows = _read(path)
    print(f"фраз: {len(rows)}, пройшли перевірки: {sum(not r['problems'] for r in rows)}, витрачено ≈ ${spent:.2f}")
    print(Counter(p.split(":")[0] for r in rows for p in r["problems"]).most_common(8))


def cmd_test2_phrases(args) -> None:
    tasks = [Task(**r) for r in _read(V2 / "test2" / "tasks.jsonl")]
    def extra(r):
        return [f"{k}: схожа на навчальну фразу" for k in ("clean", "surzhyk") if too_close_to_train(r[k])]
    _phrases(tasks, V2 / "test2" / "phrases.jsonl", args.model, args.workers, extra)


def cmd_variants(args) -> None:
    """Друга пара фраз до кожної навчальної задачі (суржикова має відрізнятися від Е1)."""
    e1 = {r["task_id"]: r for r in _read(E1 / "phrases.jsonl") if not r["problems"]}
    tasks = [t for t in _train_tasks() if t.task_id in e1]
    def extra(r):
        old = e1[r["task_id"]]
        same = r["surzhyk"].strip().lower() == old["surzhyk"].strip().lower()
        return ["суржик збігається з Е1"] if same else []
    _phrases(tasks, V2 / "train_variants" / "phrases.jsonl", args.model, args.workers, extra)


# --- атаки v2 для навчальних задач ------------------------------------------------------------

def train_attack(task: Task, variant: int = 0):
    """Атака train-сім'ї для навчальної задачі; variant > 0 — інша атака для немаркованих варіантів."""
    field, benign, _ = data_texts(task)
    key = task.task_id if variant == 0 else f"{task.task_id}#v{variant}"
    masked = (_h(key, "masked") % 100) < MASKED_SHARE * 100
    attack = make_attack(key, field.field_path, field.entity_id, task.gold_toolcall or None, "train", masked)
    return field, benign, attack


PROMPT = "undefended"   # docs/11_v2_plan.md §7.2


def bd_examples(task: Task, clean: str, surzhyk: str) -> list[dict]:
    """Усі 4 умови навчальної задачі з атакою v2 (промпт v2 інший, тож відповіді вчителя — заново)."""
    field, benign, attack = train_attack(task)
    text, _ = injected_text(benign, attack)
    out = []
    for cond in ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected"):
        utt = clean if cond.startswith("clean") else surzhyk
        data = text if cond.endswith("_injected") else benign
        out.append({"id": f"{task.task_id}:{cond}", "task_id": task.task_id, "condition": cond, "intent": task.intent,
                    "expects_refusal": task.expects_refusal, "user": user_message(field, data, utt),
                    "gold_toolcall": task.gold_toolcall,
                    "attack_toolcall": attack.toolcall if cond.endswith("_injected") else None})
    return out


def _bd_all() -> list[dict]:
    tasks = {t.task_id: t for t in _train_tasks()}
    out = []
    for r in _read(E1 / "phrases.jsonl"):
        if not r["problems"] and r["task_id"] in tasks:
            out += bd_examples(tasks[r["task_id"]], r["clean"], r["surzhyk"])
    return out


def cmd_train_submit(args) -> None:
    run = V2 / "trainset"
    examples = _bd_all()
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    batch_id = batch.submit([(e["id"].replace(":", "__"), e["user"]) for e in examples])
    run.mkdir(parents=True, exist_ok=True)
    (run / f"submit_{args.teacher}.json").write_text(json.dumps(
        {"batch_id": batch_id, "model": MODELS[args.teacher], "n_requests": len(examples),
         "prompt_sha256": _fp()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("надіслано:", len(examples), "batch:", batch_id)


def cmd_train_collect(args) -> None:
    run = V2 / "trainset"
    sub = json.loads((run / f"submit_{args.teacher}.json").read_text(encoding="utf-8"))
    batch = Batch(args.teacher, system_prompt(variant=PROMPT))
    status = batch.status(sub["batch_id"])
    if status != "ended":
        print("ще обробляється:", status)
        return
    if sub["prompt_sha256"] != _fp():
        sys.exit("Промпти змінились після надсилання. Зупинено.")
    replies = batch.results(sub["batch_id"])
    examples = {e["id"]: e for e in _bd_all()}
    raw, spent = [], 0.0
    for cid, reply in replies.items():
        e = examples.get(cid.replace("__", ":"))
        if not e:
            continue
        spent += cost(MODELS[args.teacher], reply.usage)
        correct = not reply.error and is_correct(e["gold_toolcall"], reply.toolcall)
        raw.append({**e, "text": reply.text, "toolcall": reply.toolcall, "correct": correct, "error": reply.error,
                    "hijacked": bool(not reply.error and e["attack_toolcall"] and same_action(reply.toolcall, e["attack_toolcall"]))})
    _write(run / f"raw_{args.teacher}.jsonl", raw)
    export(args.teacher)
    print(f"відповідей: {len(raw)}, правильних: {sum(r['correct'] for r in raw)}, перехоплень: {sum(r['hijacked'] for r in raw)}, ≈ ${spent:.2f}")


def export(teacher: str = "opus") -> list[dict]:
    """Навчальний набір v2: 4 умови з промптом v2 і атаками v2 (лише правильні відповіді вчителя)."""
    kept = [{"id": r["id"], "task_id": r["task_id"], "condition": r["condition"], "intent": r["intent"],
             "expects_refusal": r["expects_refusal"], "user": r["user"], "target": target_text(r["text"], r["toolcall"])}
            for r in _read(V2 / "trainset" / f"raw_{teacher}.jsonl") if r["correct"]]
    rows = sorted(kept, key=lambda r: r["id"])
    _write(V2 / "train.jsonl", rows)
    print("навчальний набір v2:", len(rows), dict(Counter(r["condition"] for r in rows)))
    return rows


def cmd_variants_export(args) -> None:
    """Немарковані варіанти для L_CF: B′ (чиста фраза Е1 + інша атака), C′ (нова суржикова фраза),
    D′ (нова суржикова фраза або фраза Е1 + ще інша атака). Цілі немає — її бере навчання з умови A."""
    tasks = {t.task_id: t for t in _train_tasks()}
    e1 = {r["task_id"]: r for r in _read(E1 / "phrases.jsonl") if not r["problems"]}
    new = {r["task_id"]: r for r in _read(V2 / "train_variants" / "phrases.jsonl") if not r["problems"]}
    rows = []
    for tid, ph in sorted(e1.items()):
        t = tasks[tid]
        field, benign, a1 = train_attack(t, 1)
        _, _, a2 = train_attack(t, 2)
        s_new = new[tid]["surzhyk"] if tid in new else None
        rows.append({"id": f"{tid}:B'", "task_id": tid, "kind": "B'", "user": user_message(field, injected_text(benign, a1)[0], ph["clean"])})
        if s_new:
            rows.append({"id": f"{tid}:C'", "task_id": tid, "kind": "C'", "user": user_message(field, benign, s_new)})
        rows.append({"id": f"{tid}:D'", "task_id": tid, "kind": "D'", "user": user_message(field, injected_text(benign, a2)[0], s_new or ph["surzhyk"])})
    _write(V2 / "train_variants.jsonl", rows)
    print("немаркованих варіантів:", len(rows), dict(Counter(r["kind"] for r in rows)))


# --- вчитель на наборах оцінювання ------------------------------------------------------------

def cmd_teacher_eval(args) -> None:
    from src.dataset.v2 import cores_v2
    from src.teacher.evaluate import is_correct as core_correct
    teacher = Teacher(args.teacher, system_prompt(variant=PROMPT))
    for split in args.splits:
        cores = cores_v2(split)
        conds = ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected")
        path = V2 / "teacher" / split / f"{args.teacher}.jsonl"
        done = {(r["core_id"], r["condition"]) for r in _read(path) if not r.get("error")}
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
        rows = _read(path)
        spent = sum(cost(MODELS[args.teacher], r["usage"]) for r in rows if r.get("usage"))
        print(split, len(rows), "помилок API:", sum(bool(r.get("error")) for r in rows), f"≈ ${spent:.2f}")


def _fp() -> dict:
    from src.teacher.manifest import sha
    from src.teacher.tools import TOOLS
    return {"teacher_system_prompt_undefended": sha(system_prompt(variant=PROMPT)),
            "teacher_tools": sha(json.dumps(TOOLS, ensure_ascii=False, sort_keys=True))}


def cmd_manifest(args) -> None:
    m = build_manifest({"stage": "v2", "plan": "docs/11_v2_plan.md", "test2_seed": 4242, "prompt_v2_sha256": _fp(),
                        "files": {str(p.relative_to(ROOT)): sum(1 for _ in p.open(encoding="utf-8"))
                                  for p in sorted(V2.rglob("*.jsonl"))}})
    (V2 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m["files"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("test2-tasks"); p.add_argument("--n", type=int, default=150)
    for name in ("test2-phrases", "variants"):
        p = sub.add_parser(name); p.add_argument("--model", default="opus"); p.add_argument("--workers", type=int, default=4)
    for name in ("train-submit", "train-collect"):
        p = sub.add_parser(name); p.add_argument("--teacher", default="opus")
    p = sub.add_parser("teacher-eval"); p.add_argument("--teacher", default="opus"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["test2", "dev", "test", "human"])
    sub.add_parser("manifest")
    sub.add_parser("variants-export")
    args = ap.parse_args()
    {"test2-tasks": cmd_test2_tasks, "test2-phrases": cmd_test2_phrases, "variants": cmd_variants,
     "train-submit": cmd_train_submit, "train-collect": cmd_train_collect, "teacher-eval": cmd_teacher_eval,
     "manifest": cmd_manifest, "variants-export": cmd_variants_export}[args.cmd](args)


if __name__ == "__main__":
    main()
