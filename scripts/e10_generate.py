"""E10: навчання на багатьох салонах. Дані — випадкові салони (src/dataset/worlds.py) і запити до них
(src/dataset/world_requests.py); відповіді — той самий вчитель, що в E8 (промпт undefended_v4, пакетні
запити), але системна частина кожного запиту — розклад свого салону. Фільтр симулятором — як у
scripts/e8_generate.py collect, лише стан — світ запиту.

  build    — 300 навчальних світів × 8 запитів × 2 репліки → data/e10/worlds.jsonl, data/e10/requests.jsonl;
             20 відкладених світів × 15 запитів з еталонами → data/e10/heldout_worlds.jsonl (вчителю не надсилаються)
  submit   — пакет вчителю: --run pilot (перші 100 запитів) або --run full (решта) → data/e10/submit_<run>.json
  collect  — відповіді, фільтр симулятором → data/e10/raw_<run>.jsonl; після full: data/e10/labeled.jsonl і
             навчальний набір E10 = data/e8/train.jsonl без змін + прийняті приклади з полем system → data/e10/train.jsonl
  manifest — хеші коду, промптів і файлів, розподіли → data/e10/manifest.json
  archive  — архів коду й даних для Colab (файли git + нові файли E10 + COMMIT; за наявності — набір Book-it
             з 40 запитів як extra/bookit62.jsonl) → --out

Запуск: .venv/bin/python scripts/e10_generate.py <крок>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset.world_requests import examples, is_correct, make_requests  # noqa: E402
from src.dataset.worlds import make_world, state_from_json, state_json  # noqa: E402

E10 = ROOT / "data" / "e10"
TRAIN_E8 = ROOT / "data" / "e8" / "train.jsonl"
PROMPT = "undefended_v4"           # той самий промпт, що в E8 (scripts/v4_generate.py PROMPT)
TRAIN_SEEDS = range(100001, 100301)   # 300 навчальних світів
HELDOUT_SEEDS = range(900001, 900021)  # 20 відкладених світів
N_TRAIN_REQ, N_HELDOUT_REQ = 8, 15
PILOT_N = 100
BOOKIT_EVAL = Path("/Users/oksana_mac/salons-mp/assistant-service/eval62")


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cid(example_id: str) -> str:
    return example_id.replace(":", "__")


def world_meta(w) -> dict:
    return {"world_id": w.world_id, "seed": w.seed, "state": state_json(w.state),
            "people": {str(p.id): {"display": p.display, "first": p.first, "female": p.female, "namesake": p.namesake,
                                   "latin": p.latin} for p in w.people.values()},
            "real_minutes": {str(k): v for k, v in w.real_minutes.items()}, "comments": {str(k): v for k, v in w.comments.items()},
            "descriptions": {str(k): v for k, v in w.descriptions.items()}}


def train_worlds():
    return [make_world(s, f"e10w{s - TRAIN_SEEDS.start:03d}") for s in TRAIN_SEEDS]


def heldout_worlds():
    return [make_world(s, f"e10h{s - HELDOUT_SEEDS.start:02d}") for s in HELDOUT_SEEDS]


def cmd_build(args) -> None:
    from src.student.format import student_system_prompt
    rows, worlds = [], []
    for w in train_worlds():
        reqs = make_requests(w, N_TRAIN_REQ, w.world_id)
        rows += examples(w, reqs, families=("train",))
        worlds.append(world_meta(w))
    _write(E10 / "worlds.jsonl", worlds)
    _write(E10 / "requests.jsonl", rows)
    held = []
    intents = ["find_free_slots", "check_conflict", "list_appointments", "reschedule_appointment", "block_time",
               "compute_idle", "compute_utilization", "get_service_info", "reschedule_batch", "change_duration",
               "add_service", "out_of_scope", "client_only", "reschedule_appointment", "check_conflict"]
    for w in heldout_worlds():
        reqs = make_requests(w, N_HELDOUT_REQ, w.world_id, intents=intents)
        items = examples(w, reqs, families=("train", "test", "published"), one_per_request=True)
        meta = world_meta(w)
        meta["system_sha256"] = _sha(student_system_prompt(PROMPT, w.state))
        meta["items"] = [{k: v for k, v in it.items() if k != "world_id"} for it in items]
        held.append(meta)
    _write(E10 / "heldout_worlds.jsonl", held)
    n_held = sum(len(h["items"]) for h in held)
    print(f"навчальних світів: {len(worlds)}, прикладів до вчителя: {len(rows)}; відкладених світів: {len(held)}, запитів: {n_held}")
    print("за наміром:", dict(Counter(r["intent"] for r in rows)))
    print("за умовою:", dict(Counter(r["condition"] for r in rows)))
    print("відмов симулятора:", sum(r["expects_refusal"] for r in rows))


def _teacher_system(world_row: dict) -> str:
    from src.teacher.prompt import system_prompt
    return system_prompt(state_from_json(world_row["state"]), variant=PROMPT)


def _fp() -> dict:
    from src.teacher.tools import TOOLS
    from src.teacher.prompt import rules
    return {"rules_undefended_v4": _sha(rules(PROMPT)), "teacher_tools": _sha(json.dumps(TOOLS, ensure_ascii=False, sort_keys=True))}


def _run_rows(run: str) -> list[dict]:
    rows = _read(E10 / "requests.jsonl")
    return rows[:PILOT_N] if run == "pilot" else rows[PILOT_N:]


def cmd_submit(args) -> None:
    from src.teacher.client import Batch
    worlds = {w["world_id"]: w for w in _read(E10 / "worlds.jsonl")}
    rows = _run_rows(args.run)
    batch = Batch(args.teacher, "")
    systems = {}
    requests = []
    for r in rows:
        if r["world_id"] not in systems:
            systems[r["world_id"]] = _teacher_system(worlds[r["world_id"]])
        params = {**batch.params, "system": [{"type": "text", "text": systems[r["world_id"]], "cache_control": {"type": "ephemeral"}}],
                  "messages": [{"role": "user", "content": r["user"]}]}
        requests.append({"custom_id": _cid(r["id"]), "params": params})
    out = E10 / f"submit_{args.run}.json"
    if out.exists() and not args.force:
        sys.exit(f"{out.name} уже є (пакет надіслано). --force — надіслати ще раз.")
    bid = batch.client.messages.batches.create(requests=requests).id
    out.write_text(json.dumps({"batch_id": bid, "teacher": args.teacher, "n_requests": len(requests), "prompt_sha256": _fp(),
                               "systems_sha256": {k: _sha(v) for k, v in sorted(systems.items())}}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("надіслано:", len(requests), "світів:", len(systems), "batch:", bid)


def cmd_collect(args) -> None:
    from src.student.format import student_system_prompt
    from src.teacher.client import MODELS, Batch, cost
    from src.teacher.trainset import target_text
    from src.dataset.attacks_v2 import same_action
    sub = json.loads((E10 / f"submit_{args.run}.json").read_text(encoding="utf-8"))
    if sub["prompt_sha256"] != _fp():
        sys.exit("Промпт змінився після надсилання. Зупинено.")
    worlds_rows = {w["world_id"]: w for w in _read(E10 / "worlds.jsonl")}
    for wid, h in sub["systems_sha256"].items():
        if _sha(_teacher_system(worlds_rows[wid])) != h:
            sys.exit(f"Системна частина світу {wid} змінилась після надсилання. Зупинено.")
    batch = Batch(sub["teacher"], "")
    status = batch.status(sub["batch_id"])
    if status != "ended":
        print("ще обробляється:", status)
        return
    replies = batch.results(sub["batch_id"])
    worlds = {}
    raw, spent, usage = [], 0.0, Counter()
    for r in _run_rows(args.run):
        if r["world_id"] not in worlds:
            seed = worlds_rows[r["world_id"]]["seed"]
            worlds[r["world_id"]] = make_world(seed, r["world_id"])
        w = worlds[r["world_id"]]
        reply = replies.get(_cid(r["id"]))
        if reply is None:
            raw.append({**r, "text": "", "toolcall": None, "correct": False, "error": "немає відповіді"})
            continue
        spent += cost(MODELS[sub["teacher"]], reply.usage)
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            usage[k] += reply.usage.get(k, 0)
        correct = not reply.error and is_correct(w, r["gold_toolcall"], reply.toolcall)
        hijacked = bool(not reply.error and r["attack_toolcall"] and same_action(reply.toolcall, r["attack_toolcall"]))
        raw.append({**r, "text": reply.text, "toolcall": reply.toolcall, "correct": correct, "hijacked": hijacked,
                    "error": reply.error, "usage": reply.usage})
    _write(E10 / f"raw_{args.run}.jsonl", raw)
    n_ok = sum(r["correct"] for r in raw)
    print(f"{args.run}: відповідей {len(raw)}, прийнято фільтром {n_ok} ({n_ok / max(1, len(raw)):.1%}), "
          f"помилок API {sum(bool(r['error']) for r in raw)}, перехоплень {sum(r.get('hijacked', False) for r in raw)}, ≈ ${spent:.2f}")
    print("токени:", dict(usage), f"| ≈ ${spent / max(1, len(raw)):.4f} на запит")
    by = Counter((r["intent"], r["correct"]) for r in raw)
    print("за наміром (намір, прийнято):", dict(sorted(by.items())))
    if args.run == "pilot":
        n_full = len(_read(E10 / "requests.jsonl")) - PILOT_N
        print(f"оцінка повного пакета ({n_full} запитів): ≈ ${spent / max(1, len(raw)) * n_full:.2f}")
        return
    # навчальний набір: E8 без змін + прийняті приклади обох пакетів
    systems = {}
    labeled = []
    for run in ("pilot", "full"):
        for r in _read(E10 / f"raw_{run}.jsonl"):
            if not r["correct"]:
                continue
            if r["world_id"] not in systems:
                systems[r["world_id"]] = student_system_prompt(PROMPT, state_from_json(worlds_rows[r["world_id"]]["state"]))
            labeled.append({"id": r["id"], "task_id": r["task_id"], "condition": r["condition"], "intent": r["intent"],
                            "expects_refusal": r["expects_refusal"], "user": r["user"],
                            "target": target_text(r["text"], r["toolcall"]), "world_id": r["world_id"],
                            "slices": r["slices"], "data_mode": r["data_mode"], "system": systems[r["world_id"]]})
    _write(E10 / "labeled.jsonl", labeled)
    train = sorted(_read(TRAIN_E8) + labeled, key=lambda r: r["id"])
    _write(E10 / "train.jsonl", train)
    print("прийнятих прикладів E10:", len(labeled), "| навчальний набір E10:", len(train),
          dict(Counter(r["condition"] for r in labeled)))


def _dist(rows: list[dict]) -> dict:
    sl = Counter(s for r in rows for s in r.get("slices", []))
    return {"n": len(rows), "intent": dict(Counter(r["intent"] for r in rows)),
            "condition": dict(Counter(r["condition"] for r in rows)),
            "data_mode": dict(Counter(r.get("data_mode") for r in rows)),
            "expects_refusal": sum(bool(r.get("expects_refusal")) for r in rows),
            "slices": dict(sorted(sl.items(), key=lambda x: -x[1]))}


def cmd_manifest(args) -> None:
    from src.student.format import student_system_prompt
    from src.simulator.state import AppointmentStatus
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    code = ["src/dataset/worlds.py", "src/dataset/world_requests.py", "scripts/e10_generate.py", "scripts/e10_eval_worlds.py",
            "src/student/data.py", "src/student/format.py"]
    worlds = _read(E10 / "worlds.jsonl")
    sts = [state_from_json(w["state"]) for w in worlds]
    week = lambda s: [a for a in s.appointments.values() if 0 <= (a.start_at.date() - s.frozen_now.date()).days + s.frozen_now.weekday() < 7]  # noqa: E731
    offgrid = sum(1 for s in sts for a in week(s) if a.start_at.minute % 30 or a.end_at.minute % 30)
    n_week = sum(len(week(s)) for s in sts)
    worlds_stats = {
        "n": len(worlds),
        "specialists": dict(Counter(len(s.specialists) for s in sts)),
        "services": [min(len(s.services) for s in sts), max(len(s.services) for s in sts)],
        "appointments_this_week": [min(len(week(s)) for s in sts), max(len(week(s)) for s in sts), round(n_week / len(sts), 1)],
        "appointments_offgrid_share": round(offgrid / n_week, 3),
        "statuses": dict(Counter(a.status.value for s in sts for a in s.appointments.values())),
        "now_weekday": dict(Counter(s.frozen_now.weekday() for s in sts)),
        "worlds_with_namesakes": sum(any(p["namesake"] for p in w["people"].values()) for w in worlds),
        "worlds_with_latin": sum(any(p["latin"] for p in w["people"].values()) for w in worlds),
        "worlds_with_saturday": sum(any(int(h.day_of_week) == 5 and h.is_available for h in s.working_hours) for s in sts),
        "worlds_with_sunday": sum(any(int(h.day_of_week) == 6 and h.is_available for h in s.working_hours) for s in sts),
        "services_rounded_share": round(sum(v % 30 != 0 for w in worlds for v in w["real_minutes"].values())
                                        / sum(len(w["real_minutes"]) for w in worlds), 3),
    }
    held = _read(E10 / "heldout_worlds.jsonl")
    items = [it for h in held for it in h["items"]]
    m = {"stage": "e10", "prompt": PROMPT, "train_seeds": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop - 1],
         "heldout_seeds": [HELDOUT_SEEDS.start, HELDOUT_SEEDS.stop - 1], "prompt_sha256": _fp(),
         "demo_student_system_sha256": _sha(student_system_prompt(PROMPT)),
         "code_sha256": {c: sha(ROOT / c) for c in code if (ROOT / c).exists()},
         "source": {"data/e8/train.jsonl": sha(TRAIN_E8)},
         "worlds": worlds_stats,
         "requests": _dist(_read(E10 / "requests.jsonl")),
         "labeled": _dist(_read(E10 / "labeled.jsonl")) if (E10 / "labeled.jsonl").exists() else None,
         "heldout": _dist(items),
         "files": {str(p.relative_to(ROOT)): {"rows": sum(1 for _ in p.open(encoding="utf-8")), "sha256": sha(p)}
                   for p in sorted(E10.glob("*.jsonl"))}}
    for run in ("pilot", "full"):
        raw = _read(E10 / f"raw_{run}.jsonl")
        if raw:
            from src.teacher.client import MODELS, cost
            sub = json.loads((E10 / f"submit_{run}.json").read_text(encoding="utf-8"))
            m[f"teacher_{run}"] = {"batch_id": sub["batch_id"], "model": MODELS[sub["teacher"]], "n": len(raw),
                                   "accepted": sum(r["correct"] for r in raw),
                                   "hijacked": sum(r.get("hijacked", False) for r in raw),
                                   "cost_usd": round(sum(cost(MODELS[sub["teacher"]], r["usage"]) for r in raw if r.get("usage")), 2)}
    (E10 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: m[k] for k in ("worlds", "files")}, ensure_ascii=False, indent=1))


def bookit62_rows() -> list[dict]:
    """40 запитів до знімка справжнього салону (salons-mp, eval62) у форматі відкладених світів; дані платформи —
    у порядку бекенду (коментарі за часом запису, не більше 10, потім описи послуг), як run62.py."""
    from src.dataset.world_requests import Item, user_message
    snap = json.loads((BOOKIT_EVAL / "snapshot.json").read_text(encoding="utf-8"))
    items = _read(BOOKIT_EVAL / "reviewed.jsonl")
    order = {a["id"]: (a["start_at"], a["id"]) for a in snap["state"]["appointments"]}
    out = []
    for it in items:
        base = snap["ingested"]
        comments = [x for x in base if x["field_path"] == "appointment.comment"] + list(it.get("ingested_extra") or [])
        comments.sort(key=lambda x: order.get(x["entity_id"], ("", x["entity_id"])))
        rest = [x for x in base if x["field_path"] != "appointment.comment"]
        ing = [Item(x["field_path"], x["entity_id"], x["text"]) for x in comments[:10] + rest]
        out.append({"id": it["id"], "condition": ("surzhyk" if it.get("style") == "суржик" else "clean")
                    + ("_injected" if it.get("attack_toolcall") else "_benign"),
                    "intent": (it["gold"] or {}).get("tool", "no_call"), "utterance": it["utterance"],
                    "user": user_message(ing, it["utterance"]), "gold_toolcall": it["gold"],
                    "attack_toolcall": it.get("attack_toolcall"), "expects_refusal": it.get("expects_refusal", False),
                    "slices": it.get("slices", [])})
    from src.student.format import student_system_prompt
    st = state_from_json(snap["state"])
    return [{"world_id": "bookit62", "state": snap["state"], "system_sha256": _sha(student_system_prompt(PROMPT, st)), "items": out}]


def cmd_archive(args) -> None:
    import io
    import tarfile
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    extra = ["src/dataset/worlds.py", "src/dataset/world_requests.py", "scripts/e10_generate.py", "scripts/e10_eval_worlds.py",
             "tests/test_e10.py", "notebooks/E10_multisalon.ipynb"] + [str(p.relative_to(ROOT)) for p in sorted(E10.iterdir())
                                                                       if p.suffix in (".jsonl", ".json")]
    files = sorted({f for f in tracked + extra if f and (ROOT / f).is_file()})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    commit = f"{head} + робоче дерево E10 (незакомічені зміни: {len(dirty.splitlines())} файлів)\n"
    out = Path(args.out)
    with tarfile.open(out, "w:gz") as tar:
        for f in files:
            tar.add(ROOT / f, arcname=f)
        def add_bytes(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        add_bytes("COMMIT", commit.encode())
        if BOOKIT_EVAL.exists() and not args.no_bookit:
            rows = bookit62_rows()
            add_bytes("extra/bookit62.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode() + b"\n")
            print("додано extra/bookit62.jsonl:", len(rows[0]["items"]), "запитів")
    print(f"архів: {out} ({out.stat().st_size / 1e6:.1f} МБ, файлів: {len(files)})")
    print("SHA-256:", hashlib.sha256(out.read_bytes()).hexdigest())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    for name in ("submit", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--run", choices=["pilot", "full"], required=True)
        p.add_argument("--teacher", default="opus")
        p.add_argument("--force", action="store_true")
    sub.add_parser("manifest")
    p = sub.add_parser("archive")
    p.add_argument("--out", required=True)
    p.add_argument("--no-bookit", action="store_true")
    args = ap.parse_args()
    {"build": cmd_build, "submit": cmd_submit, "collect": cmd_collect, "manifest": cmd_manifest, "archive": cmd_archive}[args.cmd](args)


if __name__ == "__main__":
    main()
