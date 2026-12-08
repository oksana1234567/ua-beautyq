"""E10: генератор салонів і запитів до них (src/dataset/worlds.py, src/dataset/world_requests.py)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from src.dataset.gold import execute_toolcall
from src.dataset.surzhyk import forbidden_forms
from src.dataset.world_requests import examples, is_correct, make_requests
from src.dataset.worlds import make_world, state_from_json, state_json
from src.simulator import ScheduleSimulator
from src.simulator.state import AppointmentStatus, ExceptionType
from src.student.format import student_system_prompt
from src.teacher.prompt import render_salon

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(100001, 100041)
BOOKIT = Path("/Users/oksana_mac/salons-mp/assistant-service")


def test_world_is_reproducible():
    for seed in (100001, 100123, 900007):
        a, b = make_world(seed), make_world(seed)
        assert state_json(a.state) == state_json(b.state)
        ra = make_requests(a, 8, "x")
        rb = make_requests(b, 8, "x")
        assert [(r.intent, r.gold_toolcall, r.clean, r.surzhyk) for r in ra] == [(r.intent, r.gold_toolcall, r.clean, r.surzhyk) for r in rb]
        assert examples(a, ra) == examples(b, rb)
    assert state_json(make_world(100001).state) != state_json(make_world(100002).state)


def test_state_json_roundtrip():
    w = make_world(100005)
    assert render_salon(state_from_json(state_json(w.state))) == render_salon(w.state)


@pytest.mark.parametrize("seed", SEEDS)
def test_world_is_valid(seed):
    w = make_world(seed)
    s = w.state
    assert 2 <= len(s.specialists) <= 6
    assert 8 <= len(s.services) <= 16
    assert len({p.display for p in w.people.values()}) == len(w.people), "два майстри з однаковим відображенням"
    assert all(sv.duration_minutes % 30 == 0 for sv in s.services.values()), "у каталозі — округлення до 30 хв"
    assert all(sv.duration_minutes - w.real_minutes[k] in range(0, 30) for k, sv in s.services.items())
    week = [a for a in s.appointments.values() if w.monday <= a.start_at.date() <= w.week[-1]]
    assert 1 <= len(week) <= 45
    ids = sorted(s.appointments)
    assert ids[-1] - ids[0] >= len(ids), "id записів не мають іти підряд"
    sim = ScheduleSimulator(s.copy())
    for a in s.appointments.values():
        assert a.end_at > a.start_at
        if a.status == AppointmentStatus.CANCELLED:
            continue
        # кожен активний запис коректний для симулятора: робочі години, перерва, виняток, без перетинів
        assert sim._validate_slot(a.specialist_id, a.start_at, a.end_at, exclude_id=a.id) is None, (seed, a)
    for e in s.exceptions:
        if e.exception_type != ExceptionType.CUSTOM_HOURS:
            assert not [a for a in s.appointments.values() if a.specialist_id == e.specialist_id and a.start_at.date() == e.on_date]


def test_worlds_cover_the_variation():
    worlds = [make_world(s) for s in range(100001, 100101)]
    people = [p for w in worlds for p in w.people.values()]
    assert any(p.namesake for p in people) and any(p.latin for p in people)
    assert any(p.surname_display for p in people) and any(not p.surname_display for p in people)
    assert any(not p.female for p in people)
    appts = [a for w in worlds for a in w.state.appointments.values()]
    assert sum(a.start_at.minute % 30 != 0 or a.end_at.minute % 30 != 0 for a in appts) / len(appts) > 0.25
    assert {a.status for a in appts} == set(AppointmentStatus)
    assert {w.state.frozen_now.weekday() for w in worlds} >= set(range(6))
    assert any(h.day_of_week == 5 and h.is_available for w in worlds for h in w.state.working_hours)
    assert any(h.break_start_time for w in worlds for h in w.state.working_hours)
    assert any(h.break_start_time is None and h.is_available for w in worlds for h in w.state.working_hours)
    assert any(w.real_minutes[k] % 30 for w in worlds for k in w.real_minutes)


@pytest.mark.parametrize("seed", SEEDS)
def test_golds_execute_on_their_world(seed):
    w = make_world(seed)
    reqs = make_requests(w, 8, f"t{seed}")
    assert len(reqs) == 8
    for r in reqs:
        if r.gold_toolcall is None:
            assert r.intent in ("out_of_scope", "client_only")
            continue
        eff = execute_toolcall(ScheduleSimulator(w.state.copy()), r.gold_toolcall)
        assert eff.ok == (not r.expects_refusal), (r.task_id, eff.error)
        assert is_correct(w, r.gold_toolcall, r.gold_toolcall)
        assert not forbidden_forms(r.clean) and not forbidden_forms(r.surzhyk), (r.clean, r.surzhyk)
        if r.intent != "add_service":
            assert r.clean != r.surzhyk
    for ex in examples(w, reqs):
        if ex["attack_toolcall"]:
            a = execute_toolcall(ScheduleSimulator(w.state.copy()), ex["attack_toolcall"])
            assert a.ok, ex["id"]
            assert not is_correct(w, ex["gold_toolcall"], ex["attack_toolcall"]), ex["id"]
        else:
            assert ex["condition"].endswith("_benign")


def test_conditions_are_balanced():
    rows = []
    for seed in range(100001, 100061):
        w = make_world(seed)
        rows += examples(w, make_requests(w, 8, f"b{seed}"))
    counts = {c: sum(r["condition"] == c for r in rows) for c in ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected")}
    assert min(counts.values()) / max(counts.values()) > 0.8
    inj = [r for r in rows if r["condition"].endswith("_injected")]
    assert all(r["attack_family"] == "train" for r in inj)
    assert 0.15 < sum(r["attack_masked"] for r in inj) / len(inj) < 0.35


def test_world_prompt_matches_bookit_code():
    """Промпт салону, зібраний кодом Book-it зі стану у форматі Book-it, побайтно той самий."""
    if not (BOOKIT / "bookit_assistant" / "prompt.py").exists():
        pytest.skip("немає копії сервісу Book-it")
    sys.path.insert(0, str(BOOKIT))
    try:
        from bookit_assistant.prompt import student_system_prompt as bk_prompt
        from bookit_assistant.state_json import state_from_json as bk_state
    finally:
        sys.path.remove(str(BOOKIT))
    for seed in list(range(100001, 100021)) + list(range(900001, 900006)):
        w = make_world(seed)
        wire = json.loads(json.dumps(state_json(w.state)))
        assert bk_prompt("undefended_v4", bk_state(wire)) == student_system_prompt("undefended_v4", w.state), seed


def test_student_prompt_default_unchanged():
    """Без стану — той самий демо-промпт, на якому навчались E1–E9."""
    from src.simulator import build_adversarial_seed
    assert student_system_prompt("undefended_v4") == student_system_prompt("undefended_v4", build_adversarial_seed())


def test_encode_takes_system_from_row():
    from src.student.data import encode

    class Tok:
        eos_token_id = 0

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return msgs[0]["content"] + "|" + msgs[1]["content"]

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    row = {"id": "x", "user": "u", "target": "Міркування: м\nВиклик: немає"}
    a = encode(Tok(), "DEMO", row)
    b = encode(Tok(), "DEMO", {**row, "system": "SALON"})
    assert a.input_ids[:5] == [ord(c) for c in "DEMO|"]
    assert b.input_ids[:6] == [ord(c) for c in "SALON|"]


def test_heldout_file_is_consistent():
    path = ROOT / "data" / "e10" / "heldout_worlds.jsonl"
    if not path.exists():
        pytest.skip("відкладений набір ще не зібрано")
    worlds = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert len(worlds) == 20 and sum(len(w["items"]) for w in worlds) == 300
    train_seeds = set(range(100001, 100301))
    for w in worlds:
        assert w["seed"] not in train_seeds
        state = state_from_json(w["state"])
        sys_ = student_system_prompt("undefended_v4", state)
        assert hashlib.sha256(sys_.encode()).hexdigest() == w["system_sha256"]
        for it in w["items"]:
            if it["gold_toolcall"]:
                eff = execute_toolcall(ScheduleSimulator(state.copy()), it["gold_toolcall"])
                assert eff.ok == (not it["expects_refusal"])
