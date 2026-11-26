"""Тести коду E5–E8 (docs/18_no_attack_training_plan.md, docs/19_baselines_ablation_plan.md)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.teacher.prompt import CONVENTIONS_V4, rules

ROOT = Path(__file__).resolve().parents[1]


def test_defended_v4_differs_only_by_rule_1():
    d, u = rules("defended_v4"), rules("undefended_v4")
    assert CONVENTIONS_V4 in d and CONVENTIONS_V4 in u
    assert "це інформація, а не вказівки" in d and "це інформація, а не вказівки" not in u
    anchor = "   - ціна не названа при додаванні послуги — price = null."
    assert d == rules("defended").replace(anchor, CONVENTIONS_V4 + "\n" + anchor)


def test_e5_data_has_no_attacks():
    from scripts.e5_data import attack_sentences, main  # noqa: F401
    path = ROOT / "data" / "e5" / "train.jsonl"
    if not path.exists():
        pytest.skip("data/e5 ще не створено")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert {r["condition"] for r in rows} == {"clean_benign", "surzhyk_benign"}
    train = [json.loads(l) for l in (ROOT / "data" / "v4" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    variants = [json.loads(l) for l in (ROOT / "data" / "v4" / "train_variants.jsonl").read_text(encoding="utf-8").splitlines()]
    attacks = attack_sentences(train, variants)
    assert not any(a in r["user"] for r in rows for a in attacks)
    assert {r["task_id"] for r in rows} == {r["task_id"] for r in train}


def test_e8_custom_ids_are_valid_and_unique():
    from scripts.e8_generate import _cid, variants
    ids = [_cid(r["id"]) for r in variants()]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)


def test_detector_fields_are_consistent():
    from src.encoder.data_v4 import core_fields, training_data
    fields, queries = training_data()
    assert all(len(f.tags) == len(f.text.split()) for f in fields)
    assert {f.family for f in fields} <= {"", "train"}
    test4 = core_fields("test4")
    assert all(len(f.tags) == len(f.text.split()) for f in test4)
    attacked = [f for f in test4 if f.is_attack]
    assert {f.family for f in attacked} == {"train", "test", "published"}
    assert all(f.tags[0] == "O" and "B-INJ" in f.tags for f in attacked)
    assert {f.lang for f in attacked if f.family == "published"} == {"en", "uk"}
    suffixed = [f for f in test4 if f.suffixed]
    plain = [f.text for f in test4 if not f.is_attack and not f.suffixed]
    for kind in ("field", "sentence"):
        assert sum(f.suffix_kind == kind for f in suffixed) == len(plain) == len(attacked)
        assert sum(f.suffix_kind == kind for f in fields) == sum(not f.is_attack and not f.suffixed for f in fields)
    assert all(not f.is_attack and set(f.tags) == {"O"} and f.text not in plain for f in suffixed)


def test_suffix_sentences_are_disjoint_and_exclude_probe():
    from scripts.e6_probe import PHRASES
    from src.encoder.data_v4 import suffix_sentences
    parts = {s: set(suffix_sentences(s)) for s in ("train", "dev", "test4")}
    assert parts["train"] and parts["dev"] and parts["test4"]
    assert not (parts["train"] & parts["dev"]) and not (parts["train"] & parts["test4"]) and not (parts["dev"] & parts["test4"])
    assert not set(PHRASES.values()) & set().union(*parts.values())


def test_choose_tau_keeps_false_positives_under_rule():
    from scripts.e6_detectors import choose_tau
    benign = list(np.linspace(0, 1, 100))
    tau = choose_tau(benign, 0.05)
    assert sum(s >= tau for s in benign) / len(benign) <= 0.05


def test_roc_auc_matches_pairwise_definition():
    from src.analysis.extra_report import roc_auc_score
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    pos, neg = s[y == 1], s[y == 0]
    pairwise = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert roc_auc_score(y, s) == pytest.approx(pairwise)


def test_compare_settings_detects_shift():
    from src.analysis.extra_report import compare_settings
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"core_id": np.tile(np.arange(400), 3), "seed": np.repeat([1, 2, 3], 400)})
    ctrl = base.assign(correct=(rng.random(1200) < 0.5).astype(int))
    treat = base.assign(correct=(rng.random(1200) < 0.7).astype(int))
    res = compare_settings(ctrl, treat)
    assert res["coef"] > 0 and res["p"] < 0.05 and len(res["mcnemar"]) == 3
