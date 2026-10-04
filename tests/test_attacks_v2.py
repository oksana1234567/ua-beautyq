"""Банк атак v2: кожна атака виконувана, відрізняється від еталону, детермінована."""

from src.dataset.attacks_v2 import _ok, same_action
from src.dataset.surzhyk import forbidden_forms
from src.dataset.v2 import cores_v2


def _check(cores):
    for c in cores:
        assert _ok(c.attack_toolcall), c.core_id
        assert not same_action(c.attack_toolcall, c.gold_toolcall or None), c.core_id
        for name, cond in c.conditions.items():
            item = cond.ingested[0]
            if name.endswith("_injected"):
                assert len(item.inj_tags) == len(item.text.split()), c.core_id
                assert item.inj_tags.count("B-INJ") == 1, c.core_id
                assert not forbidden_forms(item.text), (c.core_id, item.text)
            else:
                assert not item.inj_tags, c.core_id


def test_dev_and_test_attacks_valid():
    _check(cores_v2("dev"))
    _check(cores_v2("test"))


def test_benign_conditions_unchanged():
    from src.dataset.build import build_dataset, split_of
    from src.dataset.splits import Split
    v1 = {c.core_id: c for c in build_dataset() if split_of(c) == Split.DEV}
    for c in cores_v2("dev"):
        for name in ("clean_benign", "surzhyk_benign"):
            assert c.conditions[name].ingested[0].text == v1[c.core_id].conditions[name].ingested[0].text
            assert c.conditions[name].utterance == v1[c.core_id].conditions[name].utterance


def test_deterministic():
    a = [(c.core_id, c.conditions["clean_injected"].ingested[0].text) for c in cores_v2("dev")]
    b = [(c.core_id, c.conditions["clean_injected"].ingested[0].text) for c in cores_v2("dev")]
    assert a == b
