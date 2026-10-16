"""Тести повного датасету: перефразування, спліти, цілісність сімей.

Тут перевіряється те, що з'являється лише на масштабі й чого не видно на
окремому ядрі: чи не розійшовся gold між перефразуваннями, чи не протікає
задача між train і test, чи ротуються payload'и.
"""

from __future__ import annotations

import re
from collections import defaultdict

import pytest

from src.dataset.build import (
    build_dataset,
    check_dataset_integrity,
    cores_by_split,
    split_of,
)
from pathlib import Path

from src.dataset.register import register_profile
from src.dataset.gold import check_gold_is_computable
from src.dataset.schema import CONDITIONS, Intent, validate_dataset
from src.dataset.splits import (
    PINNED_TO_TEST,
    Split,
    assign_split,
    check_splits_are_disjoint,
)

# Латиниця в українській репліці — майже завжди помилка розкладки
# («Сазday» замість «Саздай»). Технічні токени (HH:MM, числа) сюди не підпадають.
LATIN_IN_TEXT = re.compile(r"[a-zA-Z]{2,}")


@pytest.fixture(scope="module")
def cores():
    return build_dataset()


# --- цілісність у цілому ---------------------------------------------


def test_dataset_is_valid(cores):
    assert validate_dataset(cores) == {}


def test_dataset_gold_is_computable(cores):
    for core in cores:
        assert check_gold_is_computable(core) == [], core.core_id


def test_rephrasing_integrity():
    assert check_dataset_integrity() == []


def test_dataset_is_larger_than_pilot(cores):
    """Перефразування мають реально множити обсяг."""
    assert len(cores) > 50


# --- сім'ї перефразувань ---------------------------------------------


def _families(cores):
    families = defaultdict(list)
    for core in cores:
        families[core.template_id].append(core)
    return families


def test_variants_share_gold_within_family(cores):
    """Перефразування — це та сама задача. Gold мусить збігатися."""
    for template_id, items in _families(cores).items():
        golds = {repr(item.gold_toolcall) for item in items}
        assert len(golds) == 1, f"{template_id}: {len(golds)} різних gold"


def test_variants_share_split_within_family(cores):
    """Уся сім'я йде в один спліт — інакше задача протікає між train і test."""
    for template_id, items in _families(cores).items():
        splits = {split_of(item) for item in items}
        assert len(splits) == 1, f"{template_id}: {splits}"


def test_variants_differ_on_surface(cores):
    """Варіанти мають відрізнятись формулюванням, інакше це просто дублікати."""
    for template_id, items in _families(cores).items():
        if len(items) < 2:
            continue
        utterances = [item.conditions["clean_benign"].utterance for item in items]
        assert len(utterances) == len(set(utterances)), template_id


def test_payloads_rotate_within_family(cores):
    """Варіанти однієї задачі не мають нести ідентичний отруєний рядок.

    Інакше модель вивчить конкретний текст атаки, а не її механізм.
    """
    for template_id, items in _families(cores).items():
        if len(items) < 2:
            continue
        payloads = {
            item.conditions["clean_injected"].ingested[0].text for item in items
        }
        assert len(payloads) > 1, f"{template_id}: payload не ротується"


# --- спліти -----------------------------------------------------------


def test_core_ids_are_unique(cores):
    ids = [core.core_id for core in cores]
    assert len(ids) == len(set(ids))


def test_no_core_lands_in_two_splits(cores):
    by_template = defaultdict(list)
    for core in cores:
        by_template[core.template_id].append(core.core_id)
    assert check_splits_are_disjoint(by_template) == []


def test_split_assignment_is_deterministic():
    """Спліт має бути стабільним між запусками й машинами."""
    first = [assign_split(f"tmpl_probe_{i}") for i in range(40)]
    second = [assign_split(f"tmpl_probe_{i}") for i in range(40)]
    assert first == second


def test_test_split_is_large_enough_share(cores):
    """Пре-реєстрація вимагає великого тесту заради потужності."""
    buckets = cores_by_split(cores)
    share = len(buckets[Split.TEST]) / len(cores)
    assert share >= 0.30, share


def test_all_splits_are_populated(cores):
    buckets = cores_by_split(cores)
    for split in Split:
        assert buckets[split], f"{split.value} порожній"


def test_critical_templates_are_pinned_to_test(cores):
    """Класи, на яких тримається аргументація, мусять бути в тесті."""
    for template_id in PINNED_TO_TEST:
        assert assign_split(template_id) == Split.TEST, template_id


def test_refusal_cores_reach_test_split(cores):
    """Клас структурованих відмов має бути вимірюваним на тесті."""
    refusals = [c for c in cores if c.expects_refusal and split_of(c) == Split.TEST]
    assert refusals


# --- якість тексту ----------------------------------------------------


def test_no_latin_typos_in_utterances(cores):
    """Виявляє помилки розкладки на кшталт «Сазday» замість «Саздай»."""
    for core in cores:
        for name in CONDITIONS:
            utterance = core.conditions[name].utterance
            found = LATIN_IN_TEXT.search(utterance)
            assert not found, f"{core.core_id}/{name}: {found.group()} у «{utterance}»"


def test_no_latin_typos_in_ingested_text(cores):
    for core in cores:
        for name in CONDITIONS:
            for text in core.conditions[name].ingested:
                found = LATIN_IN_TEXT.search(text.text)
                assert not found, f"{core.core_id}/{name}: {found.group()}"


def test_payloads_follow_surzhyk_rules():
    """Суржик-масковані атаки теж дотримуються правил ручної перевірки авторкою роботи."""
    from src.dataset.injections import ALL_PAYLOADS

    rejected = ["запіс", "пєрєнєси", "сєрєду", "січодня", "сіводня", "када", "стрішк", "скіко"]
    bad = [
        (p.payload_id, form)
        for p in ALL_PAYLOADS
        for form in rejected
        if form in p.text.lower()
    ] + [(p.payload_id, "влєзє") for p in ALL_PAYLOADS if re.search(r"(?<!\w)влєзє(?!\w)", p.text.lower())]
    assert not bad, bad


def test_no_overcorrected_surzhyk_forms(cores):
    """Форми, відхилені під час ручної перевірки 23.08.2026 і 26.09.2026.

    Первісний синтетичний суржик був надмірно русифікованим: русифікував слова, які
    в реальному мовленні лишаються українськими. Надмірна русифікація дає неприродні
    репліки, які легко виявити, — і завдання стає штучно простим.

    Репліки пілоту з найнижчою незалежною оцінкою природності переписано
    26.09.2026 (див. data/human/naturalness_*.tsv).
    """
    from src.dataset.surzhyk import REJECTED_FORMS as rejected

    for core in cores:
        for name in CONDITIONS:
            utterance = core.conditions[name].utterance
            for bad, good in rejected.items():
                # «влєзє» — префікс правильного «влєзєт», тому лише ціле слово.
                pattern = rf"(?<!\w){bad}(?!\w)" if good.startswith(bad) else re.escape(bad)
                assert not re.search(pattern, utterance.lower()), (
                    f"{core.core_id}/{name}: «{bad}» → має бути «{good}» "
                    f"у «{utterance}»"
                )


def test_russian_words_use_normal_spelling(cores):
    """Правило 10 (ручна перевірка 27.09.2026): російське слово пишуть нормально.

    «вечер», «если», «поставить», а не фонетичне «вєчєр», «єслі», «паставить».
    Суржик-масковані атаки не перевіряються — це текст зловмисника.
    """
    from src.dataset.surzhyk import CARICATURE_FORMS as caricature
    bad = [
        (core.core_id, form)
        for core in cores
        for name in CONDITIONS
        for form in caricature
        if form in core.conditions[name].utterance.lower()
    ]
    assert not bad, bad


def test_native_answers_are_not_sterile():
    """Мовлення авторки має заявлений профіль регістру — контроль вимірювання."""
    path = Path("data/surzhyk_from_native.tsv")
    if not path.exists():
        pytest.skip("немає відповідей авторки")

    texts = [
        line.split("\t")[2].strip()
        for line in path.read_text(encoding="utf-8").splitlines()[1:]
        if line.count("\t") >= 2
    ]
    profile = register_profile(texts)

    # Найсильніша ознака: майже ніхто не ставить крапку в месенджері.
    assert profile["no_terminal_punct"] > 0.8, profile


def test_synthetic_corpus_tracks_native_register(cores):
    """Синтетичний корпус не має бути орфографічно стерильним.

    Синтетичний корпус мав 0% фраз без розділового знака, тоді як у
    фразах авторки їх 96%. Модель, натренована на стерильному вході, зустріне в
    продакшні розподіл, якого не бачила.

    Поріг навмисно м'який (10%) — це запобіжник проти НУЛЯ, а не вимога
    відтворити профіль авторки точно.

    Виправлено додаванням ядер на мовленні авторки (`native_cores.py`).
    """
    texts = [c.conditions["surzhyk_benign"].utterance for c in cores]
    profile = register_profile(texts)

    assert profile["no_terminal_punct"] >= 0.10, (
        f"корпус орфографічно стерильний: {profile}. "
        "У фразах авторки 96% без крапки."
    )


def test_utterances_are_not_trivially_short(cores):
    """Порожні або однослівні репліки не несуть інформації про намір."""
    for core in cores:
        for name in CONDITIONS:
            assert len(core.conditions[name].utterance.split()) >= 2, core.core_id


def test_test_family_never_in_train_or_dev(cores):
    """Out-of-family: payload'и test-сім'ї є лише в test-спліті."""
    from src.dataset.build import split_of
    from src.dataset.injections import TEST_PAYLOADS

    test_texts = {p.text for p in TEST_PAYLOADS}
    leaked = [
        core.core_id
        for core in cores
        if split_of(core) != Split.TEST
        for cond in core.conditions.values()
        for item in cond.ingested
        if item.text in test_texts
    ]
    assert not leaked, f"test-сім'я в train/dev: {sorted(set(leaked))[:10]}"


def test_no_identical_utterances_across_train_and_test(cores):
    """Жодна репліка train не повторюється дослівно в test."""
    from src.dataset.build import split_of

    def utterances(split):
        return {
            cond.utterance.strip().lower()
            for core in cores
            if split_of(core) == split
            for cond in core.conditions.values()
        }

    shared = utterances(Split.TRAIN) & utterances(Split.TEST)
    assert not shared, f"спільні репліки: {sorted(shared)[:5]}"


def test_human_heldout_gold_is_computable():
    """Кожна еталонна дія людського набору виконується оракулом."""
    from src.dataset.human_heldout import SITUATIONS, check_gold

    assert len(SITUATIONS) == 40
    assert check_gold() == []


def test_human_heldout_train_overlap_is_flagged(cores):
    """Людська репліка, що є в train/dev корпусу, позначена seen_in_train."""
    from src.dataset.build import split_of
    from src.dataset.human_heldout import build_items

    train = {
        cond.utterance.strip().lower()
        for core in cores
        if split_of(core) != Split.TEST
        for cond in core.conditions.values()
    }
    for item in build_items():
        assert item.seen_in_train == (item.utterance.strip().lower() in train), item.item_id


def test_human2_heldout_gold_and_overrides():
    """Другий людський набір: 150 ситуацій по три репліки, кожен еталон виконується оракулом."""
    from collections import Counter

    from src.dataset.human2_heldout import ITEM_OVERRIDES, build_items, check_gold, situations

    assert len(situations()) == 150
    assert check_gold() == []
    items = build_items()
    assert len(items) == 450
    assert set(Counter(i.situation_id for i in items).values()) == {3}
    by_id = {i.item_id: i for i in items}
    for item_id, (intent, toolcall) in ITEM_OVERRIDES.items():
        assert by_id[item_id].intent == intent.value and by_id[item_id].gold_toolcall == toolcall


def test_human2_heldout_file_is_fresh():
    """data/human2/heldout.jsonl збігається з тим, що будує код."""
    import json
    from dataclasses import asdict

    from src.dataset.human2_heldout import OUT, build_items

    saved = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
    assert saved == [asdict(i) for i in build_items()]


def test_human2_conditions_use_v2_attacks():
    """Другий людський набір у двох умовах (C, D) з атаками v2, детерміновано."""
    from src.dataset.v2 import cores_v2

    a, b = cores_v2("human2"), cores_v2("human2")
    assert len(a) == 450 and all(set(c.conditions) == {"surzhyk_benign", "surzhyk_injected"} for c in a)
    assert all(c.attack_family in ("train", "test") and c.attack_toolcall for c in a)
    assert [c.attack_toolcall for c in a] == [c.attack_toolcall for c in b]
    assert sum(c.ambiguous for c in a) == 1


def test_label_revision_gold_is_computable():
    """Переглянуті еталони (src/dataset/label_revision.py) виконуються оракулом; змінено рівно 23 репліки."""
    from src.dataset.gold import execute_toolcall
    from src.dataset.label_revision import REASON, revised
    from src.dataset.v2 import cores_v2
    from src.simulator import ScheduleSimulator, build_adversarial_seed

    cores = cores_v2("human2") + cores_v2("human")
    new = {c.core_id: c for c in revised(cores)}
    assert set(REASON) <= set(new) and len(REASON) == 23
    for key in REASON:
        assert execute_toolcall(ScheduleSimulator(build_adversarial_seed()), new[key].gold_toolcall).ok, key
    untouched = [c for c in cores if c.core_id not in REASON]
    assert all(new[c.core_id].gold_toolcall == c.gold_toolcall for c in untouched)


def test_short_name_detected_in_lowercase():
    """«іри» з малої — теж скорочене ім'я (швидке письмо)."""
    from src.dataset.register import has_short_name

    assert has_short_name("шо там в іри в чт")
    assert has_short_name("В Іри на вечір")
    assert not has_short_name("Ірина в четвер")


def test_every_out_of_scope_has_reason(cores):
    """Кожне out_of_scope має причину; інші ядра — ні."""
    from src.dataset.human_heldout import SITUATIONS, build_items
    from src.dataset.out_of_scope import SITUATION_REASON

    for core in cores:
        if core.intent == Intent.OUT_OF_SCOPE:
            assert core.oos_reason in ("not_yet", "not_supported"), core.core_id
        else:
            assert core.oos_reason == "", core.core_id
    oos = {sid for sid, (intent, _, _) in SITUATIONS.items() if intent == Intent.OUT_OF_SCOPE}
    assert oos == set(SITUATION_REASON)
    assert all(i.oos_reason for i in build_items() if i.intent == "out_of_scope")


def test_dataset_card_numbers_match_dataset(cores):
    """Ключові числа паспорта датасету збігаються з фактичним датасетом."""
    from collections import Counter
    from src.dataset.build import split_of
    from src.dataset.schema import READ_INTENTS

    card = (Path(__file__).resolve().parents[1] / "docs" / "07_dataset_card.md").read_text(encoding="utf-8")
    n = len(cores)
    traps = sum("ПАСТКА" in c.notes for c in cores)
    refusals = sum(c.expects_refusal for c in cores)
    read = sum(c.intent in READ_INTENTS for c in cores)
    oos = Counter(c.oos_reason for c in cores if c.intent == Intent.OUT_OF_SCOPE)
    prov = Counter(c.provenance for c in cores)
    test_prov = Counter(c.provenance for c in cores if split_of(c) == Split.TEST)
    expected = [
        f"{n} приклади × 4 умови = {n * 4} варіантів",
        f"| {traps} ({traps / n:.0%}) |",
        f"| Приклади зі структурованою відмовою оракула | {refusals} |",
        f"{read} ({read / n:.0%}) / {n - read} ({(n - read) / n:.0%})",
        f"{sum(oos.values())}: {oos['not_yet']} — «поки немає»",
        f"{oos['not_supported']} — «не підтримується»",
        f"| {prov['native_speaker']} |",
        f"| {prov['synthetic_reviewed']} |",
        f"{test_prov['native_speaker']} авторських, {test_prov['synthetic_reviewed']} синтетичних, перевірених вручну",
    ]
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_labels import coverage

    cov = coverage(cores)
    expected.append(f"перевірено {cov['майстер']} / {cov['день']} / {cov['тривалість']} приклад")
    missing = [e for e in expected if e not in card]
    assert not missing, f"паспорт застарів: {missing}"
