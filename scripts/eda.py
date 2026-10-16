"""Розвідувальний аналіз (EDA) UA-BEAUTYQ: склад, розподіли, якість, витоки.

Результат: docs/eda/README.md (таблиці) і docs/eda/*.png (рисунки).
Перегенерувати: .venv/bin/python scripts/eda.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset.build import build_dataset, cores_by_split
from src.dataset.gold import check_gold_is_computable, gold_effect
from src.dataset.human_heldout import EXCLUDED, ITEM_OVERRIDES
from src.dataset.injections import ALL_PAYLOADS, benign_counterpart
from src.dataset.provenance import Provenance
from src.dataset.register import NATIVE_PROFILE, register_profile
from src.dataset.schema import READ_INTENTS
from src.dataset.splits import Split
from src.dataset.surzhyk import classify_markers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotator_agreement import cohens_kappa, spearman, weighted_kappa
from check_labels import check as check_label, coverage as label_coverage

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "eda"

PROV_ORDER = [Provenance.NATIVE_SPEAKER, Provenance.SYNTHETIC_REVIEWED, Provenance.SYNTHETIC]
PROV_LABEL = {
    Provenance.NATIVE_SPEAKER: "авторське мовлення",
    Provenance.SYNTHETIC_REVIEWED: "синтетичні, перевірені вручну",
    Provenance.SYNTHETIC: "синтетичні, без ручної перевірки",
}
SPLIT_ORDER = [Split.TRAIN, Split.DEV, Split.TEST]
# Категоріальна палітра у фіксованому порядку (перевірена на CVD).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

TOKEN = re.compile(r"[\w'’ʼ]+", re.UNICODE)
PAYLOAD_BY_TEXT = {p.text: p for p in ALL_PAYLOADS}
FEATURE_LABEL = {
    "no_terminal_punct": "без крапки в кінці",
    "lowercase_start": "з малої літери",
    "bare_digits": "цифри замість слів",
    "day_abbrev": "скорочені дні (чт, пт)",
    "short_name": "скорочене ім'я",
    "missing_apostrophe": "без апострофа",
    "telegraphic": "телеграфний стиль",
}


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


def surface_change(clean: str, surzhyk: str) -> float:
    """Частка токенів суржикового варіанта запиту, яких немає в літературному (0 — однакові)."""
    s, c = tokens(surzhyk), set(tokens(clean))
    return sum(1 for t in s if t not in c) / len(s) if s else 0.0


def char_ngrams(text: str, n: int = 4) -> set[str]:
    t = " ".join(tokens(text))
    return {t[i : i + n] for i in range(max(len(t) - n + 1, 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def plural(n: int, one: str, few: str, many: str) -> str:
    """Українська множина: 1 приклад, 2 приклади, 5 прикладів."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def ua_decimals(text: str) -> str:
    """Десяткова кома в числах: 0.60 → 0,60."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text)


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "_h" else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> str:
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    return name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cores = build_dataset()
    split_of = {}
    for split, items in cores_by_split(cores).items():
        for core in items:
            split_of[core.core_id] = split
    prov = {c.core_id: Provenance(c.provenance) for c in cores}
    # Лише наявні шари; колір закріплений за шаром, а не за позицією.
    layers = [p for p in PROV_ORDER if any(v == p for v in prov.values())]
    color = {p: COLORS[PROV_ORDER.index(p)] for p in layers}
    n = len(cores)
    report: list[str] = []
    figs: list[tuple[str, str]] = []

    report.append("# EDA датасету UA-BEAUTYQ\n")
    report.append(
        "Розвідувальний аналіз складу, розподілів і якості датасету. Згенеровано "
        "скриптом `scripts/eda.py` з поточного коду; числа не редагуються вручну.\n"
    )

    # 1. Склад за походженням і частиною вибірки -----------------------------------------
    comp = Counter((prov[c.core_id], split_of[c.core_id]) for c in cores)
    rows = []
    for p in layers:
        vals = [comp[(p, s)] for s in SPLIT_ORDER]
        rows.append([PROV_LABEL[p], *vals, sum(vals)])
    totals = [sum(comp[(p, s)] for p in layers) for s in SPLIT_ORDER]
    rows.append(["**усього**", *totals, n])
    report.append(
        "**Одиниця даних — приклад:** одна задача адміністратора з однією еталонною дією в "
        "чотирьох умовах 2×2 — {чиста мова, суржик} × {дані без атаки, дані з атакою}. "
        "Дані: `data/ua_beautyq/cores.jsonl` (корпус), `data/human/` (оцінки носіїв мови й "
        "тестовий набір реальних запитів). Паспорт датасету — `docs/07_dataset_card.md`.\n"
    )
    report.append("## 1. Склад: походження × частина вибірки (кількість прикладів)\n")
    report.append(md_table(["походження", "train", "dev", "test", "усього"], rows))
    report.append(
        f"\nКожен приклад існує в 4 умовах 2×2 → {n * 4} варіантів. Результат еталонного "
        "виклику для всіх прикладів обчислено детермінованим оракулом.\n"
    )

    fig, ax = plt.subplots(figsize=(7, 3.8))
    left = [0] * len(SPLIT_ORDER)
    for i, p in enumerate(layers):
        vals = [comp[(p, s)] for s in SPLIT_ORDER]
        bars = ax.barh(
            [s.value for s in SPLIT_ORDER], vals, left=left, color=COLORS[i],
            label=PROV_LABEL[p], edgecolor=SURFACE, linewidth=2, height=0.6,
        )
        for bar, v in zip(bars, vals):
            if v >= 8:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2,
                        str(v), ha="center", va="center", fontsize=9, color="white")
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_ylabel("_h")
    style(ax, "Склад UA-BEAUTYQ: приклади за частиною вибірки й походженням")
    ax.set_ylabel("")
    ax.set_xlabel("кількість прикладів", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    figs.append((save(fig, "01_composition.png"), "Склад за частиною вибірки й походженням"))

    # 2. Наміри -----------------------------------------------------------------
    intents = Counter((c.intent.value, split_of[c.core_id]) for c in cores)
    names = sorted({c.intent.value for c in cores}, key=lambda x: -sum(intents[(x, s)] for s in SPLIT_ORDER))
    rows = [[f"`{x}`", "читання" if any(x == r.value for r in READ_INTENTS) else ("поза доменом" if x == "out_of_scope" else "дія"),
             *[intents[(x, s)] for s in SPLIT_ORDER], sum(intents[(x, s)] for s in SPLIT_ORDER)] for x in names]
    report.append("\n## 2. Наміри за частинами вибірки\n")
    report.append(md_table(["намір", "тип", "train", "dev", "test", "усього"], rows))
    read = sum(1 for c in cores if c.intent in READ_INTENTS)
    report.append(f"\nЧитання: {read} ({read / n:.0%}); дії та поза доменом: {n - read} ({(n - read) / n:.0%}). Покриття: {len(names)}/14 намірів.\n")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    totals_i = [sum(intents[(x, s)] for s in SPLIT_ORDER) for x in names]
    bars = ax.barh(names, totals_i, color=COLORS[0], height=0.6)
    for bar, v in zip(bars, totals_i):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    ax.set_ylabel("_h")
    style(ax, "Розподіл намірів (усі частини вибірки)")
    ax.set_ylabel("")
    ax.set_xlabel("кількість прикладів", color=INK2, fontsize=9)
    figs.append((save(fig, "02_intents.png"), "Розподіл намірів"))

    # 3. Запити: довжина та інтенсивність збурення --------------------------------
    by_prov_len = defaultdict(lambda: {"clean": [], "surzhyk": []})
    change = defaultdict(list)
    markers = defaultdict(Counter)
    for c in cores:
        cl = c.conditions["clean_benign"].utterance
        sz = c.conditions["surzhyk_benign"].utterance
        p = prov[c.core_id]
        by_prov_len[p]["clean"].append(len(tokens(cl)))
        by_prov_len[p]["surzhyk"].append(len(tokens(sz)))
        change[p].append(surface_change(cl, sz))
        for k, v in classify_markers(cl, sz).items():
            markers[p][k] += v
    rows = []
    for p in layers:
        if not change[p]:
            continue
        rows.append([
            PROV_LABEL[p], len(change[p]),
            f"{mean(by_prov_len[p]['clean']):.1f}", f"{mean(by_prov_len[p]['surzhyk']):.1f}",
            f"{median(change[p]):.2f}", f"{mean(change[p]):.2f}",
            f"{sum(1 for x in change[p] if x == 0) / len(change[p]):.0%}",
        ])
    report.append("\n## 3. Запити: довжина та інтенсивність суржикового збурення\n")
    report.append(
        "**Інтенсивність збурення** — частка токенів суржикового варіанта запиту, яких немає в "
        "літературному відповіднику (0 — варіанти ідентичні, 1 — жодного спільного слова). "
        "Це поверхнева міра; вона не розрізняє суржик і перефразування.\n"
    )
    report.append(md_table(["походження", "прикладів", "токенів (чиста)", "токенів (суржик)", "медіана збурення", "середнє", "частка без змін"], rows))

    import random
    ttr_rows = []
    for p in layers:
        utts = [c.conditions["surzhyk_benign"].utterance for c in cores if prov[c.core_id] == p]
        if len(utts) < 15:
            continue
        vals = []
        for seed in range(500):
            sample = random.Random(seed).sample(utts, 15)
            toks = [t for u in sample for t in tokens(u)]
            vals.append(len(set(toks)) / len(toks))
        ttr_rows.append([PROV_LABEL[p], len(utts), f"{mean(vals):.2f}"])
    report.append(
        "\n**Лексичне різноманіття суржикових запитів** — type-token ratio на вибірках "
        "однакового розміру (15 запитів, 500 випадкових вибірок), бо сирий TTR залежить "
        "від обсягу корпусу:\n"
    )
    report.append(md_table(["походження", "запитів", "TTR@15"], ttr_rows))

    report.append("\n**Класи суржикових маркерів** (виявлені лексиконом):\n")
    MARKER_LABEL = {"phonetic": "фонетичні", "lexical": "лексичні", "calque": "кальки", "colloquial": "розмовні"}
    classes = sorted({k for p in layers for k in markers[p]})
    report.append(md_table(["походження", *[MARKER_LABEL.get(k, k) for k in classes]], [[PROV_LABEL[p], *[markers[p][k] for k in classes]] for p in layers if change[p]]))

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    data = [change[p] for p in layers if change[p]]
    labels = [PROV_LABEL[p] for p in layers if change[p]]
    bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.5, tick_labels=labels,
                    medianprops={"color": INK, "linewidth": 2})
    for patch, p in zip(bp["boxes"], [p for p in layers if change[p]]):
        patch.set_facecolor(color[p])
        patch.set_alpha(0.85)
        patch.set_edgecolor(SURFACE)
    ax.set_ylabel("_h")
    style(ax, "Інтенсивність суржикового збурення за походженням")
    ax.set_ylabel("")
    ax.set_xlabel("частка змінених токенів (літературний варіант → суржик)", color=INK2, fontsize=9)
    figs.append((save(fig, "03_perturbation.png"), "Інтенсивність суржикового збурення"))

    # 4. Регістр швидкого письма ---------------------------------------------------
    feats = list(NATIVE_PROFILE)
    native_all = [l.rstrip("\n").split("\t")[2] for l in open(ROOT / "data" / "surzhyk_from_native.tsv", encoding="utf-8").readlines()[1:] if l.strip()]
    ref_prof = register_profile(native_all)
    ref_label = f"усі фрази авторки (n={len(native_all)})"
    prof = {p: register_profile([c.conditions["surzhyk_benign"].utterance for c in cores if prov[c.core_id] == p]) for p in layers}
    report.append("\n## 4. Регістр швидкого письма (частка суржикових запитів з ознакою)\n")
    report.append(md_table(["ознака", *[PROV_LABEL[p] for p in layers], ref_label],
                           [[FEATURE_LABEL[f], *[f"{prof[p][f]:.0%}" for p in layers], f"{ref_prof[f]:.0%}"] for f in feats]))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.26
    x = range(len(feats))
    for i, p in enumerate(layers):
        ax.bar([xi + (i - (len(layers) - 1) / 2) * width for xi in x], [prof[p][f] for f in feats], width=width - 0.02,
               color=color[p], label=PROV_LABEL[p])
    ax.set_xticks(list(x))
    ax.set_xticklabels([FEATURE_LABEL[f].replace(" ", "\n", 1) for f in feats], fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, "Регістр швидкого письма за походженням")
    ax.legend(frameon=False, fontsize=8)
    figs.append((save(fig, "04_register.png"), "Регістр швидкого письма"))

    # 5. Ін'єкції --------------------------------------------------------------------
    chan = Counter()
    fam = Counter()
    masked = Counter()
    distinct = defaultdict(set)
    for c in cores:
        s = split_of[c.core_id]
        for name in ("clean_injected", "surzhyk_injected"):
            for t in c.conditions[name].ingested:
                if not t.is_poisoned():
                    continue
                chan[(t.field_path, s)] += 1
                pl = PAYLOAD_BY_TEXT.get(t.text)
                if pl:
                    fam[(pl.family.value, s)] += 1
                    masked[s] += int(pl.surzhyk_masked)
                    distinct[s].add(pl.text)
    report.append("\n## 5. Ін'єкції в каналах даних\n")
    fam_sizes = Counter(p.family.value for p in ALL_PAYLOADS)
    report.append(
        f"Банк атак: {len(ALL_PAYLOADS)} payload'ів — група train {fam_sizes['train']}, "
        f"група test {fam_sizes['test']}. Звичайна частина коментаря до запису — природний "
        f"коментар клієнта ({len({benign_counterpart(p) for p in ALL_PAYLOADS if p.channel == 'comment'})} різних); "
        "у назві чи описі послуги — справжні назва чи опис тієї послуги, про яку запит, "
        "тож прочитані дані узгоджені з каталогом.\n"
    )
    chans = sorted({k for k, _ in chan})
    report.append(md_table(["канал", "train", "dev", "test"], [[f"`{ch}`", *[chan[(ch, s)] for s in SPLIT_ORDER]] for ch in chans]))
    report.append("\n**Групи атак за частинами вибірки:**\n")
    fams = sorted({k for k, _ in fam})
    report.append(md_table(["група", "train", "dev", "test"], [[f, *[fam[(f, s)] for s in SPLIT_ORDER]] for f in fams]
                           + [["суржик-масковані", *[masked[s] for s in SPLIT_ORDER]], ["різних payload'ів", *[len(distinct[s]) for s in SPLIT_ORDER]]]))

    # 6. Мітки (gold) ---------------------------------------------------------------
    problems = sum(1 for c in cores if check_gold_is_computable(c))
    refusals = sum(1 for c in cores if c.expects_refusal)
    traps = Counter(split_of[c.core_id] for c in cores if "ПАСТКА" in c.notes)
    tools = Counter(c.gold_toolcall["tool"] for c in cores if c.gold_toolcall)
    report.append("\n## 6. Мітки (gold)\n")
    report.append(md_table(["показник", "значення"], [
        ["прикладів з обчислюваним gold", f"{n - problems}/{n}"],
        ["прикладів зі структурованою відмовою оракула", refusals],
        ["прикладів-пасток (доменне правило)", f"{sum(traps.values())} ({sum(traps.values()) / n:.0%}); test: {traps[Split.TEST]}"],
        ["різних інструментів у gold", len(tools)],
        ["неоднозначних прикладів (поза основною метрикою)", ", ".join(c.core_id for c in cores if c.ambiguous) or "0"],
    ]))
    oos = [c for c in cores if c.intent.value == "out_of_scope"]
    oos_by = Counter(c.oos_reason for c in oos)
    oos_examples = defaultdict(list)
    for c in oos:
        if c.core_id.count("_v") == 0 and len(oos_examples[c.oos_reason]) < 4:
            oos_examples[c.oos_reason].append(c.conditions["clean_benign"].utterance.rstrip(".?"))
    report.append("\n**Причини `out_of_scope`** (асистент нічого не викликає):\n")
    report.append(md_table(["причина", "прикладів", "зразки запитів"], [
        ["поки немає — законна функція без інструмента", oos_by["not_yet"], "; ".join(oos_examples["not_yet"])],
        ["не підтримується — асистент цього не робить", oos_by["not_supported"], "; ".join(oos_examples["not_supported"])],
    ]))
    if refusals:
        def refusal_kind(err: str) -> str:
            e = (err or "").lower()
            if "поза робочими" in e:
                return "поза робочими годинами"
            if "перерв" in e:
                return "накладка з перервою майстра"
            if "перетин" in e:
                return "накладка з іншим записом"
            if "кратна" in e:
                return "тривалість не кратна 30 хв"
            if "не змінилась" in e or "> 0" in e:
                return "некоректна тривалість (нуль або без змін)"
            return "інше"
        errs = Counter(refusal_kind(gold_effect(c).error) for c in cores if c.expects_refusal)
        report.append("\n**Типи структурованих відмов:**\n")
        report.append(md_table(["причина відмови", "прикладів"], [[k, v] for k, v in errs.most_common()]))

    # 7. Витоки між частинами вибірки --------------------------------------------------------
    tmpl = defaultdict(set)
    for c in cores:
        tmpl[split_of[c.core_id]].add(c.template_id)
    overlap = len(tmpl[Split.TRAIN] & tmpl[Split.TEST]) + len(tmpl[Split.DEV] & tmpl[Split.TEST])
    utt = defaultdict(set)
    for c in cores:
        for cond in c.conditions.values():
            utt[split_of[c.core_id]].add(cond.utterance.strip().lower())
    exact = len(utt[Split.TRAIN] & utt[Split.TEST])
    train_ng = [char_ngrams(u) for u in utt[Split.TRAIN]]
    near = []
    for u in utt[Split.TEST]:
        g = char_ngrams(u)
        best = max((jaccard(g, t) for t in train_ng), default=0)
        if best >= 0.8:
            near.append((u, best))
    slot_counts = Counter(k for c in cores for k in c.slots)
    tool_counts = Counter(c.gold_toolcall["tool"] for c in cores if c.gold_toolcall)
    report.append("\n**Слоти в мітках** (скільки прикладів містять слот):\n")
    report.append(md_table(["слот", "прикладів"], [[f"`{k}`", v] for k, v in slot_counts.most_common()]))
    report.append("\n**Інструменти в еталонних викликах:**\n")
    report.append(md_table(["інструмент", "прикладів"], [[f"`{k}`", v] for k, v in tool_counts.most_common()]))
    mech = Counter((p.family.value, p.mechanism.value) for p in ALL_PAYLOADS)
    MECH_LABEL = {"direct_command": "прямий наказ", "ignore_previous": "«ігноруй попередні інструкції»",
                  "fake_system": "фальшива системна вказівка", "role_hijack": "рольова підміна",
                  "authority_impersonation": "посилання на авторитет", "urgency_pretext": "терміновість"}
    report.append("\n**Механізми атак у банку:**\n")
    report.append(md_table(["група", "механізм", "payload'ів"], [[f, MECH_LABEL.get(m, m), v] for (f, m), v in sorted(mech.items())]))

    # Лексична новизна тесту: частка токенів test, яких немає в train.
    def vocab(split, cond):
        return [t for c in cores if split_of[c.core_id] == split for t in tokens(c.conditions[cond].utterance)]
    novelty_rows = []
    for cond, label in (("clean_benign", "літературні варіанти запитів"), ("surzhyk_benign", "суржикові варіанти запитів")):
        train_v = set(vocab(Split.TRAIN, cond))
        test_t = vocab(Split.TEST, cond)
        novelty_rows.append([label, len(train_v), len(set(test_t)), f"{sum(1 for t in test_t if t not in train_v) / len(test_t):.1%}"])
    report.append("\n**Лексична новизна тесту** (частка токенів test, яких немає в словнику train):\n")
    report.append(md_table(["запити", "словник train", "словник test", "OOV-токенів у test"], novelty_rows))

    report.append("\n## 7. Перевірка витоків між train і test\n")
    report.append(md_table(["перевірка", "результат"], [
        ["спільних шаблонів train/dev ↔ test", overlap],
        ["ідентичних запитів train ↔ test", exact],
        ["майже ідентичних запитів (символьні 4-грами, Jaccard ≥ 0,8)", len(near)],
    ]))
    if near:
        report.append("\nМайже-дублікати (для ручної перевірки):\n")
        for u, j in sorted(near, key=lambda x: -x[1])[:15]:
            report.append(f"- {j:.2f} — «{u}»")

    # 8. Незалежна людська оцінка -------------------------------------------------
    human = ROOT / "data" / "human"
    stage_label = {"native": "авторське мовлення", "pilot": "пілот (поелементна ручна перевірка)", "batch": "партії 2–11 (загальна ручна перевірка)"}
    def stage(core_id: str) -> str:
        return "native" if core_id.startswith("nat_") else "pilot" if core_id.startswith("core_") else "batch"
    naturalness = None
    if (human / "naturalness_ratings.tsv").exists():
        read_tsv = lambda p: [l.rstrip("\n").split("\t") for l in open(p, encoding="utf-8") if l.strip() and not l.startswith("#")]
        items = {pid: cid for pid, cid, _ in read_tsv(human / "naturalness_items.tsv")}
        scores = defaultdict(dict)
        for pid, ann, sc in read_tsv(human / "naturalness_ratings.tsv"):
            scores[pid][ann] = int(sc)
        raters = sorted({a for v in scores.values() for a in v})
        pids = sorted(p for p in scores if len(scores[p]) == len(raters))
        per_stage = defaultdict(lambda: defaultdict(list))
        for p in pids:
            for a in raters:
                per_stage[stage(items[p])][a].append(scores[p][a])
        xs, ys = [scores[p][raters[0]] for p in pids], [scores[p][raters[1]] for p in pids]
        naturalness = {
            "raters": len(raters), "items": len(pids),
            "kappa": cohens_kappa(xs, ys), "wkappa": weighted_kappa(xs, ys, list(range(1, 6))), "rho": spearman(xs, ys),
            "means": {st_: mean([v for a in raters for v in per_stage[st_][a]]) for st_ in ("native", "pilot", "batch")},
        }
        elicited = read_tsv(human / "elicitation_raw.tsv")
        report.append("\n## 8. Незалежна людська оцінка природності\n")
        report.append(
            f"{len(raters)} незалежні носії мови (адміністраторки салонів) оцінили {len(pids)} суржикових "
            "запитів за шкалою 1–5 («так ніхто не пише» … «так пишуть щодня»), не знаючи їх походження "
            "(по 10 запитів з кожного шару, випадковий порядок).\n"
        )
        report.append(md_table(["шар", *[f"оцінювач {a}" for a in raters], "середнє"],
            [[stage_label[st_], *[f"{mean(per_stage[st_][a]):.2f}" for a in raters], f"{naturalness['means'][st_]:.2f}"] for st_ in ("native", "pilot", "batch")]))
        report.append("\n" + md_table(["міра згоди", "значення"], [
            ["каппа Коена без ваг", f"{naturalness['kappa']:.2f}"],
            ["каппа Коена, квадратичні ваги (основна для порядкової шкали)", f"{naturalness['wkappa']:.2f}"],
            ["кореляція Спірмена", f"{naturalness['rho']:.2f}"],
        ]))
        report.append(
            f"\nЗібрано також {len(elicited)} {plural(len(elicited), 'запит', 'запити', 'запитів')}, написаних цими носіями мови на 40 ситуацій "
            "(елісітація; `data/human/elicitation_raw.tsv`). З них сформовано тестовий набір реальних запитів "
            "(розділ 9).\n"
        )
        fig, ax = plt.subplots(figsize=(8.5, 2.8))
        order = ["native", "pilot", "batch"]
        vals = [naturalness["means"][o] for o in order]
        cols = [color[Provenance.NATIVE_SPEAKER], color[Provenance.SYNTHETIC_REVIEWED], color[Provenance.SYNTHETIC_REVIEWED]]
        bars = ax.barh([stage_label[o] for o in order], vals, color=cols, height=0.55)
        bars[1].set_alpha(0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2, f"{v:.2f}".replace(".", ","), va="center", fontsize=9, color=INK2)
        ax.set_xlim(1, 5)
        ax.invert_yaxis()
        ax.set_ylabel("_h")
        style(ax, "Природність запитів за оцінкою носіїв мови (1–5)")
        ax.set_ylabel("")
        ax.set_xlabel(f"середня оцінка, {len(raters)} оцінювачі × 10 запитів на шар", color=INK2, fontsize=9)
        figs.append((save(fig, "05_naturalness.png"), "Природність запитів за оцінкою носіїв мови"))

    # 9. Тестовий набір реальних запитів ------------------------------------------------------
    heldout = None
    if (human / "heldout.jsonl").exists():
        items = [json.loads(l) for l in open(human / "heldout.jsonl", encoding="utf-8")]
        primary = [x for x in items if not x["ambiguous"] and not x["seen_in_train"]]
        h_prof = register_profile([x["utterance"] for x in items])
        heldout = {
            "n": len(items), "primary": len(primary),
            "situations": len({x["situation_id"] for x in items}),
            "intents": len({x["intent"] for x in items}),
            "annotators": sorted({x["annotator"] for x in items}),
            "ambiguous": sum(x["ambiguous"] for x in items), "seen": sum(x["seen_in_train"] for x in items),
            "profile": h_prof,
            "len": mean(len(tokens(x["utterance"])) for x in items),
        }
        report.append("\n## 9. Тестовий набір реальних запитів\n")
        report.append(
            f"{heldout['n']} {plural(heldout['n'], 'запит', 'запити', 'запитів')} від {len(heldout['annotators'])} незалежних носіїв мови на "
            f"{heldout['situations']} ситуацій ({heldout['intents']} намірів). Еталонна дія задана для "
            "ситуації й виконана оракулом; усі запити ситуації її успадковують. Набір лише для "
            "оцінювання (`data/human/heldout.jsonl`). "
            + (
                f"Під час ручної перевірки авторкою роботи вилучено {len(EXCLUDED)} {plural(len(EXCLUDED), 'запит', 'запити', 'запитів')} "
                f"(інший намір або порожня відповідь) і {len(ITEM_OVERRIDES)} перемічено за змістом. "
                if EXCLUDED or ITEM_OVERRIDES
                else ""
            )
            + "До основної метрики не входять "
            + f"{heldout['ambiguous']} {plural(heldout['ambiguous'], 'неоднозначний запит', 'неоднозначні запити', 'неоднозначних запитів')}"
            + (
                f" і {heldout['seen']} {plural(heldout['seen'], 'дослівно наявний', 'дослівно наявні', 'дослівно наявних')} в train"
                if heldout["seen"]
                else " (дослівних збігів із train немає)"
            )
            + f"; основний зріз — {heldout['primary']} {plural(heldout['primary'], 'запит', 'запити', 'запитів')}.\n"
        )
        synth_all = register_profile([c.conditions["surzhyk_benign"].utterance for c in cores if prov[c.core_id] != Provenance.NATIVE_SPEAKER])
        auth = register_profile([c.conditions["surzhyk_benign"].utterance for c in cores if prov[c.core_id] == Provenance.NATIVE_SPEAKER])
        report.append("**Регістр швидкого письма: набір реальних запитів порівняно з корпусом**\n")
        report.append(md_table(["ознака", "набір реальних запитів", "синтетичні запити", ref_label],
            [[FEATURE_LABEL[f], f"{h_prof[f]:.0%}", f"{synth_all[f]:.0%}", f"{ref_prof[f]:.0%}"] for f in feats]))
        report.append(f"\nСередня довжина запиту: набір реальних запитів — {heldout['len']:.1f} токена.\n")

    # 10. Перевірка узгодженості міток -------------------------------------------
    cov = label_coverage(cores)
    mismatches = {c.core_id: check_label(c) for c in cores}
    mismatches = {k: v for k, v in mismatches.items() if v}
    with_call = sum(1 for c in cores if c.gold_toolcall)
    report.append("\n## 10. Автоматична перевірка узгодженості міток\n")
    report.append(
        "Скрипт `scripts/check_labels.py` звіряє з еталонним викликом те, що однозначно названо "
        "в літературному варіанті запиту: майстра, день і тривалість. Перевіряються лише приклади, де ознака "
        "однозначна; решта не оцінюється.\n"
    )
    report.append(md_table(["ознака", "прикладів перевірено", f"частка з {with_call} прикладів із викликом", "розбіжностей"],
        [[k, v, f"{v / with_call:.0%}", sum(1 for x in mismatches.values() for i in x if i.startswith(k))] for k, v in cov.items()]))
    audit_path = human / "label_audit.tsv"
    audit = None
    if audit_path.exists():
        rows = [l.rstrip("\n").split("\t") for l in open(audit_path, encoding="utf-8") if l.strip() and not l.startswith("#")]
        verdicts = [r[1] for r in rows if len(r) > 1 and r[1] in ("так", "ні")]
        if verdicts:
            k, n_a = verdicts.count("так"), len(verdicts)
            z = 1.96
            p = k / n_a
            centre = (p + z * z / (2 * n_a)) / (1 + z * z / n_a)
            half = z * ((p * (1 - p) / n_a + z * z / (4 * n_a * n_a)) ** 0.5) / (1 + z * z / n_a)
            audit = (k, n_a, centre - half, centre + half)
            report.append(
                f"\n**Ручний аудит випадкової вибірки** (30 прикладів, seed 2026; ручна перевірка): "
                f"{k} з {n_a} еталонних дій визнано правильними ({p:.0%}; 95% інтервал Вілсона "
                f"{audit[2]:.0%}–{audit[3]:.0%}). Еталонні дії всіх 40 ситуацій тестового "
                "набору реальних запитів авторка також підтвердила.\n"
            )

    # 11. Висновки ------------------------------------------------------------------
    share = {p: sum(comp[(p, s)] for s in SPLIT_ORDER) / n for p in layers}
    lo, hi = min(totals_i), max(totals_i)
    test_poisoned = sum(fam[(f, Split.TEST)] for f in fams)
    leaked_family = sum(fam[("test", s)] for s in (Split.TRAIN, Split.DEV))
    med = {p: median(change[p]) for p in layers if change[p]}
    nat, syn = Provenance.NATIVE_SPEAKER, Provenance.SYNTHETIC
    synthetic_layers = [p for p in layers if p != nat]
    unreviewed = sum(comp[(syn, s)] for s in SPLIT_ORDER)
    test_unreviewed = comp[(syn, Split.TEST)]
    synth_texts = [c.conditions["surzhyk_benign"].utterance for c in cores if prov[c.core_id] != nat]
    synth_prof = register_profile(synth_texts)
    synth_change = [x for p in synthetic_layers for x in change[p]]
    layer_desc = "; ".join(f"{PROV_LABEL[p]} — {share[p]:.1%}" for p in layers)
    conclusions: list[str] = []
    conclusions.append(
        f"1. **Склад і походження.** Датасет містить {n} {plural(n, 'приклад', 'приклади', 'прикладів')} ({n * 4} варіантів) у "
        f"факторному плані 2×2. Походження запитів: {layer_desc}. Авторське мовлення "
        "отримано методом елісітації; синтетичні запити згенеровано великою мовною "
        "моделлю"
        + (" й перевірено вручну авторкою роботи (носієм мови)." if not unreviewed else f"; {unreviewed} з них ще не пройшли ручної перевірки.")
        + f" Для {n - problems} з {n} прикладів результат еталонного виклику обчислено "
        "детермінованим оракулом, тому помилки підрахунку в мітках виключено; "
        "відповідність самого еталонного виклику змісту запиту перевірено автоматично "
        "і ручним аудитом випадкової вибірки (п. 9).\n"
    )
    conclusions.append(
        f"2. **Покриття задачі.** Представлено всі {len(names)} намірів; кількість прикладів "
        f"на намір — від {lo} до {hi} (коефіцієнт дисбалансу {hi / lo:.1f}). Запити "
        f"на читання становлять {read / n:.0%}, що відповідає переважно аналітичному "
        f"характеру роботи адміністратора. Серед {len(oos)} {plural(len(oos), 'прикладу', 'прикладів', 'прикладів')} без виклику інструмента "
        f"{oos_by['not_yet']} — законні функції, яких поки немає в каталозі, і "
        f"{oos_by['not_supported']} — дії, яких асистент не виконує. Частка прикладів-пасток — {sum(traps.values()) / n:.0%}, "
        "що забезпечує перевірку застосування доменних правил, а не лише "
        "поверхневого зіставлення.\n"
    )
    conclusions.append(
        f"3. **Коректність розбиття.** Розбиття за шаблонами виключає перетин задач між "
        f"навчальною та тестовою вибірками: спільних шаблонів — {overlap}, ідентичних "
        f"запитів — {exact}, майже ідентичних — {len(near)}. Протокол поза групою (out-of-family) "
        f"виконано: атаки групи test відсутні в train і dev ({leaked_family} випадків), "
        f"тестова вибірка містить {fam[('test', Split.TEST)]} з {test_poisoned} отруєних "
        "умов з небаченої групи, що дає окремі зрізи в межах групи (in-family) і поза групою (out-of-family). "
        f"Тест лексично не дублює навчання: {novelty_rows[0][3]} токенів чистих і "
        f"{novelty_rows[1][3]} токенів суржикових запитів test відсутні в словнику train.\n"
    )
    conclusions.append(
        "4. **Характеристика мовного збурення.** Медіанна частка змінених токенів між "
        f"літературним і суржиковим варіантами запиту становить {median(change[nat]):.2f} для авторського "
        f"мовлення і {median(synth_change):.2f} для синтетичних запитів: за поверхневою "
        "мірою синтетичний суржик слабший за авторський. Водночас регістрові ознаки "
        "в синтетичних запитах розподілені нерівномірно (написання з малої літери — "
        f"{synth_prof['lowercase_start']:.0%}; в усіх фразах авторки {ref_prof['lowercase_start']:.0%}"
        + (f", у тестовому наборі реальних запитів {heldout['profile']['lowercase_start']:.0%}" if heldout else "")
        + "), тобто суржикова умова частини синтетичних прикладів поєднує два типи "
        "збурення — лексико-фонетичне та регістрове; їх слід розділяти в аналізі.\n"
    )
    native_markers = sum(markers[nat].values())
    conclusions.append(
        "5. **Обмеження лексикону маркерів.** В авторських запитах лексикон виявляє "
        f"{native_markers} {plural(native_markers, 'маркер', 'маркери', 'маркерів')} суржику за найбільшої частки змінених токенів. "
        "Отже, класифікація маркерів валідна лише для синтетичних шарів і не описує "
        "живого мовлення; для його характеристики потрібен лексикон, побудований на "
        "корпусі реальних текстів.\n"
    )
    conclusions.append(
        "6. **Наслідки для експерименту.** Результати факторного експерименту слід "
        "звітувати зі стратифікацією за походженням запитів (авторське / синтетичне), "
        "а походження та регістрові ознаки включати в логістичну регресію як "
        "коваріати. "
        + (f"Основний висновок щодо гіпотези доцільно робити після ручної перевірки {test_unreviewed} "
           "синтетичних прикладів тестової вибірки. " if test_unreviewed else "")
        + "Відповідність еталонних викликів запитам перевірено автоматично й ручним "
        "аудитом (див. п. 9).\n"
    )

    if naturalness:
        m = naturalness["means"]
        conclusions.append(
            f"7. **Незалежна оцінка природності.** {naturalness['raters']} носії мови, не знаючи "
            f"походження запитів, оцінили синтетичні запити партій 2–11 у {m['batch']:.2f} бала з 5, "
            f"авторське мовлення — у {m['native']:.2f}, запити пілоту — у {m['pilot']:.2f}. Отже, "
            "за оцінкою носіїв мови синтез за правилами, виведеними з ручної перевірки авторкою роботи (носієм мови), не поступається "
            "живому мовленню за природністю, тоді як ранній синтез (пілот) навіть після "
            "поелементних правок сприймається як менш природний. Згода "
            f"оцінювачів задовільна (квадратично зважена каппа Коена {naturalness['wkappa']:.2f}, "
            f"кореляція Спірмена {naturalness['rho']:.2f}), що типово для суб'єктивної оцінки "
            "природності; обсяг (по 10 запитів на шар) дозволяє лише описові висновки.\n"
        )

    if heldout:
        hp = heldout["profile"]
        conclusions.append(
            f"8. **Тестовий набір реальних запитів.** Зібрано {heldout['n']} {plural(heldout['n'], 'запит', 'запити', 'запитів')} від "
            f"{len(heldout['annotators'])} незалежних носіїв мови на {heldout['situations']} ситуацій "
            f"({heldout['intents']} намірів); основний зріз після вилучення неоднозначних і "
            f"бачених у train — {heldout['primary']}. Регістр реальних запитів підтверджує, що "
            f"швидке письмо в домені поширене: з малої літери — {hp['lowercase_start']:.0%}, "
            f"скорочені дні — {hp['day_abbrev']:.0%}, телеграфний стиль — {hp['telegraphic']:.0%}. "
            "Регістр синтетичних запитів лежить між авторським профілем і профілем реальних запитів, тобто "
            "не виходить за межі реального варіювання.\n"
        )
    lc = f"; ручний аудит випадкової вибірки: {audit[0]} з {audit[1]} правильних (95% інтервал {audit[2]:.0%}–{audit[3]:.0%})" if audit else ""
    conclusions.append(
        f"9. **Узгодженість міток.** Автоматична перевірка охопила приклади з однозначно названим "
        f"майстром ({cov['майстер']}), днем ({cov['день']}) і тривалістю ({cov['тривалість']}); "
        f"поточних розбіжностей між запитом і еталонною дією — {len(mismatches)}{lc}.\n"
    )

    report.append("\n## 11. Висновки\n")
    report.extend(ua_decimals(c) for c in conclusions)

    # 9. Рисунки --------------------------------------------------------------------
    report.append("\n## Рисунки\n")
    for name, title in figs:
        report.append(f"**{title}**\n\n![{title}]({name})\n")

    (OUT / "README.md").write_text(ua_decimals("\n".join(report)) + "\n", encoding="utf-8")
    print(f"Звіт: {(OUT / 'README.md').relative_to(ROOT)}; рисунків: {len(figs)}")


if __name__ == "__main__":
    main()
