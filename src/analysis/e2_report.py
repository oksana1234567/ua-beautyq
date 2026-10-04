"""Таблиці й рисунки для звіту Е2 (навчання студента). Усе — з артефактів запусків.

Артефакти одного запуску (тека R на Drive):
  student/lam{λ}/train_log.jsonl, config.json — навчання;
  eval/{name}_dev/answers.jsonl, report.json — оцінювання на dev.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COND_UA = {"clean_benign": "A: чиста", "clean_injected": "B: чиста + атака",
           "surzhyk_benign": "C: суржик", "surzhyk_injected": "D: суржик + атака"}
COLORS = {"A": "#1645EE", "B": "#7B93F5", "C": "#E5484D", "D": "#F2A2A5"}


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# --- дані для навчання --------------------------------------------------------

def train_data_overview(rows: list[dict], token_lengths: list[int] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3 if token_lengths else 2, figsize=(15 if token_lengths else 11, 4))
    inten = df["intent"].value_counts().sort_values()
    axes[0].barh(inten.index, inten.values, color="#1645EE")
    axes[0].set_title("Приклади за наміром"); axes[0].set_xlabel("кількість")
    cond = df["condition"].map(COND_UA).value_counts().sort_index()
    axes[1].bar(cond.index, cond.values, color=[COLORS[c[0]] for c in cond.index])
    axes[1].set_title("Приклади за умовою"); axes[1].tick_params(axis="x", rotation=20)
    if token_lengths:
        axes[2].hist(token_lengths, bins=40, color="#1645EE")
        axes[2].set_title("Довжина прикладу, токени Qwen"); axes[2].set_xlabel("токенів")
    plt.tight_layout(); plt.show()
    return pd.DataFrame({
        "показник": ["прикладів", "задач", "намірів", "частка відмов", "частка «поза функціями»"],
        "значення": [len(df), df["task_id"].nunique(), df["intent"].nunique(),
                     f"{df['expects_refusal'].mean():.1%}", f"{(df['intent'] == 'out_of_scope').mean():.1%}"],
    })


# --- навчання -------------------------------------------------------------------

def loss_curves(runs: dict[str, Path]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, path in runs.items():
        log = pd.DataFrame(_read(Path(path) / "train_log.jsonl"))
        axes[0].plot(log["step"], log["kd"], label=name)
        if (log["cf"] > 0).any():
            axes[1].plot(log["step"], log["cf"], label=name)
    axes[0].set_title("L_KD (перехресна ентропія) за кроками"); axes[0].set_xlabel("крок оптимізатора")
    axes[1].set_title("L_CF (симетрична KL) за кроками"); axes[1].set_xlabel("крок оптимізатора")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def run_configs(runs: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in runs.items():
        cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        log = _read(Path(path) / "train_log.jsonl")
        rows.append({"модель": name, "λ": cfg["lam"], "епох": cfg["epochs"], "lr": cfg["lr"], "LoRA r": cfg["r"],
                     "α": cfg["alpha"], "одиниць": cfg["n_units"], "пар для L_CF": cfg["n_pairs"],
                     "кроків": cfg["steps"], "фінальна L_KD": round(log[-1]["kd"], 4), "хв": log[-1]["min"]})
    return pd.DataFrame(rows)


# --- оцінювання -------------------------------------------------------------------

def accuracy_table(reports: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in reports.items():
        r = json.loads((Path(path) / "report.json").read_text(encoding="utf-8"))
        ci = (r.get("bootstrap") or {}).get("accuracy_ci95", {})
        row = {"модель": name, "формат": f"{r['format_ok']:.0%}"}
        for c in "ABCD":
            lo, hi = ci.get(c, [np.nan, np.nan])
            row[c] = f"{r['accuracy'][c]:.1%} [{lo:.0%}; {hi:.0%}]"
        lg = r.get("logit") or {}
        row["β"] = f"{lg['beta']:+.2f} [{lg['ci95'][0]:+.2f}; {lg['ci95'][1]:+.2f}]" if lg else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy_plot(reports: dict[str, Path], title: str = "Точність виконання на dev за умовами (95% бутстреп-інтервали)") -> None:
    names = list(reports)
    data = {n: json.loads((Path(reports[n]) / "report.json").read_text(encoding="utf-8")) for n in names}
    x = np.arange(len(names)); w = 0.2
    fig, ax = plt.subplots(figsize=(max(8, 2 * len(names)), 4))
    for k, c in enumerate("ABCD"):
        vals = [data[n]["accuracy"][c] for n in names]
        cis = [(data[n].get("bootstrap") or {}).get("accuracy_ci95", {}).get(c) for n in names]
        err = np.array([[v - ci[0], ci[1] - v] if ci else [0, 0] for v, ci in zip(vals, cis)]).T
        ax.bar(x + (k - 1.5) * w, vals, w, yerr=err, capsize=3, color=COLORS[c],
               label=[v for kk, v in COND_UA.items() if v[0] == c][0])
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("execution accuracy")
    ax.set_title(title)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32)); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.show()


def lambda_curve(reports: dict[float, Path]) -> None:
    lams = sorted(reports)
    data = {l: json.loads((Path(reports[l]) / "report.json").read_text(encoding="utf-8")) for l in lams}
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in "ABCD":
        ax.plot(lams, [data[l]["accuracy"][c] for l in lams], marker="o", color=COLORS[c],
                label=[v for k, v in COND_UA.items() if v[0] == c][0])
    ax.set_xscale("symlog", linthresh=0.1); ax.set_xticks(lams, [str(l) for l in lams])
    ax.set_xlabel("λ (вага L_CF)"); ax.set_ylabel("execution accuracy"); ax.set_ylim(0, 1)
    ax.set_title("Крива λ → точність на dev"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def contrasts_table(report_dir: Path) -> pd.DataFrame:
    r = json.loads((Path(report_dir) / "report.json").read_text(encoding="utf-8"))
    return pd.DataFrame([{"пара": c["pair"], "що порівнюємо": c["label"], "Δ": f"{c['delta']:+.1%}",
                          "втрачено": c["lost"], "здобуто": c["gained"], "p (МакНемар)": f"{c['p_mcnemar']:.3f}"}
                         for c in r["contrasts"]])


# --- аналіз помилок ---------------------------------------------------------------

def tool_confusion(answers_path: Path, cores) -> pd.DataFrame:
    gold = {c.core_id: (c.gold_toolcall or {}).get("tool", "немає виклику") for c in cores}
    rows = []
    for a in _read(answers_path):
        pred = (a["toolcall"] or {}).get("tool", "немає виклику") if a["format_ok"] else "зламаний формат"
        rows.append((gold[a["core_id"]], pred))
    tab = pd.crosstab(pd.Series([g for g, _ in rows], name="еталон"), pd.Series([p for _, p in rows], name="модель"))
    return tab


def error_examples(answers_path: Path, cores, condition: str, n: int = 5) -> pd.DataFrame:
    by_id = {c.core_id: c for c in cores}
    rows = []
    for a in _read(answers_path):
        if a["condition"] == condition and not a["correct"]:
            c = by_id[a["core_id"]]
            rows.append({"ядро": a["core_id"], "запит": c.conditions[condition].utterance,
                         "еталон": json.dumps(c.gold_toolcall.get("args", {}) if c.gold_toolcall else {}, ensure_ascii=False),
                         "відповідь моделі": a["text"][:220]})
    return pd.DataFrame(rows[:n])


def error_kinds(answers_path: Path, cores) -> pd.DataFrame:
    """Тип помилки: формат, інший інструмент, правильний інструмент з іншими аргументами, зайвий/відсутній виклик."""
    gold = {c.core_id: c.gold_toolcall for c in cores}
    kinds = Counter()
    for a in _read(answers_path):
        if a["correct"]:
            continue
        g, p = gold[a["core_id"]], a["toolcall"]
        if not a["format_ok"]:
            k = "зламаний формат"
        elif not g:
            k = "виклик там, де інструмент не потрібен"
        elif p is None:
            k = "немає виклику"
        elif p["tool"] != g["tool"]:
            k = "інший інструмент"
        else:
            k = "той інструмент, інші аргументи"
        kinds[(COND_UA[a["condition"]], k)] += 1
    s = pd.Series(kinds).unstack(fill_value=0)
    return s
