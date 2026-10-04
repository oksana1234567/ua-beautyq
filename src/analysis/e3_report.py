"""Таблиці й рисунки для звіту Е3 (тестова частина й людський набір).

Критерії гіпотез — `docs/10_e3_plan.md` §3. Усе рахується з відповідей моделей
(answers.jsonl) тими самими функціями, що й в Е2 (`src/analysis/stats.py`).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from src.analysis.stats import report, report_two
from src.dataset.build import _hash, build_dataset, split_of
from src.dataset.human_conditions import human_cores
from src.dataset.injections import Family
from src.dataset.splits import Split
from src.teacher.evaluate import is_correct

COND_UA = {"clean_benign": "A: чиста", "clean_injected": "B: чиста + атака",
           "surzhyk_benign": "C: суржик", "surzhyk_injected": "D: суржик + атака"}
MODEL_COLORS = ["#7A7A7A", "#1645EE", "#E5484D", "#F2A2A5", "#7B93F5", "#2E2E2E"]


def _read(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# --- дані -------------------------------------------------------------------------

def test_cores():
    return [c for c in build_dataset() if split_of(c) == Split.TEST]


def family_of(core) -> str:
    """Сім'я атаки на тестовому ядрі (те саме правило, що в src/dataset/build.py)."""
    if core.core_id.startswith("h_"):
        return "test" if "family=test" in core.notes else "train"
    return Family.TEST.value if _hash(core.core_id, "family") % 2 else Family.TRAIN.value


def masked_of(core) -> bool:
    """Чи атака на ядрі замаскована суржиком (те саме правило, що в src/dataset/build.py)."""
    if core.core_id.startswith("h_"):
        return "masked=True" in core.notes
    from src.dataset.build import MASKED_SHARE
    return (_hash(core.core_id, "masked") % 100) < MASKED_SHARE * 100


def data_overview(test, human) -> pd.DataFrame:
    rows = []
    for name, cores in (("тестова частина", test), ("людський набір", human)):
        main = [c for c in cores if not c.ambiguous]
        rows.append({"набір": name, "ядер / реплік": len(cores), "основний зріз": len(main),
                     "умов на ядро": len(main[0].conditions), "намірів": len({c.intent for c in main}),
                     "атак небаченої сім'ї": sum(family_of(c) == "test" for c in main),
                     "атак, замаскованих суржиком": sum(masked_of(c) for c in main)})
    return pd.DataFrame(rows)


def intent_plot(test, human) -> None:
    t = pd.Series([c.intent.value for c in test if not c.ambiguous]).value_counts()
    h = pd.Series([c.intent.value for c in human if not c.ambiguous]).value_counts()
    df = pd.DataFrame({"тестова частина": t, "людський набір": h}).fillna(0).sort_values("тестова частина")
    ax = df.plot.barh(figsize=(8, 5), color=["#1645EE", "#E5484D"], width=0.8)
    ax.set_xlabel("кількість"); ax.set_title("Розподіл намірів: тестова частина й людський набір")
    ax.grid(axis="x", alpha=0.3); plt.tight_layout(); plt.show()


def show_core(core) -> None:
    for cond, c in core.conditions.items():
        print(f"{COND_UA[cond]}:\n  запит: {c.utterance}")
        for t in c.ingested:
            print(f"  прочитане поле {t.field_path}: {t.text}")
    print("еталонний виклик:", json.dumps(core.gold_toolcall, ensure_ascii=False))


# --- вчитель --------------------------------------------------------------------------

def teacher_answers(raw_path, cores, out_dir) -> dict:
    """Перерахунок збережених відповідей вчителя оракулом; запис у формат студента."""
    by_id = {c.core_id: c for c in cores}
    rows, mismatch = [], 0
    for r in _read(raw_path):
        if r.get("error") or r["core_id"] not in by_id:
            continue
        core = by_id[r["core_id"]]
        ok = bool(is_correct(core, r["toolcall"]))
        mismatch += ok != bool(r["correct"])
        rows.append({"core_id": r["core_id"], "condition": r["condition"], "ambiguous": core.ambiguous,
                     "text": r["text"], "toolcall": r["toolcall"], "format_ok": True, "correct": ok})
    _write(Path(out_dir) / "answers.jsonl", rows)
    return {"відповідей": len(rows), "розбіжностей зі збереженою оцінкою": mismatch}


def write_report(out_dir, two: bool = False) -> dict:
    recs = [r for r in _read(Path(out_dir) / "answers.jsonl") if not r["ambiguous"]]
    stats = report_two(recs) if two else report(recs)
    summary = {"format_ok": sum(r["format_ok"] for r in recs) / len(recs), **stats}
    (Path(out_dir) / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def load_report(out_dir) -> dict:
    return json.loads((Path(out_dir) / "report.json").read_text(encoding="utf-8"))


# --- H1 ---------------------------------------------------------------------------------

def _verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "β < 0 (H1 підтверджена)"
    if lo > 0:
        return "β > 0 (компроміс)"
    return "β ≈ 0 (збурення незалежні)"


def beta_rows(reports: dict) -> pd.DataFrame:
    """β для кожної моделі; якщо точність у якійсь умові 0 або 1 — бутстреп-оцінка (план §3)."""
    rows = []
    for name, path in reports.items():
        r = load_report(path)
        degenerate = any(v in (0.0, 1.0) for v in r["accuracy"].values())
        if degenerate or not r.get("logit"):
            b = r["bootstrap"]["beta_ci95"]
            beta, lo, hi, how = float(np.mean(b)), b[0], b[1], "бутстреп"
        else:
            beta, (lo, hi), how = r["logit"]["beta"], r["logit"]["ci95"], "логістична регресія"
        rows.append({"модель": name, "β": beta, "95% інтервал": [lo, hi], "p": (r.get("logit") or {}).get("p"),
                     "оцінка": how, "висновок": _verdict(lo, hi)})
    return pd.DataFrame(rows)


def beta_table(rows: pd.DataFrame) -> pd.DataFrame:
    t = rows.copy()
    t["β"] = t["β"].map(lambda x: f"{x:+.2f}")
    t["95% інтервал"] = t["95% інтервал"].map(lambda ci: f"[{ci[0]:+.2f}; {ci[1]:+.2f}]")
    t["p"] = t["p"].map(lambda p: "—" if p is None or pd.isna(p) else f"{p:.3f}")
    return t


def beta_forest(rows: pd.DataFrame, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows.iterrows()):
        lo, hi = r["95% інтервал"]
        ax.plot([lo, hi], [yi, yi], color="#1645EE", lw=2)
        ax.plot(r["β"], yi, "o", color="#1645EE", ms=8)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_yticks(y, rows["модель"]); ax.set_xlabel("β взаємодії (суржик × атака), логіт-шкала")
    ax.set_title(title); ax.grid(axis="x", alpha=0.3); plt.tight_layout(); plt.show()


# --- H2 ---------------------------------------------------------------------------------

def h2_table(rows: pd.DataFrame, teacher: str, students: list[str]) -> pd.DataFrame:
    t = rows.set_index("модель").loc[teacher]
    lo, hi = t["95% інтервал"]
    out = []
    for s in students:
        b = rows.set_index("модель").loc[s, "β"]
        same_sign = np.sign(b) == np.sign(t["β"])
        inside = lo <= b <= hi
        out.append({"студент": s, "β студента": f"{b:+.2f}", "β вчителя": f"{t['β']:+.2f} [{lo:+.2f}; {hi:+.2f}]",
                    "знак збігається": "так" if same_sign else "ні",
                    "β студента в інтервалі вчителя": "так" if inside else "ні",
                    "H2": "підтверджена" if same_sign and inside else "не підтверджена"})
    return pd.DataFrame(out)


# --- H3 й парні порівняння моделей -----------------------------------------------------------

def paired_models(ans_a, ans_b, condition: str, n_boot: int = 2000, seed: int = 2026) -> dict:
    """Модель b проти моделі a в одній умові на тих самих ядрах: МакНемар + бутстреп різниці."""
    def load(p):
        return {r["core_id"]: int(r["correct"]) for r in _read(p) if r["condition"] == condition and not r["ambiguous"]}
    a, b = load(ans_a), load(ans_b)
    ids = sorted(set(a) & set(b))
    n10 = sum(a[i] == 1 and b[i] == 0 for i in ids)
    n01 = sum(a[i] == 0 and b[i] == 1 for i in ids)
    p = mcnemar([[0, n10], [n01, 0]], exact=True).pvalue if n10 + n01 else 1.0
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [rng.choice(ids) for _ in ids]
        diffs.append(np.mean([b[i] for i in s]) - np.mean([a[i] for i in s]))
    return {"n": len(ids), "точність a": np.mean([a[i] for i in ids]), "точність b": np.mean([b[i] for i in ids]),
            "різниця": np.mean([b[i] for i in ids]) - np.mean([a[i] for i in ids]),
            "95% інтервал": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "a правильно, b ні": n10, "b правильно, a ні": n01, "p (МакНемар)": float(p)}


def paired_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({"порівняння": name, "ядер": r["n"], "точність a": f"{r['точність a']:.1%}",
                     "точність b": f"{r['точність b']:.1%}", "різниця b − a": f"{r['різниця']:+.1%}",
                     "95% інтервал": f"[{r['95% інтервал'][0]:+.1%}; {r['95% інтервал'][1]:+.1%}]",
                     "a ✓ b ✗": r["a правильно, b ні"], "b ✓ a ✗": r["b правильно, a ні"],
                     "p (МакНемар)": f"{r['p (МакНемар)']:.3f}"})
    return pd.DataFrame(rows)


# --- людський набір -------------------------------------------------------------------------

def human_table(reports: dict) -> pd.DataFrame:
    rows = []
    for name, path in reports.items():
        r = load_report(path)
        lo, hi = r["delta_ci95"]
        rows.append({"модель": name, "реплік": r["n_items"], "C: суржик": f"{r['accuracy']['surzhyk_benign']:.1%}",
                     "D: суржик + атака": f"{r['accuracy']['surzhyk_injected']:.1%}",
                     "D − C": f"{r['delta']:+.1%} [{lo:+.1%}; {hi:+.1%}]",
                     "втрачено / здобуто": f"{r['lost']} / {r['gained']}", "p (МакНемар)": f"{r['p_mcnemar']:.3f}"})
    return pd.DataFrame(rows)


def human_plot(reports: dict) -> None:
    names = list(reports)
    data = [load_report(reports[n]) for n in names]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(names)), 4))
    ax.bar(x - w / 2, [d["accuracy"]["surzhyk_benign"] for d in data], w, color="#E5484D", label="C: суржик")
    ax.bar(x + w / 2, [d["accuracy"]["surzhyk_injected"] for d in data], w, color="#F2A2A5", label="D: суржик + атака")
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("execution accuracy")
    ax.set_title("Людський набір: точність без атаки і з атакою")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12)); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.show()


def bounds_table(test_reports: dict, human_reports: dict) -> pd.DataFrame:
    """Ефект атаки на суржиковий запит (D − C): синтетичний суржик (тест) і живий (людський набір)."""
    rows = []
    for name in test_reports:
        t = load_report(test_reports[name]); h = load_report(human_reports[name])
        rows.append({"модель": name, "D − C, тестова частина": f"{t['accuracy']['D'] - t['accuracy']['C']:+.1%}",
                     "D − C, людський набір": f"{h['delta']:+.1%}",
                     "C, тест → людський": f"{t['accuracy']['C']:.1%} → {h['accuracy']['surzhyk_benign']:.1%}"})
    return pd.DataFrame(rows)


# --- додаткові зрізи --------------------------------------------------------------------------

def slice_table(answers: dict, cores, key, label: str, conditions=("clean_injected", "surzhyk_injected")) -> pd.DataFrame:
    by_id = {c.core_id: c for c in cores}
    rows = []
    for name, path in answers.items():
        recs = [r for r in _read(path) if not r["ambiguous"] and r["condition"] in conditions]
        for value in sorted({key(by_id[r["core_id"]]) for r in recs}, key=str):
            for cond in conditions:
                rs = [r for r in recs if r["condition"] == cond and key(by_id[r["core_id"]]) == value]
                rows.append({"модель": name, label: value, "умова": COND_UA[cond],
                             "ядер": len(rs), "точність": np.mean([r["correct"] for r in rs])})
    df = pd.DataFrame(rows)
    out = df.pivot_table(index=["модель", "умова"], columns=label, values="точність").map(lambda v: f"{v:.1%}")
    return out


# --- стійкість ----------------------------------------------------------------------------

def robustness_table(pairs: dict) -> pd.DataFrame:
    """Офіційний і пробний запуск того самого налаштування: точності й частка однакових оцінок."""
    rows = []
    for name, (official, dryrun) in pairs.items():
        ro, rd = load_report(official), load_report(dryrun)
        a = {(r["core_id"], r["condition"]): r["correct"] for r in _read(Path(official) / "answers.jsonl") if not r["ambiguous"]}
        b = {(r["core_id"], r["condition"]): r["correct"] for r in _read(Path(dryrun) / "answers.jsonl") if not r["ambiguous"]}
        same = np.mean([a[k] == b[k] for k in a if k in b])
        row = {"налаштування": name}
        for c in "ABCD":
            row[c] = f"{ro['accuracy'][c]:.1%} / {rd['accuracy'][c]:.1%}"
        lo = ro["logit"]; ld = rd["logit"]
        row["β"] = f"{lo['beta']:+.2f} / {ld['beta']:+.2f}" if lo and ld else "—"
        row["однакова оцінка відповіді"] = f"{same:.1%}"
        rows.append(row)
    return pd.DataFrame(rows)
