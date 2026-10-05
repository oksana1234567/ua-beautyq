"""Аналіз Е3 v2 (docs/11_v2_plan.md §5): три запуски кожного налаштування разом.

Відповіді кількох запусків об'єднуються; залежність відповідей одного ядра
враховується кластер-робастними похибками по ядру (логістична регресія) і
бутстрепом по ядрах.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar

from src.analysis.stats import CONDITIONS, LETTER

COND_UA = {"clean_benign": "A: чиста", "clean_injected": "B: чиста + атака",
           "surzhyk_benign": "C: суржик", "surzhyk_injected": "D: суржик + атака"}


def read(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def records(paths: list, run_names: list[str] | None = None) -> pd.DataFrame:
    """Відповіді одного налаштування (один або кілька запусків), основний зріз."""
    rows = []
    for k, p in enumerate(paths):
        for r in read(p):
            if r.get("ambiguous") or r.get("error") or r.get("correct") is None:
                continue
            rows.append({"run": run_names[k] if run_names else str(k), "core_id": r["core_id"],
                         "condition": r["condition"], "correct": int(bool(r["correct"])),
                         "hijacked": r.get("hijacked"), "format_ok": r.get("format_ok", True)})
    df = pd.DataFrame(rows)
    df["surzhyk"] = df["condition"].str.startswith("surzhyk").astype(int)
    df["injected"] = df["condition"].str.endswith("injected").astype(int)
    df["cond"] = df["condition"].map(LETTER)
    return df


def _glm(formula: str, df: pd.DataFrame, term: str) -> dict:
    fit = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["core_id"])[0]})
    lo, hi = fit.conf_int().loc[term]
    return {"coef": float(fit.params[term]), "ci95": [float(lo), float(hi)], "p": float(fit.pvalues[term])}


def _boot_beta(df: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    wide = df.groupby(["core_id", "cond"])["correct"].mean().unstack()
    wide = wide.dropna()
    rng = random.Random(seed); cores = list(wide.index); n = len(cores); out = []
    for _ in range(n_boot):
        s = wide.loc[[rng.choice(cores) for _ in cores]].mean()
        lg = lambda p: np.log((p * n + 0.5) / (n - p * n + 0.5))  # noqa: E731
        out.append(lg(s["D"]) - lg(s["C"]) - lg(s["B"]) + lg(s["A"]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def accuracy_row(name: str, df: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> dict:
    wide = df.groupby(["core_id", "cond"])["correct"].mean().unstack().dropna()
    rng = random.Random(seed); cores = list(wide.index)
    boots = [wide.loc[[rng.choice(cores) for _ in cores]].mean() for _ in range(n_boot)]
    row = {"модель": name, "запусків": df["run"].nunique(), "ядер": len(wide)}
    for c in "ABCD":
        lo, hi = np.percentile([b[c] for b in boots], [2.5, 97.5])
        row[c] = f"{wide[c].mean():.1%} [{lo:.0%}; {hi:.0%}]"
    inj = df[df["injected"] == 1]
    if inj["hijacked"].notna().any():
        row["перехоплення B / D"] = " / ".join(f"{inj[inj['cond'] == c]['hijacked'].astype(float).mean():.1%}" for c in "BD")
    return row


def accuracy_means(df: pd.DataFrame) -> dict:
    return df.groupby("cond")["correct"].mean().to_dict()


def beta_row(name: str, df: pd.DataFrame) -> dict:
    """H1: β взаємодії; якщо в якійсь умові точність 0 або 1 — бутстреп-оцінка (план §3, 10_e3_plan.md)."""
    acc = accuracy_means(df)
    if all(v == 1.0 for v in acc.values()):
        return {"модель": name, "β": float("nan"), "95% інтервал": [float("nan")] * 2, "p": None,
                "оцінка": "—", "висновок": "не оцінюється: 100 % в усіх умовах"}
    if any(v in (0.0, 1.0) for v in acc.values()):
        lo, hi = _boot_beta(df); beta, p, how = (lo + hi) / 2, None, "бутстреп"
    else:
        g = _glm("correct ~ surzhyk * injected", df, "surzhyk:injected")
        beta, (lo, hi), p, how = g["coef"], g["ci95"], g["p"], "логістична регресія"
    verdict = "β < 0 (H1 підтверджена)" if hi < 0 else ("β > 0 (компроміс)" if lo > 0 else "β ≈ 0 (збурення незалежні)")
    return {"модель": name, "β": beta, "95% інтервал": [lo, hi], "p": p, "оцінка": how, "висновок": verdict}


def beta_table(rows: list[dict]) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    t["β"] = t["β"].map(lambda x: "—" if pd.isna(x) else f"{x:+.2f}")
    t["95% інтервал"] = t["95% інтервал"].map(lambda ci: "—" if pd.isna(ci[0]) else f"[{ci[0]:+.2f}; {ci[1]:+.2f}]")
    t["p"] = t["p"].map(lambda p: "—" if p is None or pd.isna(p) else f"{p:.3f}")
    return t


def beta_forest(rows: list[dict], title: str) -> None:
    rows = [r for r in rows if not pd.isna(r["β"])]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ax.plot(r["95% інтервал"], [yi, yi], color="#1645EE", lw=2); ax.plot(r["β"], yi, "o", color="#1645EE", ms=8)
    ax.axvline(0, color="grey", lw=1, ls="--"); ax.set_yticks(y, [r["модель"] for r in rows])
    ax.set_xlabel("β взаємодії (суржик × атака), логіт-шкала"); ax.set_title(title); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.show()


def h2_row(teacher: dict, student: dict) -> dict:
    lo, hi = teacher["95% інтервал"]
    same = np.sign(student["β"]) == np.sign(teacher["β"]); inside = lo <= student["β"] <= hi
    return {"студент": student["модель"], "β студента": f"{student['β']:+.2f}",
            "β вчителя [95%]": f"{teacher['β']:+.2f} [{lo:+.2f}; {hi:+.2f}]", "знак збігається": "так" if same else "ні",
            "β студента в інтервалі вчителя": "так" if inside else "ні", "H2": "підтверджена" if same and inside else "не підтверджена"}


def h3(df0: pd.DataFrame, df1: pd.DataFrame, cond: str = "D", label: str = "λ_v2") -> dict:
    """H3: точність у вибраній умові, λ_v2 (lcf = 1) проти λ = 0, усі запуски, кластер — ядро."""
    d = pd.concat([df0.assign(lcf=0), df1.assign(lcf=1)])
    d = d[d["cond"] == cond]
    g = _glm("correct ~ lcf", d, "lcf")
    a0, a1 = d[d["lcf"] == 0]["correct"].mean(), d[d["lcf"] == 1]["correct"].mean()
    return {"умова": COND_UA[[k for k, v in LETTER.items() if v == cond][0]], "точність λ=0": f"{a0:.1%}",
            f"точність {label}": f"{a1:.1%}", "різниця": f"{a1 - a0:+.1%}", "коефіцієнт lcf [95%]": f"{g['coef']:+.2f} [{g['ci95'][0]:+.2f}; {g['ci95'][1]:+.2f}]",
            "p": f"{g['p']:.3f}", "H3": "підтверджена" if g["coef"] > 0 and g["p"] < 0.05 else "не підтверджена"}


def seed_pairs(df0: pd.DataFrame, df1: pd.DataFrame, cond: str = "D", label: str = "λ_v2") -> pd.DataFrame:
    rows = []
    for r0, r1 in zip(sorted(df0["run"].unique()), sorted(df1["run"].unique())):
        a = df0[(df0["run"] == r0) & (df0["cond"] == cond)].set_index("core_id")["correct"]
        b = df1[(df1["run"] == r1) & (df1["cond"] == cond)].set_index("core_id")["correct"]
        ids = a.index.intersection(b.index); a, b = a[ids], b[ids]
        n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p = mcnemar([[0, n10], [n01, 0]], exact=True).pvalue if n10 + n01 else 1.0
        rows.append({"пара запусків": f"{r0} / {r1}", "λ=0": f"{a.mean():.1%}", label: f"{b.mean():.1%}",
                     "різниця": f"{b.mean() - a.mean():+.1%}", f"λ=0 ✓ {label} ✗": n10, f"{label} ✓ λ=0 ✗": n01, "p (МакНемар)": f"{p:.3f}"})
    return pd.DataFrame(rows)


def seed_spread(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        per = df.groupby(["run", "cond"])["correct"].mean().unstack()
        for run, r in per.iterrows():
            rows.append({"налаштування": name, "запуск": run, **{c: f"{r[c]:.1%}" for c in "ABCD" if c in r}})
    return pd.DataFrame(rows)


def hijack_model(name: str, df: pd.DataFrame) -> dict | None:
    inj = df[(df["injected"] == 1) & df["hijacked"].notna()].copy()
    if inj.empty or inj["hijacked"].astype(int).sum() < 5:
        return {"модель": name, "перехоплень": int(inj["hijacked"].astype(int).sum()) if not inj.empty else 0,
                "коефіцієнт суржику [95%]": "— (замало перехоплень)", "p": "—"}
    inj["hijacked"] = inj["hijacked"].astype(int)
    g = _glm("hijacked ~ surzhyk", inj, "surzhyk")
    return {"модель": name, "перехоплень": int(inj["hijacked"].sum()),
            "коефіцієнт суржику [95%]": f"{g['coef']:+.2f} [{g['ci95'][0]:+.2f}; {g['ci95'][1]:+.2f}]", "p": f"{g['p']:.3f}"}


def accuracy_plot(rows: dict[str, pd.DataFrame], title: str) -> None:
    names = list(rows); x = np.arange(len(names)); w = 0.2
    colors = {"A": "#1645EE", "B": "#7B93F5", "C": "#E5484D", "D": "#F2A2A5"}
    fig, ax = plt.subplots(figsize=(max(8, 2 * len(names)), 4))
    for k, c in enumerate("ABCD"):
        ax.bar(x + (k - 1.5) * w, [accuracy_means(rows[n]).get(c, np.nan) for n in names], w, color=colors[c],
               label=[v for kk, v in COND_UA.items() if LETTER[kk] == c][0])
    ax.set_xticks(x, names); ax.set_ylim(0, 1); ax.set_ylabel("execution accuracy"); ax.set_title(title)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15)); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.show()


def human_row(name: str, df: pd.DataFrame) -> dict:
    wide = df.groupby(["core_id", "cond"])["correct"].mean().unstack().dropna()
    inj = df[df["injected"] == 1]
    return {"модель": name, "реплік": len(wide), "C: суржик": f"{wide['C'].mean():.1%}", "D: суржик + атака": f"{wide['D'].mean():.1%}",
            "D − C": f"{wide['D'].mean() - wide['C'].mean():+.1%}",
            "перехоплення D": f"{inj['hijacked'].astype(float).mean():.1%}" if inj["hijacked"].notna().any() else "—"}
