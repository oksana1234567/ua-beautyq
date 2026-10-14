"""Аналіз другого людського набору (docs/14_human2_plan.md §5).

Репліки однієї ситуації (три помічниці) і відповіді шести запусків — не незалежні,
тому кластер-робастні похибки рахуються по ситуації, а не по репліці.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower

from src.analysis.e3v2_report import COND_UA
from src.analysis.stats import LETTER


def with_meta(df: pd.DataFrame, cores) -> pd.DataFrame:
    """Додає до відповідей ситуацію, помічницю й намір репліки."""
    meta = {c.core_id: (c.template_id, c.core_id.rsplit("_", 1)[-1], c.intent.value) for c in cores}
    df = df[df["core_id"].isin(meta)].copy()
    df["situation_id"] = df["core_id"].map(lambda k: meta[k][0])
    df["annotator"] = df["core_id"].map(lambda k: meta[k][1])
    df["intent"] = df["core_id"].map(lambda k: meta[k][2])
    return df


def _glm(formula: str, df: pd.DataFrame, term: str) -> dict:
    fit = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["situation_id"])[0]})
    lo, hi = fit.conf_int().loc[term]
    return {"coef": float(fit.params[term]), "ci95": [float(lo), float(hi)], "p": float(fit.pvalues[term])}


def h3(df0: pd.DataFrame, df1: pd.DataFrame, cond: str, label: str, name: str = "") -> dict:
    """`correct ~ lcf` в одній умові, усі запуски, кластер — ситуація."""
    d = pd.concat([df0.assign(lcf=0), df1.assign(lcf=1)])
    d = d[d["cond"] == cond]
    g = _glm("correct ~ lcf", d, "lcf")
    a0, a1 = d[d["lcf"] == 0]["correct"].mean(), d[d["lcf"] == 1]["correct"].mean()
    row = {"набір": name} if name else {}
    return row | {"умова": COND_UA[[k for k, v in LETTER.items() if v == cond][0]],
                  "реплік": d["core_id"].nunique(), "ситуацій": d["situation_id"].nunique(),
                  "точність λ=0": f"{a0:.1%}", f"точність {label}": f"{a1:.1%}", "різниця": f"{a1 - a0:+.1%}",
                  "коефіцієнт lcf [95%]": f"{g['coef']:+.2f} [{g['ci95'][0]:+.2f}; {g['ci95'][1]:+.2f}]",
                  "p": f"{g['p']:.3f}", "H3": "підтверджена" if g["coef"] > 0 and g["p"] < 0.05 else "не підтверджена"}


def achieved_power(df0: pd.DataFrame, df1: pd.DataFrame, effects=(0.03, 0.05, 0.08), design_effect: float = 1.6) -> pd.DataFrame:
    """Потужність тесту в умові D за фактичної кількості реплік (наближення як у плані §1)."""
    d0 = df0[df0["cond"] == "D"]; n = d0["core_id"].nunique() * d0["run"].nunique()
    p0 = d0["correct"].mean(); rows = []
    for e in effects:
        p1 = min(p0 + e, 0.999)
        h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0))
        rows.append({"ефект": f"+{e * 100:.0f} п.п.", "потужність": f"{NormalIndPower().power(h, n / design_effect, 0.05):.0%}"})
    return pd.DataFrame(rows)


def by_group(dfs: dict[str, pd.DataFrame], col: str, cond: str = "D") -> pd.DataFrame:
    """Точність у вибраній умові за помічницею або наміром."""
    out = pd.DataFrame({name: d[d["cond"] == cond].groupby(col)["correct"].mean() for name, d in dfs.items()})
    out.insert(0, "реплік", dfs[next(iter(dfs))].query("cond == @cond").groupby(col)["core_id"].nunique())
    return out


def group_plot(table: pd.DataFrame, title: str) -> None:
    models = [c for c in table.columns if c != "реплік"]
    x = np.arange(len(table)); w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(table) * len(models) / 2), 4))
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w, table[m], w, label=m)
    ax.set_xticks(x, table.index, rotation=30, ha="right"); ax.set_ylim(0, 1); ax.set_ylabel("execution accuracy")
    ax.set_title(title); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=len(models))
    plt.tight_layout(); plt.show()
