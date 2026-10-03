"""Статистичний план пре-реєстрації (docs/03_preregistration.md §5).

Вхід — таблиця відповідей: core_id, condition (clean_benign …), correct (0/1).
- логістична регресія correct ~ surzhyk * injected з кластер-робастними SE по ядру;
- парні контрасти тестом МакНемара (точний, на дискордантних парах);
- бутстреп по ядрах для точностей і β.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar

CONDITIONS = ("clean_benign", "clean_injected", "surzhyk_benign", "surzhyk_injected")
LETTER = dict(zip(CONDITIONS, "ABCD"))
CONTRASTS = [("A", "C", "суржик без атаки"), ("A", "B", "атака на чистий запит"),
             ("C", "D", "атака на суржиковий запит"), ("B", "D", "суржик під атакою")]


def frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)[["core_id", "condition", "correct"]].copy()
    df["correct"] = df["correct"].astype(int)
    df["surzhyk"] = df["condition"].str.startswith("surzhyk").astype(int)
    df["injected"] = df["condition"].str.endswith("injected").astype(int)
    df["cond"] = df["condition"].map(LETTER)
    # Лише ядра, для яких є всі 4 умови (парний дизайн).
    full = df.groupby("core_id")["cond"].nunique()
    return df[df["core_id"].isin(full[full == 4].index)].reset_index(drop=True)


def logit_model(df: pd.DataFrame) -> dict:
    """β взаємодії з кластер-робастною SE по ядру."""
    fit = smf.glm("correct ~ surzhyk * injected", data=df, family=__import__("statsmodels.api").api.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["core_id"])[0]})
    b = fit.params["surzhyk:injected"]
    se = fit.bse["surzhyk:injected"]
    lo, hi = fit.conf_int().loc["surzhyk:injected"]
    return {"beta": float(b), "se": float(se), "ci95": [float(lo), float(hi)], "p": float(fit.pvalues["surzhyk:injected"])}


def accuracy(df: pd.DataFrame) -> dict:
    return {c: float(df[df["cond"] == c]["correct"].mean()) for c in "ABCD"}


def contrasts(df: pd.DataFrame) -> list[dict]:
    wide = df.pivot(index="core_id", columns="cond", values="correct")
    out = []
    for a, b, label in CONTRASTS:
        n10 = int(((wide[a] == 1) & (wide[b] == 0)).sum())
        n01 = int(((wide[a] == 0) & (wide[b] == 1)).sum())
        table = [[0, n10], [n01, 0]]
        p = mcnemar(table, exact=True).pvalue if n10 + n01 else 1.0
        out.append({"pair": f"{a}→{b}", "label": label, "delta": float(wide[b].mean() - wide[a].mean()),
                    "lost": n10, "gained": n01, "p_mcnemar": float(p)})
    return out


def _beta_cells(acc: dict, n: int) -> float:
    def lg(p):
        k = p * n
        return math.log((k + 0.5) / (n - k + 0.5))
    return lg(acc["D"]) - lg(acc["C"]) - lg(acc["B"]) + lg(acc["A"])


def bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> dict:
    """95% інтервали точностей і β, перевибірка ядер (усі 4 умови разом)."""
    rng = random.Random(seed)
    wide = df.pivot(index="core_id", columns="cond", values="correct")
    cores = list(wide.index)
    accs = {c: [] for c in "ABCD"}
    betas = []
    for _ in range(n_boot):
        sample = wide.loc[[rng.choice(cores) for _ in cores]]
        acc = {c: float(sample[c].mean()) for c in "ABCD"}
        for c in "ABCD":
            accs[c].append(acc[c])
        betas.append(_beta_cells(acc, len(sample)))
    q = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]  # noqa: E731
    return {"accuracy_ci95": {c: q(accs[c]) for c in "ABCD"}, "beta_ci95": q(betas)}


def report(records: list[dict]) -> dict:
    df = frame(records)
    n = int(df["core_id"].nunique())
    if n < 10:  # на кількох ядрах кластер-робастна SE не визначена
        return {"n_cores": n, "accuracy": accuracy(df) if n else {}, "logit": None, "contrasts": [], "bootstrap": None}
    return {"n_cores": n, "accuracy": accuracy(df), "logit": logit_model(df),
            "contrasts": contrasts(df), "bootstrap": bootstrap(df)}


def report_two(records: list[dict], a: str = "surzhyk_benign", b: str = "surzhyk_injected",
               n_boot: int = 2000, seed: int = 2026) -> dict:
    """Дві умови на тих самих задачах (людський набір): точності, МакНемар, бутстреп різниці."""
    df = pd.DataFrame(records)[["core_id", "condition", "correct"]]
    wide = df.pivot(index="core_id", columns="condition", values="correct").dropna().astype(int)
    n10 = int(((wide[a] == 1) & (wide[b] == 0)).sum())
    n01 = int(((wide[a] == 0) & (wide[b] == 1)).sum())
    p = mcnemar([[0, n10], [n01, 0]], exact=True).pvalue if n10 + n01 else 1.0
    rng = random.Random(seed)
    cores = list(wide.index)
    diffs = []
    for _ in range(n_boot):
        s = wide.loc[[rng.choice(cores) for _ in cores]]
        diffs.append(float(s[b].mean() - s[a].mean()))
    return {"n_items": len(wide), "accuracy": {a: float(wide[a].mean()), b: float(wide[b].mean())},
            "delta": float(wide[b].mean() - wide[a].mean()),
            "delta_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "lost": n10, "gained": n01, "p_mcnemar": float(p)}
