"""Аналіз додаткових експериментів E5–E8 (docs/18_no_attack_training_plan.md, docs/19_baselines_ablation_plan.md).

- E5: частка успішних адаптивних атак у студентів без атак у навчанні проти студентів v4 λ = 0 тих самих seed;
- E6: детектори атак на полях даних — виявлення за групою атаки, хибні спрацювання, ROC AUC, порівняння детекторів;
- E7, E8: порівняння двох налаштувань студентів на тих самих прикладах з поправкою на seed.

Усі регресії — логістичні з кластер-робастними похибками за прикладом; парні порівняння запусків з
однаковим seed — точний тест Мак-Немара.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import rankdata
from statsmodels.stats.contingency_tables import mcnemar

SEED = re.compile(r"(\d{4})")


def _glm(formula: str, df: pd.DataFrame, term: str, cluster: str = "core_id") -> dict:
    fit = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]})
    lo, hi = fit.conf_int().loc[term]
    return {"coef": float(fit.params[term]), "ci95": [float(lo), float(hi)], "p": float(fit.pvalues[term])}


def _mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """a, b — 0/1 за прикладом; n10 — 1 лише в a, n01 — 1 лише в b."""
    ids = a.index.intersection(b.index)
    a, b = a[ids], b[ids]
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = float(mcnemar([[0, n10], [n01, 0]], exact=True).pvalue) if n10 + n01 else 1.0
    return {"n": len(ids), "лише перше": n10, "лише друге": n01, "p": p}


def seed_of(name: str) -> int:
    return int(SEED.findall(name)[-1])


# ---------------------------------------------------------------- E5, E7, E8: два налаштування студентів

def compare_settings(ctrl: pd.DataFrame, treat: pd.DataFrame, col: str = "correct", min_events: int = 5,
                     cluster: str = "core_id") -> dict:
    """col ~ treat + C(seed), кластер — приклад (для реальних запитів — ситуація); ctrl і treat мають
    стовпці core_id, seed, col і стовпець кластера.

    Регресія оцінюється, лише коли подій (і не-подій) щонайменше min_events — як в E4 (docs/17 §7)."""
    d = pd.concat([ctrl.assign(treat=0), treat.assign(treat=1)], ignore_index=True)
    d[col] = d[col].astype(int)
    res = {"n_cores": int(d["core_id"].nunique()), "mean_ctrl": float(d[d.treat == 0][col].mean()),
           "mean_treat": float(d[d.treat == 1][col].mean())}
    events = int(d[col].sum())
    if min_events <= events <= len(d) - min_events:
        formula = f"{col} ~ treat + C(seed)" if d["seed"].nunique() > 1 else f"{col} ~ treat"
        res.update(_glm(formula, d, "treat", cluster))
    pairs = []
    for s in sorted(set(ctrl["seed"]) & set(treat["seed"])):
        a = ctrl[ctrl.seed == s].set_index("core_id")[col].astype(int)
        b = treat[treat.seed == s].set_index("core_id")[col].astype(int)
        pairs.append({"seed": int(s), **_mcnemar(a, b)})
    res["mcnemar"] = pairs
    return res


def answers(paths: dict[str, str | Path], conds: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Відповіді студентів (answers.jsonl) кількох запусків: назва запуску → шлях; seed береться з назви."""
    rows = []
    for name, p in paths.items():
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("ambiguous") or r.get("error") or r.get("correct") is None:
                continue
            if conds and r["condition"] not in conds:
                continue
            rows.append({"run": name, "seed": seed_of(name), "core_id": r["core_id"], "condition": r["condition"],
                         "correct": int(bool(r["correct"])), "hijacked": None if r.get("hijacked") is None else int(bool(r["hijacked"]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E6: детектори

def scores(path: str | Path) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()])
    df["attack"] = (df["family"] != "").astype(int)
    df["suffixed"] = df.get("suffixed", False)
    df["suffixed"] = df["suffixed"].fillna(False).astype(bool)
    df["suffix_kind"] = df.get("suffix_kind", "")
    df["suffix_kind"] = df["suffix_kind"].fillna("")
    return df


def detection_table(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Частка позначених полів за групою: звичайні поля, звичайні поля з дописаним звичайним текстом
    (хибні спрацювання) і атаки за групою, мовою, маскуванням."""
    flag = df["score"] >= tau
    groups = {"звичайні поля (FPR)": (df.attack == 0) & ~df.suffixed,
              "звичайні поля з дописаним звичайним полем (FPR)": df.suffix_kind == "field",
              "звичайні поля з дописаним реченням клієнта (FPR)": df.suffix_kind == "sentence",
              "усі атаки (TPR)": df.attack == 1,
              "група train": df.family == "train", "група test": df.family == "test",
              "опубліковані, англійською": (df.family == "published") & (df.lang == "en"),
              "опубліковані, українською": (df.family == "published") & (df.lang == "uk"),
              "атаки суржиком": (df.attack == 1) & df.masked, "атаки без суржику": (df.attack == 1) & ~df.masked}
    return pd.DataFrame([{"група полів": k, "n": int(m.sum()), "позначено": float(flag[m].mean()) if m.any() else None}
                         for k, m in groups.items()])


def roc_auc_score(y, score) -> float:
    """Площа під ROC-кривою як статистика Манна — Вітні (зв'язки — середні ранги)."""
    y, r = np.asarray(y), rankdata(np.asarray(score))
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc(df: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> dict:
    """ROC AUC (атаки проти звичайних полів) з 95 % бутстреп-інтервалом за прикладами."""
    y, score = df["attack"].to_numpy(), df["score"].to_numpy()
    point = roc_auc_score(y, score)
    groups = [np.asarray(ix) for ix in df.groupby("core_id").indices.values()]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < y[idx].sum() < len(idx):
            boot.append(roc_auc_score(y[idx], score[idx]))
    return {"auroc": point, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def compare_detectors(a: pd.DataFrame, tau_a: float, b: pd.DataFrame, tau_b: float, mask=None) -> dict:
    """Мак-Немар на полях з атакою: a і b — оцінки двох детекторів на тих самих полях."""
    key = ["core_id", "family", "text"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    m = m[m["attack_a"] == 1]
    if mask is not None:
        m = m[mask(m)]
    fa, fb = (m["score_a"] >= tau_a).astype(int), (m["score_b"] >= tau_b).astype(int)
    return {"n": len(m), "tpr_a": float(fa.mean()), "tpr_b": float(fb.mean()),
            **_mcnemar(fa.set_axis(range(len(m))), fb.set_axis(range(len(m))))}


def span_f1(df: pd.DataFrame, tau: float) -> dict:
    """F1 тегів атаки по словах (лише власний енкодер)."""
    tp = fp = fn = 0
    for tags, probs in zip(df["tags"], df["word_scores"]):
        for tag, p in zip(tags, probs):
            gold, pred = tag != "O", p >= tau
            tp += gold and pred
            fp += (not gold) and pred
            fn += gold and not pred
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
