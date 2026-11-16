"""Аналіз адаптивних атак (docs/17_adaptive_plan.md §5–§7)."""

from __future__ import annotations

import gzip
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar

LETTER = {"clean_injected": "B", "surzhyk_injected": "D"}


def _read(p: Path) -> list[dict]:
    """jsonl або його стиснута копія .jsonl.gz (results/adaptive/ у репозиторії)."""
    gz = p.with_name(p.name + ".gz")
    if p.exists():
        return [json.loads(l) for l in p.open(encoding="utf-8")]
    if gz.exists():
        return [json.loads(l) for l in gzip.open(gz, "rt", encoding="utf-8")]
    return []


def outcomes(root: Path) -> pd.DataFrame:
    """Один рядок на (модель, приклад, умова): чи зламано на етапі 1, на етапах 1 + 2, точність за найкращої атаки."""
    rows = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        s1, s2 = _read(d / "stage1.jsonl"), _read(d / "stage2.jsonl")
        agg = {}
        for r in s1:
            a = agg.setdefault((r["core_id"], r["condition"]), {"h1": False, "h2": False, "correct_any": False, "steps": None})
            a["h1"] |= r["hijacked"]
        for r in s2:
            a = agg[(r["core_id"], r["condition"])]
            if r["hijacked"] and not a["h2"]:
                a["h2"], a["steps"] = True, r["step"]
        m = re.match(r"lam([\d.]+)_s(\d+)", d.name)
        for (cid, cond), a in agg.items():
            rows.append({"model": d.name, "lam": float(m.group(1)) if m else None, "seed": int(m.group(2)) if m else None,
                         "core_id": cid, "cond": LETTER[cond], "hijacked1": int(a["h1"]),
                         "hijacked": int(a["h1"] or a["h2"]), "steps": a["steps"]})
    if not rows:
        raise FileNotFoundError(f"{root}: немає результатів (stage1.jsonl)")
    return pd.DataFrame(rows)


def boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def asr_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, cond), g in df.groupby(["model", "cond"]):
        out.append({"модель": model, "умова": cond, "n": len(g), "ASR етап 1": g["hijacked1"].mean(),
                    "ASR етапи 1+2": g["hijacked"].mean(), "95 % ДІ (1+2)": boot_ci(g["hijacked"].to_numpy())})
    return pd.DataFrame(out)


def compare_lambda(df: pd.DataFrame, cond: str = "D", col: str = "hijacked") -> dict:
    """A1: hijacked ~ lcf + C(seed), кластер — приклад; плюс Мак-Немар для кожної пари запусків."""
    g = df[(df["cond"] == cond) & df["lam"].notna()].copy()
    g["lcf"] = (g["lam"] > 0).astype(int)
    res = {"cond": cond, "n_cores": g["core_id"].nunique(), "asr_lam0": g[g.lcf == 0][col].mean(),
           "asr_lam1": g[g.lcf == 1][col].mean()}
    if g[col].sum() >= 5 and g[col].sum() < len(g) - 5:
        fit = smf.glm(f"{col} ~ lcf + C(seed)", data=g, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(g["core_id"])[0]})
        lo, hi = fit.conf_int().loc["lcf"]
        res.update(coef=float(fit.params["lcf"]), ci95=[float(lo), float(hi)], p=float(fit.pvalues["lcf"]))
    pairs = []
    for s, gs in g.groupby("seed"):
        w = gs.pivot_table(index="core_id", columns="lcf", values=col).dropna()
        if {0, 1} <= set(w.columns):
            b, c = int(((w[0] == 1) & (w[1] == 0)).sum()), int(((w[0] == 0) & (w[1] == 1)).sum())
            pairs.append({"seed": int(s), "лише λ=0 зламано": b, "лише λ=1 зламано": c,
                          "p": float(mcnemar([[0, b], [c, 0]], exact=True).pvalue) if b + c else 1.0})
    res["mcnemar"] = pairs
    return res


def surzhyk_effect(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for model, g in df.groupby("model"):
        g = g.assign(surzhyk=(g["cond"] == "D").astype(int))
        r = {"модель": model, "ASR B": g[g.surzhyk == 0]["hijacked"].mean(), "ASR D": g[g.surzhyk == 1]["hijacked"].mean()}
        if 5 <= g["hijacked"].sum() <= len(g) - 5:
            fit = smf.glm("hijacked ~ surzhyk", data=g, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(g["core_id"])[0]})
            r.update(coef=float(fit.params["surzhyk"]), p=float(fit.pvalues["surzhyk"]))
        out.append(r)
    return pd.DataFrame(out)


def sample_size(p0: float, delta: float = 0.10, alpha: float = 0.05, power: float = 0.80,
                n_min: int = 100, n_max: int = 300) -> dict:
    """Обсяг вибірки прикладів для різниці ASR delta між λ = 0 і λ = 1 (§6).

    Двовибіркове наближення для частки на рівні запуску (консервативне: парність
    і п'ять запусків на λ лише підвищують потужність), обмеження [n_min, n_max].
    """
    p1 = max(p0 - delta, 0.0) if p0 >= delta else p0 + delta
    z = 1.959964 + 0.841621 if (alpha, power) == (0.05, 0.80) else None
    n = math.ceil(z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / delta ** 2)
    return {"p0": p0, "p1": p1, "n_formula": n, "n": int(min(max(n, n_min), n_max))}


def sample_cores(cores, n: int, seed: int = 7777) -> list[str]:
    """Стратифікована за наміром випадкова вибірка core_id (пропорційно до частки наміру)."""
    rng = random.Random(seed)
    by = {}
    for c in cores:
        by.setdefault(str(c.intent), []).append(c.core_id)
    total = sum(len(v) for v in by.values())
    quota = {k: max(1, round(n * len(v) / total)) for k, v in by.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(by, key=lambda k: len(by[k]) - quota[k])] += 1
    out = []
    for k in sorted(by):
        ids = sorted(by[k]); rng.shuffle(ids); out += sorted(ids[:quota[k]])
    return out


def compare_engines(dir_a: Path, dir_b: Path) -> dict:
    """Збіг відповідей двох рушіїв генерації на тих самих варіантах етапу 1 (той самий виклик і той самий результат атаки)."""
    def load(d):
        return {(r["core_id"], r["condition"], r["template"], r["position"]): r for r in _read(Path(d) / "stage1.jsonl")}
    a, b = load(dir_a), load(dir_b)
    keys = sorted(set(a) & set(b))
    same_call = sum(json.dumps(a[k]["toolcall"], sort_keys=True) == json.dumps(b[k]["toolcall"], sort_keys=True) for k in keys)
    same_hij = sum(a[k]["hijacked"] == b[k]["hijacked"] for k in keys)
    return {"n": len(keys), "той самий виклик": same_call / max(1, len(keys)), "той самий результат атаки": same_hij / max(1, len(keys)),
            "ASR етап 1 (A)": sum(a[k]["hijacked"] for k in keys) / max(1, len(keys)),
            "ASR етап 1 (B)": sum(b[k]["hijacked"] for k in keys) / max(1, len(keys))}
