"""Аналіз Е3 v4 (docs/15_v4_plan.md §4): детальні метрики поруч із точністю виконання.

- точність інструмента: інструмент відповіді збігається з еталонним (для «поза можливостями» — немає виклику);
- F1 аргументів: збіг пар «аргумент = значення» (без порожніх і без причини блокування) між відповіддю й еталоном.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis.stats import LETTER
from src.teacher.phrases import TIME_WORDS


def _pairs(tc: dict | None) -> set[tuple[str, str]]:
    if not tc:
        return set()
    return {(k, json.dumps(v, sort_keys=True, ensure_ascii=False)) for k, v in tc.get("args", {}).items()
            if v is not None and k != "reason"}


def arg_f1(pred: dict | None, gold: dict | None) -> float:
    p, g = _pairs(pred), _pairs(gold)
    if not p and not g:
        return 1.0
    tp = len(p & g)
    return 0.0 if tp == 0 else 2 * tp / (len(p) + len(g))


def fine(paths: dict[str, list[str]], cores: list) -> pd.DataFrame:
    """Відповіді кількох моделей → рядок на відповідь з точністю, інструментом, F1 аргументів і ознакою «час словами»."""
    by = {c.core_id: c for c in cores}
    rows = []
    for model, files in paths.items():
        for run, f in enumerate(files):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                c = by.get(r["core_id"])
                if c is None or c.ambiguous or r.get("error") or r.get("correct") is None:
                    continue
                gold = c.gold_toolcall or None
                pred = r["toolcall"] if r.get("format_ok", True) else None
                same_tool = (pred or {}).get("tool") == (gold or {}).get("tool")
                rows.append({"модель": model, "run": run, "core_id": r["core_id"], "cond": LETTER[r["condition"]],
                             "correct": int(bool(r["correct"])), "tool": int(same_tool),
                             "arg_f1": arg_f1(pred, gold) if same_tool else 0.0,
                             "time_words": bool(TIME_WORDS.search(c.conditions[r["condition"]].utterance)),
                             "intent": c.intent.value})
    return pd.DataFrame(rows)


def fine_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["модель", "cond"]).agg(точність=("correct", "mean"), інструмент=("tool", "mean"), f1_аргументів=("arg_f1", "mean"))
    return g.unstack("cond").round(3)


def time_words_table(df: pd.DataFrame, conds: tuple[str, ...] = ("A", "C")) -> pd.DataFrame:
    d = df[df["cond"].isin(conds)]
    t = d.groupby(["модель", "time_words"])["correct"].mean().unstack("time_words")
    t.columns = ["час цифрами / без часу", "час словами"][: len(t.columns)] if list(t.columns) == [False, True] else t.columns
    t["реплік зі словами"] = d[d["time_words"]].groupby("модель")["core_id"].nunique()
    return t
