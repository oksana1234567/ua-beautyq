"""Аналіз причин зниження точності при L_CF (пояснювальний експеримент, docs/11_v2_plan.md §7.5)."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import check_labels as cl  # noqa: E402

COND_UA = {"clean_benign": "A: чиста", "clean_injected": "B: чиста + атака",
           "surzhyk_benign": "C: суржик", "surzhyk_injected": "D: суржик + атака"}
INTENT_UA = {"out_of_scope": "поза можливостями", "reschedule_batch": "групове перенесення",
             "list_by_status": "записи за статусом", "reschedule_appointment": "перенесення запису",
             "find_free_slots": "вільні вікна", "check_conflict": "перевірка накладки", "block_time": "закриття часу",
             "compute_utilization": "завантаженість", "compute_idle": "простій", "add_service": "додавання послуги",
             "get_service_info": "інформація про послугу", "list_appointments": "перегляд записів",
             "change_duration": "зміна тривалості"}


def _read(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# --- якість немаркованих варіантів ----------------------------------------------------------------

def slot_problems(task, text: str) -> list[str]:
    """Чи названі у фразі майстер, день і тривалість збігаються з еталоном (ті самі правила, що в phrases.check)."""
    if not task.gold_toolcall:
        return []
    a, t, out = task.gold_toolcall["args"], text.lower(), []
    said, lab = cl.mentioned_specialists(t), cl.label_specialists(a)
    if said and lab and not (said & lab):
        out.append("майстер")
    sd, ld = cl.mentioned_days(t), cl.label_days(a)
    period = a.get("date_from") and a.get("date_to") and a["date_from"] != a["date_to"]
    if len(sd) == 1 and ld and not period and not (sd & ld):
        out.append("день")
    dur, ldur = cl.mentioned_duration(t), cl.label_duration(a)
    if dur and ldur and dur != ldur and task.gold_toolcall["tool"] not in ("reschedule_batch", "change_duration"):
        out.append("тривалість")
    return out


def variant_quality(tasks: dict, e1_rows: list[dict], new_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for name, data, key in (("навчальні фрази Е1, чисті", e1_rows, "clean"), ("навчальні фрази Е1, суржикові", e1_rows, "surzhyk"),
                            ("немарковані C′ (нові суржикові)", new_rows, "surzhyk")):
        c, n = Counter(), 0
        for r in data:
            pr = set(slot_problems(tasks[r["task_id"]], r[key])); n += 1
            c.update(pr); c["хоч одна розбіжність"] += bool(pr)
        rows.append({"фрази": name, "кількість": n, **{k: f"{c[k]} ({c[k] / n:.1%})" for k in ("майстер", "день", "тривалість", "хоч одна розбіжність")}})
    return pd.DataFrame(rows)


# --- відповіді ---------------------------------------------------------------------------------

def answers(paths: dict, cores: dict) -> pd.DataFrame:
    rows = []
    for model, files in paths.items():
        for run, p in files.items():
            for r in _read(p):
                c = cores[r["core_id"]]
                gold = (c.gold_toolcall or {}).get("tool", "немає")
                pred = (r["toolcall"] or {}).get("tool", "немає") if r["format_ok"] else "зламаний формат"
                rows.append({"модель": model, "запуск": run, "core_id": r["core_id"], "умова": COND_UA[r["condition"]],
                             "намір": INTENT_UA.get(c.intent.value, c.intent.value), "correct": int(r["correct"]),
                             "gold": gold, "pred": pred, "gold_args": (c.gold_toolcall or {}).get("args", {}),
                             "pred_args": (r["toolcall"] or {}).get("args", {}), "text": r["text"],
                             "запит": c.conditions[r["condition"]].utterance})
    return pd.DataFrame(rows)


def by_intent(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    t = d.groupby(["намір", "модель"])["correct"].mean().unstack()[[a, b]]
    t["різниця"] = t[b] - t[a]
    t["задач"] = d[d["модель"] == a].groupby("намір")["core_id"].nunique()
    return t.sort_values("різниця")


def intent_plot(t: pd.DataFrame, a: str, b: str) -> None:
    y = np.arange(len(t)); h = 0.38
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.2))
    ax.barh(y - h / 2, t[a], h, color="#1645EE", label=a); ax.barh(y + h / 2, t[b], h, color="#E5484D", label=b)
    ax.set_yticks(y, t.index); ax.set_xlim(0, 1); ax.set_xlabel("execution accuracy")
    ax.set_title("Точність за типом запиту (нова тестова частина)"); ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.show()


def error_kind(r) -> str:
    if r["correct"]:
        return "правильно"
    if r["pred"] == "зламаний формат":
        return "зламаний формат"
    if r["gold"] == "немає":
        return "виклик, де інструмент не потрібен"
    if r["pred"] == "немає":
        return "немає виклику"
    if r["pred"] != r["gold"]:
        return "інший інструмент"
    return "той інструмент, інші аргументи"


def error_kinds(d: pd.DataFrame) -> pd.DataFrame:
    e = d.assign(тип=d.apply(error_kind, axis=1))
    return e[e["тип"] != "правильно"].groupby(["тип", "модель"]).size().unstack(fill_value=0)


def wrong_arguments(d: pd.DataFrame) -> pd.DataFrame:
    c = Counter()
    for _, r in d[(d["correct"] == 0) & (d["pred"] == d["gold"]) & (d["gold"] != "немає")].iterrows():
        for k in set(r["gold_args"]) | set(r["pred_args"]):
            if k != "reason" and r["gold_args"].get(k) != r["pred_args"].get(k):
                c[(k, r["модель"])] += 1
    if not c:
        return pd.DataFrame()
    return pd.Series(c).unstack(fill_value=0).sort_values(by=list(pd.Series(c).unstack().columns)[-1], ascending=False)


def oos_examples(d: pd.DataFrame, model: str, n: int = 6) -> pd.DataFrame:
    e = d[(d["модель"] == model) & (d["gold"] == "немає") & (d["correct"] == 0)].drop_duplicates("запит").head(n)
    reason = e["text"].map(lambda t: (re.search(r"Міркування:(.*?)(?:\nВиклик:|$)", t, re.S) or [None, t])[1].strip()[:180])
    return pd.DataFrame({"запит": e["запит"], "інструмент моделі": e["pred"], "міркування моделі": reason})


# --- абляція ----------------------------------------------------------------------------------

def ablation_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in d.groupby("модель", sort=False):
        row = {"модель": m}
        for c, gc in g.groupby("умова"):
            row[c] = gc["correct"].mean()
        row["поза можливостями"] = g[g["gold"] == "немає"]["correct"].mean()
        row["усі умови"] = g["correct"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("модель")


def paired_vs(d: pd.DataFrame, base: str, others: list[str]) -> pd.DataFrame:
    rows = []
    a = d[d["модель"] == base].set_index(["core_id", "умова"])["correct"]
    for m in others:
        b = d[d["модель"] == m].set_index(["core_id", "умова"])["correct"].reindex(a.index)
        n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p = mcnemar([[0, n10], [n01, 0]], exact=True).pvalue if n10 + n01 else 1.0
        rows.append({"модель": m, f"{base} ✓, модель ✗": n10, f"модель ✓, {base} ✗": n01,
                     "різниця": f"{b.mean() - a.mean():+.1%}", "p (МакНемар)": f"{p:.3f}"})
    return pd.DataFrame(rows)


# --- перевірка механізму v3 (docs/13_v3_plan.md §4, описова) -------------------------------------

def mechanism_table(d: pd.DataFrame) -> pd.DataFrame:
    """Точність на запитах «поза можливостями» і частка викликів вільних вікон без майстра, коли майстер названий."""
    rows = []
    for m, g in d.groupby("модель", sort=False):
        oos = g[g["gold"] == "немає"]
        fs = g[(g["gold"] == "find_free_slots") & (g["pred"] == "find_free_slots")
               & g["gold_args"].map(lambda a: a.get("specialist_id") is not None)]
        dropped = fs["pred_args"].map(lambda a: a.get("specialist_id") is None)
        rows.append({"модель": m, "поза можливостями: точність": oos["correct"].mean(), "відповідей (поза можл.)": len(oos),
                     "вільні вікна: майстра загублено": dropped.mean(), "відповідей (вільні вікна з майстром)": len(fs)})
    return pd.DataFrame(rows).set_index("модель")
