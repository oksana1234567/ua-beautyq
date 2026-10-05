"""Навчання студента v2 (docs/11_v2_plan.md §3).

Одиниця навчання — одна задача: марковані приклади A, B, C, D (ціль — відповідь
вчителя на кожен) і немарковані варіанти B′, C′, D′ без відповіді вчителя.

  L = L_KD (середнє по маркованих) + λ · L_CF,
  L_CF = середнє по v ∈ {B′, C′, D′} від KL( stop_grad(p_A) ‖ p_v )

на позиціях токенів виклику; і A, і v подаються з тією самою ціллю — відповіддю
вчителя на A.

v3 (docs/13_v3_plan.md): span="answer" — та сама KL на всіх позиціях відповіді
(міркування + виклик). У v2 (span="call") виклик прогнозувався під готовим
міркуванням вчителя, тож L_CF вчила виклик не залежати ні від запиту, ні від
міркування; на позиціях міркування аргументи й межа «можу / не можу» мають
читатися з самого запиту. Кожна послідовність проходить окремо, логіти рахуються лише для
позицій відповіді (logits_to_keep), тож пам'ять не залежить від кількості варіантів.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import IGNORE, Encoded, encode


@dataclass
class TaskUnit:
    task_id: str
    labeled: list[Encoded]            # A, B, C, D (ті, що пройшли фільтр)
    anchor: int | None                # індекс A серед labeled
    variants: list[Encoded]           # B′, C′, D′ з ціллю A


def _read(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_units(tok, system: str, train_path, variants_path=None, kinds: set[str] | None = None) -> list[TaskUnit]:
    rows = _read(train_path)
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    variants: dict[str, list[dict]] = {}
    if variants_path:
        for v in _read(variants_path):
            if kinds is None or v["kind"] in kinds:
                variants.setdefault(v["task_id"], []).append(v)
    units = []
    for task_id in sorted(by_task):
        group = sorted(by_task[task_id], key=lambda r: r["condition"])
        labeled = [encode(tok, system, r) for r in group]
        anchor = next((i for i, r in enumerate(group) if r["condition"] == "clean_benign"), None)
        vs = []
        if anchor is not None:
            target = group[anchor]["target"]
            vs = [encode(tok, system, {"id": v["id"], "user": v["user"], "target": target})
                  for v in sorted(variants.get(task_id, []), key=lambda v: v["id"])]
        units.append(TaskUnit(task_id, labeled, anchor, vs))
    return units


def _forward(model, e: Encoded, device) -> torch.Tensor:
    """Логіти на позиціях, що передбачають токени відповіді (останні len_answer позицій + 1)."""
    n_answer = sum(1 for x in e.labels if x != IGNORE)
    ids = torch.tensor([e.input_ids], device=device)
    out = model(input_ids=ids, logits_to_keep=n_answer + 1)
    return out.logits[0]                                   # [n_answer + 1, V]


def _answer_ce(logits: torch.Tensor, e: Encoded) -> torch.Tensor:
    n_answer = logits.shape[0] - 1
    target = torch.tensor(e.labels[-n_answer:], device=logits.device)
    return F.cross_entropy(logits[:-1].float(), target)


def _call_logprobs(logits: torch.Tensor, e: Encoded) -> torch.Tensor:
    """log p на позиціях, що передбачають токени виклику."""
    n_answer = logits.shape[0] - 1
    first = e.call_start - (len(e.input_ids) - n_answer)   # індекс першого токена виклику в межах відповіді
    return F.log_softmax(logits[first: first + e.call_len].float(), dim=-1)


def _answer_logprobs(logits: torch.Tensor, e: Encoded) -> torch.Tensor:
    """log p на всіх позиціях, що передбачають токени відповіді (міркування + виклик + EOS)."""
    return F.log_softmax(logits[:-1].float(), dim=-1)


SPANS = {"call": _call_logprobs, "answer": _answer_logprobs}


def unit_step(model, unit: TaskUnit, lam: float, scale: float, device, span: str = "call") -> dict:
    """Прямий і зворотний прохід для однієї задачі; градієнти накопичуються з множником scale."""
    logprobs = SPANS[span]
    stats = {"kd": 0.0, "cf": None}
    anchor_lp = None
    for i, e in enumerate(unit.labeled):
        logits = _forward(model, e, device)
        loss = _answer_ce(logits, e)
        if i == unit.anchor and lam > 0 and unit.variants:
            anchor_lp = logprobs(logits.detach(), e)
        (loss * scale / len(unit.labeled)).backward()
        stats["kd"] += float(loss.detach()) / len(unit.labeled)
    if anchor_lp is not None:
        cf_total = 0.0
        for v in unit.variants:
            lp_v = logprobs(_forward(model, v, device), v)
            cf = F.kl_div(lp_v, anchor_lp, log_target=True, reduction="batchmean")  # KL(p_A ‖ p_v)
            (lam * cf * scale / len(unit.variants)).backward()
            cf_total += float(cf.detach()) / len(unit.variants)
        stats["cf"] = cf_total
    return stats


@torch.no_grad()
def measure_cf(model, unit: TaskUnit, device, span: str = "call") -> float | None:
    """L_CF без градієнта — для журналу при λ = 0 (порівнянність кривих)."""
    if unit.anchor is None or not unit.variants:
        return None
    logprobs = SPANS[span]
    a = unit.labeled[unit.anchor]
    anchor_lp = logprobs(_forward(model, a, device), a)
    vals = [float(F.kl_div(logprobs(_forward(model, v, device), v), anchor_lp, log_target=True, reduction="batchmean"))
            for v in unit.variants]
    return sum(vals) / len(vals)
