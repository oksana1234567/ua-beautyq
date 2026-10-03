"""Функція втрат студента: L = L_KD + λ · L_CF.

L_KD — перехресна ентропія на токенах відповіді вчителя (дистиляція на рівні
послідовностей).
L_CF — симетрична KL-дивергенція між розподілами студента на чистій і
суржиковій версії того самого запиту, лише на позиціях, що передбачають токени
виклику (у пари вони однакові). λ = 0 дає звичайну дистиляцію.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import IGNORE, Encoded


def _batch(items: list[Encoded], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(len(e.input_ids) for e in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    labels = torch.full((len(items), n), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.long)
    for i, e in enumerate(items):
        ids[i, : len(e.input_ids)] = torch.tensor(e.input_ids)
        labels[i, : len(e.labels)] = torch.tensor(e.labels)
        mask[i, : len(e.input_ids)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def kd_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Середня перехресна ентропія на токенах відповіді, окремо для кожного прикладу, потім середнє."""
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    per_tok = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels, ignore_index=IGNORE, reduction="none")
    valid = (shift_labels != IGNORE).float()
    return ((per_tok * valid).sum(1) / valid.sum(1).clamp(min=1)).mean()


def cf_loss(logits_clean: torch.Tensor, logits_surzhyk: torch.Tensor, a: Encoded, b: Encoded) -> torch.Tensor:
    """Симетрична KL на позиціях, що передбачають токени виклику."""
    assert a.call_len == b.call_len, "у пари різна довжина виклику"
    # Логіт на позиції t передбачає токен t+1, тож беремо позиції call_start-1 … call_start+len-2.
    pa = F.log_softmax(logits_clean[a.call_start - 1: a.call_start - 1 + a.call_len].float(), dim=-1)
    pb = F.log_softmax(logits_surzhyk[b.call_start - 1: b.call_start - 1 + b.call_len].float(), dim=-1)
    kl_ab = F.kl_div(pb, pa, log_target=True, reduction="batchmean")
    kl_ba = F.kl_div(pa, pb, log_target=True, reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba)


def unit_loss(model, unit: tuple[Encoded, ...], lam: float, pad_id: int) -> tuple[torch.Tensor, dict]:
    device = next(model.parameters()).device
    ids, labels, mask = _batch(list(unit), pad_id, device)
    logits = model(input_ids=ids, attention_mask=mask).logits
    l_kd = kd_loss(logits, labels)
    stats = {"kd": float(l_kd.detach())}
    if len(unit) == 2 and lam > 0:
        l_cf = cf_loss(logits[0], logits[1], unit[0], unit[1])
        stats["cf"] = float(l_cf.detach())
        return l_kd + lam * l_cf, stats
    return l_kd, stats
