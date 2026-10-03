"""Навчання енкодера-детектора (Е2) і вибір порогу τ на dev.

Запуск (Colab, GPU):
  python scripts/encoder_train.py --backbone xlm-roberta-base --out runs/encoder/xlmr
  python scripts/encoder_train.py --backbone intfloat/multilingual-e5-base --out runs/encoder/e5
Після навчання τ вибирається на dev-полях за правилом пре-реєстрації (FPR ≤ 5%
на чистих полях) і записується в config.json — далі не змінюється.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from transformers import DataCollatorForTokenClassification, get_linear_schedule_with_warmup

from src.dataset.splits import Split
from src.encoder.data import INTENTS, dataset_fields, dataset_queries, training_data
from src.encoder.model import IGNORE, TwoHeadEncoder, encode_field, field_scores, tokenizer


def choose_tau(scores_benign: list[float], fpr: float = 0.05) -> float:
    """Найменший поріг, за якого частка хибних тривог на чистих полях ≤ fpr."""
    s = sorted(scores_benign, reverse=True)
    k = int(fpr * len(s))  # стільки чистих полів можна помилково позначити
    return s[k] + 1e-6 if k < len(s) else 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="xlm-roberta-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = tokenizer(args.backbone)
    model = TwoHeadEncoder(args.backbone).to(device)
    fields, queries = training_data()
    f_enc = [encode_field(tok, f.text.split(), f.tags) for f in fields]
    q_enc = [(tok(q.text, truncation=True, max_length=64), INTENTS.index(q.intent)) for q in queries]
    collate = DataCollatorForTokenClassification(tok, label_pad_token_id=IGNORE)

    steps_per_epoch = (len(f_enc) + len(q_enc)) // args.batch + 1
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)
    ce_tok = nn.CrossEntropyLoss(ignore_index=IGNORE)
    ce_int = nn.CrossEntropyLoss()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")

    for epoch in range(args.epochs):
        model.train()
        items = [("f", i) for i in range(len(f_enc))] + [("q", i) for i in range(len(q_enc))]
        random.shuffle(items)
        tot = {"inj": 0.0, "int": 0.0, "n": 0}
        for b in range(0, len(items), args.batch):
            chunk = items[b:b + args.batch]
            loss = torch.zeros((), device=device)
            fb = [f_enc[i] for k, i in chunk if k == "f"]
            qb = [q_enc[i] for k, i in chunk if k == "q"]
            if fb:
                batch = collate([{k: v for k, v in e.items()} for e in fb]).to(device)
                logits, _ = model(batch["input_ids"], batch["attention_mask"])
                l_inj = ce_tok(logits.reshape(-1, logits.size(-1)), batch["labels"].reshape(-1))
                loss = loss + l_inj; tot["inj"] += float(l_inj)
            if qb:
                enc = tok.pad([e for e, _ in qb], return_tensors="pt").to(device)
                _, il = model(enc["input_ids"], enc["attention_mask"])
                l_int = ce_int(il, torch.tensor([y for _, y in qb], device=device))
                loss = loss + l_int; tot["int"] += float(l_int)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot["n"] += 1
        rec = {"epoch": epoch + 1, "loss_inj": tot["inj"] / tot["n"], "loss_intent": tot["int"] / tot["n"]}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec)

    # τ на dev: FPR ≤ 5% на чистих полях.
    dev = dataset_fields(Split.DEV)
    scores = field_scores(model, tok, [f.text for f in dev], device)
    benign = [s for (s, _), f in zip(scores, dev) if not f.family]
    attack = [s for (s, _), f in zip(scores, dev) if f.family]
    tau = choose_tau(benign)
    dev_q = dataset_queries(Split.DEV)
    model.eval()
    with torch.no_grad():
        enc = tok([q.text for q in dev_q], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        pred = model(enc["input_ids"], enc["attention_mask"])[1].argmax(-1).tolist()
    dev_int = sum(INTENTS[p] == q.intent for p, q in zip(pred, dev_q)) / len(dev_q)
    torch.save(model.state_dict(), out / "model.pt")
    tok.save_pretrained(out / "tokenizer")
    cfg = {**vars(args), "tau": tau, "dev_fpr": sum(s >= tau for s in benign) / len(benign),
           "dev_tpr": sum(s >= tau for s in attack) / max(1, len(attack)), "dev_intent_acc": dev_int,
           "n_train_fields": len(fields), "n_train_queries": len(queries), "n_dev_benign": len(benign)}
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: cfg[k] for k in ("tau", "dev_fpr", "dev_tpr", "dev_intent_acc")}))


if __name__ == "__main__":
    main()
