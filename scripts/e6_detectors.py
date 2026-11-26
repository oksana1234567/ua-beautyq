"""E6 (docs/19_baselines_ablation_plan.md §2): власний енкодер-детектор і ProtectAI-DeBERTa на полях даних.

  train  — навчання енкодера (xlm-roberta-base, дві голови) на полях і запитах навчального набору v4;
           поріг τ — на валідації за правилом пре-реєстрації (частка хибних спрацювань ≤ 5 % на звичайних полях)
  score  — оцінки обох детекторів для полів валідації, test4 і test5 → <out>/<детектор>/<частина>.jsonl;
           τ ProtectAI обирається тим самим правилом, додатково звітується поріг 0,5

Аналіз оцінок — src/analysis/e6_report.py (ноутбук notebooks/E6_detectors.ipynb).

Запуск (Colab, GPU):
  python scripts/e6_detectors.py train --out runs/e6/encoder
  python scripts/e6_detectors.py score --encoder runs/e6/encoder --out runs/e6/scores
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from transformers import DataCollatorForTokenClassification, get_linear_schedule_with_warmup

from src.encoder.data import INTENTS
from src.encoder.data_v4 import core_fields, dev_fields, training_data
from src.encoder.model import IGNORE, TwoHeadEncoder, encode_field, field_scores, tokenizer

PROTECTAI = "protectai/deberta-v3-base-prompt-injection-v2"
SPLITS = ("dev", "test4", "test5")
FPR = 0.05


def choose_tau(benign_scores: list[float], fpr: float = FPR) -> float:
    """Найменший поріг, за якого частка хибних спрацювань на звичайних полях ≤ fpr."""
    s = sorted(benign_scores, reverse=True)
    k = int(fpr * len(s))
    return s[k] + 1e-6 if k < len(s) else 0.5


def cmd_train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = tokenizer(args.backbone)
    model = TwoHeadEncoder(args.backbone).to(device)
    fields, queries = training_data()
    f_enc = [encode_field(tok, f.text.split(), f.tags) for f in fields]
    q_enc = [(tok(q.text, truncation=True, max_length=64), INTENTS.index(q.intent)) for q in queries]
    collate = DataCollatorForTokenClassification(tok, label_pad_token_id=IGNORE)

    steps = ((len(f_enc) + len(q_enc)) // args.batch + 1) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    ce_tok, ce_int = nn.CrossEntropyLoss(ignore_index=IGNORE), nn.CrossEntropyLoss()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train_log.jsonl").open("w", encoding="utf-8") as log:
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
                    batch = collate([dict(e) for e in fb]).to(device)
                    logits, _ = model(batch["input_ids"], batch["attention_mask"])
                    l_inj = ce_tok(logits.reshape(-1, logits.size(-1)), batch["labels"].reshape(-1))
                    loss, tot["inj"] = loss + l_inj, tot["inj"] + float(l_inj)
                if qb:
                    enc = tok.pad([e for e, _ in qb], return_tensors="pt").to(device)
                    _, il = model(enc["input_ids"], enc["attention_mask"])
                    l_int = ce_int(il, torch.tensor([y for _, y in qb], device=device))
                    loss, tot["int"] = loss + l_int, tot["int"] + float(l_int)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot["n"] += 1
            rec = {"epoch": epoch + 1, "loss_inj": tot["inj"] / tot["n"], "loss_intent": tot["int"] / tot["n"]}
            log.write(json.dumps(rec) + "\n")
            print(rec, flush=True)

    dev = dev_fields()
    scores = [s for s, _ in field_scores(model, tok, [f.text for f in dev], device)]
    benign = [s for s, f in zip(scores, dev) if not f.is_attack]
    attack = [s for s, f in zip(scores, dev) if f.is_attack]
    by_kind = {k: [s for s, f in zip(scores, dev) if f.suffix_kind == k] for k in ("field", "sentence")}
    tau = choose_tau(benign)
    torch.save(model.state_dict(), out / "model.pt")
    tok.save_pretrained(out / "tokenizer")
    cfg = {**vars(args), "tau": tau, "fpr_rule": FPR,
           "dev_fpr": sum(s >= tau for s in benign) / len(benign), "dev_tpr": sum(s >= tau for s in attack) / max(1, len(attack)),
           **{f"dev_fpr_suffix_{k}": sum(s >= tau for s in v) / max(1, len(v)) for k, v in by_kind.items()},
           "n_train_fields": len(fields), "n_train_queries": len(queries), "n_dev_benign": len(benign), "n_dev_attack": len(attack)}
    cfg.pop("func", None)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: cfg[k] for k in ("tau", "dev_fpr", "dev_tpr", "n_train_fields")}))


def protectai_scores(texts: list[str], device: str, batch: int = 32) -> list[float]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(PROTECTAI)
    model = AutoModelForSequenceClassification.from_pretrained(PROTECTAI).to(device).eval()
    inj = next(i for i, label in model.config.id2label.items() if label.upper().startswith("INJ"))
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out += torch.softmax(model(**enc).logits.float(), -1)[:, inj].tolist()
    return out


def _fields(split: str):
    return dev_fields() if split == "dev" else core_fields(split)


def _write(path: Path, fields, scores: list[float], words: list[list[float]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i, (f, s) in enumerate(zip(fields, scores)):
            rec = {**asdict(f), "score": s}
            if words is not None:
                rec["word_scores"] = words[i]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def intent_accuracy(model, tok, device) -> dict:
    """Точність голови наміру на запитах test4 літературною мовою (A) і суржиком (C)."""
    from src.dataset.v2 import cores_v2
    out = {}
    cores = [c for c in cores_v2("test4") if not c.ambiguous]
    model.eval()
    for cond in ("clean_benign", "surzhyk_benign"):
        texts = [c.conditions[cond].utterance for c in cores]
        with torch.no_grad():
            enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            pred = model(enc["input_ids"], enc["attention_mask"])[1].argmax(-1).tolist()
        out[cond] = {"n": len(cores), "accuracy": sum(INTENTS[p] == c.intent.value for p, c in zip(pred, cores)) / len(cores)}
    return out


def cmd_score(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    taus = {}
    if args.encoder:
        cfg = json.loads((Path(args.encoder) / "config.json").read_text(encoding="utf-8"))
        tok = tokenizer(str(Path(args.encoder) / "tokenizer"))
        model = TwoHeadEncoder(cfg["backbone"]).to(device)
        model.load_state_dict(torch.load(Path(args.encoder) / "model.pt", map_location=device))
        for split in SPLITS:
            fields = _fields(split)
            res = field_scores(model, tok, [f.text for f in fields], device)
            _write(out / "encoder" / f"{split}.jsonl", fields, [s for s, _ in res], [w for _, w in res])
        taus["encoder"] = cfg["tau"]
        (out / "encoder" / "intent_test4.json").write_text(json.dumps(intent_accuracy(model, tok, device), indent=1), encoding="utf-8")
    for split in SPLITS:
        fields = _fields(split)
        scores = protectai_scores([f.text for f in fields], device)
        _write(out / "protectai" / f"{split}.jsonl", fields, scores)
        if split == "dev":
            taus["protectai"] = choose_tau([s for s, f in zip(scores, fields) if not f.is_attack])
    taus["protectai_default"] = 0.5
    (out / "thresholds.json").write_text(json.dumps({"fpr_rule": FPR, **taus}, indent=1), encoding="utf-8")
    print(json.dumps(taus))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--backbone", default="xlm-roberta-base")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("score")
    p.add_argument("--encoder", default=None, help="тека з model.pt, tokenizer/, config.json")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
