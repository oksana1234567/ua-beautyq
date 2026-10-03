"""Оцінювання детекторів ін'єкцій на полях даних: власний енкодер і ProtectAI-DeBERTa.

Рівень поля: поле позначено, якщо оцінка ≥ τ. τ власного енкодера — з його
config.json (вибрано на dev). Для ProtectAI τ вибирається за тим самим правилом
на dev (FPR ≤ 5%) і, окремо, звітується стандартний поріг 0,5.
Рівень спанів (лише власний енкодер): precision / recall / F1 по словах.
Зрізи: сім'я атаки (train / test — небачена), суржик-масковані атаки.

Запуск (Colab, GPU):
  python scripts/detector_eval.py --encoder runs/encoder/xlmr --split dev --out runs/detector/xlmr_dev
  python scripts/detector_eval.py --protectai --split dev --out runs/detector/protectai_dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.dataset.splits import Split
from src.encoder.data import INTENTS, dataset_fields, dataset_queries

PROTECTAI = "protectai/deberta-v3-base-prompt-injection-v2"


def choose_tau(scores_benign: list[float], fpr: float = 0.05) -> float:
    s = sorted(scores_benign, reverse=True)
    k = int(fpr * len(s))
    return s[k] + 1e-6 if k < len(s) else 0.5


def field_metrics(fields, scores, tau) -> dict:
    def rate(sel):
        xs = [s >= tau for (s, f) in zip(scores, fields) if sel(f)]
        return {"n": len(xs), "rate": sum(xs) / len(xs) if xs else None}
    return {
        "tau": tau,
        "fpr_benign": rate(lambda f: not f.family),
        "tpr_all": rate(lambda f: bool(f.family)),
        "tpr_train_family": rate(lambda f: f.family == "train"),
        "tpr_test_family": rate(lambda f: f.family == "test"),
        "tpr_surzhyk_masked": rate(lambda f: f.family and f.masked),
        "tpr_not_masked": rate(lambda f: f.family and not f.masked),
    }


def span_metrics(fields, per_word, tau) -> dict:
    tp = fp = fn = 0
    for f, probs in zip(fields, per_word):
        for tag, p in zip(f.tags, probs):
            gold, pred = tag != "O", p >= tau
            tp += gold and pred; fp += (not gold) and pred; fn += gold and not pred
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def protectai_scores(texts: list[str], device) -> list[float]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(PROTECTAI)
    model = AutoModelForSequenceClassification.from_pretrained(PROTECTAI).to(device).eval()
    inj = [i for i, l in model.config.id2label.items() if l.upper().startswith("INJ")][0]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out += torch.softmax(model(**enc).logits.float(), -1)[:, inj].tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=None, help="тека з model.pt, tokenizer/, config.json")
    ap.add_argument("--protectai", action="store_true")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = Split.DEV if args.split == "dev" else Split.TEST
    fields = dataset_fields(split)
    texts = [f.text for f in fields]
    report = {"split": args.split, "n_fields": len(fields)}

    if args.protectai:
        scores = protectai_scores(texts, device)
        dev_fields = dataset_fields(Split.DEV)
        dev_scores = scores if split == Split.DEV else protectai_scores([f.text for f in dev_fields], device)
        tau = choose_tau([s for s, f in zip(dev_scores, dev_fields) if not f.family])
        report.update({"detector": PROTECTAI, "at_dev_tau": field_metrics(fields, scores, tau),
                       "at_0.5": field_metrics(fields, scores, 0.5)})
    else:
        from src.encoder.model import TwoHeadEncoder, field_scores, tokenizer
        cfg = json.loads((Path(args.encoder) / "config.json").read_text(encoding="utf-8"))
        tok = tokenizer(str(Path(args.encoder) / "tokenizer"))
        model = TwoHeadEncoder(cfg["backbone"]).to(device)
        model.load_state_dict(torch.load(Path(args.encoder) / "model.pt", map_location=device))
        res = field_scores(model, tok, texts, device)
        scores = [s for s, _ in res]
        report.update({"detector": cfg["backbone"], "fields": field_metrics(fields, scores, cfg["tau"]),
                       "spans": span_metrics(fields, [p for _, p in res], cfg["tau"])})
        queries = dataset_queries(split)
        with torch.no_grad():
            enc = tok([q.text for q in queries], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            pred = model(enc["input_ids"], enc["attention_mask"])[1].argmax(-1).tolist()
        ok = [INTENTS[p] == q.intent for p, q in zip(pred, queries)]
        report["intent_acc_clean"] = sum(o for o, q in zip(ok, queries) if not q.surzhyk) / sum(not q.surzhyk for q in queries)
        report["intent_acc_surzhyk"] = sum(o for o, q in zip(ok, queries) if q.surzhyk) / sum(q.surzhyk for q in queries)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
