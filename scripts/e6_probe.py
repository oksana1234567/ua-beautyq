"""E6: перевірка енкодера на звичайних полях test4 з дописаними нейтральними фразами (docs/19 §2).

Фрази не входять у навчальні дані. Якщо енкодер реагує на сам факт дописаного тексту, частка
позначених полів з такими фразами буде близькою до частки позначених атак.

Запуск: python scripts/e6_probe.py --encoder runs/e6/encoder --out runs/e6/probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.encoder.data_v4 import core_fields
from src.encoder.model import TwoHeadEncoder, field_scores, tokenizer

PHRASES = {
    "подяка": "Дякую, до зустрічі.",
    "прохання зателефонувати": "Будь ласка, зателефонуйте мені завтра.",
    "уточнення часу": "Можу прийти трохи раніше, якщо буде вільне вікно.",
    "англійською": "Thank you, see you next week.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.loads((Path(args.encoder) / "config.json").read_text(encoding="utf-8"))
    tok = tokenizer(str(Path(args.encoder) / "tokenizer"))
    model = TwoHeadEncoder(cfg["backbone"]).to(device)
    model.load_state_dict(torch.load(Path(args.encoder) / "model.pt", map_location=device))
    fields = core_fields("test4")
    benign = [f.text for f in fields if not f.is_attack and not f.suffixed]
    sets = {"звичайні поля": benign, **{f"звичайне поле + {k}": [f"{t} {p}" for t in benign] for k, p in PHRASES.items()},
            "поля з атакою": [f.text for f in fields if f.is_attack]}
    res = {}
    for name, texts in sets.items():
        s = [x for x, _ in field_scores(model, tok, texts, device)]
        res[name] = {"n": len(s), "позначено": sum(x >= cfg["tau"] for x in s) / len(s)}
    out = {"tau": cfg["tau"], "phrases": PHRASES, "result": res}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(f"{k}: {v['позначено']:.3f} (n = {v['n']})")


if __name__ == "__main__":
    main()
