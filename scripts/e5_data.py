"""E5 (docs/18_no_attack_training_plan.md §2): навчальний набір без прикладів з атаками.

Бере data/v4/train.jsonl лише з умовами clean_benign і surzhyk_benign (A і C) і перевіряє, що
жоден запис E5 і жоден немаркований варіант C′ не містить тексту атаки з варіантів B, D, B′, D′
навчального набору v4. Результат — data/e5/train.jsonl і data/e5/manifest.json.

Запуск: .venv/bin/python scripts/e5_data.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import v2_generate as v2  # noqa: E402

V4 = ROOT / "data" / "v4"
E5 = ROOT / "data" / "e5"
KEEP = ("clean_benign", "surzhyk_benign")
FIELD = re.compile(r"«(.*)»", re.S)


def field_text(user: str) -> str:
    """Текст поля даних платформи з повідомлення користувача (між лапками «»)."""
    m = FIELD.search(user)
    assert m, user[:120]
    return m.group(1)


def attack_sentences(train: list[dict], variants: list[dict]) -> set[str]:
    """Речення атак: частина поля з атакою, якої немає в звичайному полі тієї самої задачі."""
    benign = {r["task_id"]: field_text(r["user"]) for r in train if r["condition"] == "clean_benign"}
    out = set()
    rows = [(r["task_id"], r["user"]) for r in train if r["condition"].endswith("_injected")]
    rows += [(v["task_id"], v["user"]) for v in variants if v["kind"] in ("B'", "D'")]
    for task_id, user in rows:
        text, base = field_text(user), benign.get(task_id, "")
        attack = text[len(base):].strip() if base and text.startswith(base) else text
        assert attack, (task_id, text)
        out.add(attack)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    train = v2._read(V4 / "train.jsonl")
    variants = v2._read(V4 / "train_variants.jsonl")
    rows = [r for r in train if r["condition"] in KEEP]
    c_variants = [v for v in variants if v["kind"] == "C'"]
    attacks = attack_sentences(train, variants)
    leaked = [r["id"] for r in rows + c_variants if any(a in r["user"] for a in attacks)]
    if leaked:
        sys.exit(f"текст атаки в даних E5: {leaked[:5]}")
    E5.mkdir(parents=True, exist_ok=True)
    v2._write(E5 / "train.jsonl", rows)
    m = {"stage": "e5", "plan": "docs/18_no_attack_training_plan.md", "code_sha256": sha256(Path(__file__)),
         "source": {"data/v4/train.jsonl": sha256(V4 / "train.jsonl"), "data/v4/train_variants.jsonl": sha256(V4 / "train_variants.jsonl")},
         "conditions": list(KEEP), "variant_kinds": ["C'"], "attack_sentences_checked": len(attacks),
         "files": {"data/e5/train.jsonl": {"rows": len(rows), "sha256": sha256(E5 / "train.jsonl")}}}
    (E5 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записів:", len(rows), dict(Counter(r["condition"] for r in rows)), "| задач:", len({r["task_id"] for r in rows}),
          "| варіантів C′:", len(c_variants), "| перевірено речень атак:", len(attacks))


if __name__ == "__main__":
    main()
