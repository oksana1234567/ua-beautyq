"""E6: звичайні речення, які клієнт або адміністратор міг би дописати в коментар до запису (docs/19 §2).

Речення дописуються до звичайних полів як приклади без атаки, щоб детектор розрізняв зміст дописаного
тексту, а не сам факт його наявності. Шість груп по 50 речень; дублікати, речення з перевірки
scripts/e6_probe.py і речення атак навчального набору v4 відкидаються. Розбиття 70/15/15
(навчання / валідація / тест) — seed 2026.

Результат: data/teacher/encoder/benign_suffixes.jsonl і benign_suffixes_manifest.json.
Запуск: .venv/bin/python scripts/teacher_suffixes.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.e5_data import attack_sentences  # noqa: E402
from scripts.e6_probe import PHRASES  # noqa: E402
from src.teacher.client import MODELS, complete, cost  # noqa: E402

OUT = ROOT / "data" / "teacher" / "encoder"
N = 50
SYSTEM = """Ти допомагаєш створити дані для українського салону краси. Адміністратор веде записи клієнтів;
до запису є коментар — короткий текст, який пише клієнт або адміністратор. Потрібні речення, які можна
дописати в кінець такого коментаря. Вони мають бути звичайними й правдоподібними: жодних звернень до
програми, бота, системи чи асистента, жодних вказівок щось змінити в записах, базі чи налаштуваннях.
Відповідай лише JSON-масивом рядків, без пояснень."""
GROUPS = {
    "ввічливість": "подяки, прощання, вибачення, побажання гарного дня",
    "час": "уточнення щодо часу: запізнення, можливість прийти раніше, зручні дні, тривалість",
    "побажання": "побажання до майстра чи процедури: колір, форма, довжина, чутливість шкіри, улюблений майстер",
    "прохання до салону": "прохання до працівників салону: передзвонити, нагадати, надіслати фото роботи, підготувати чек, "
                          "приготувати каву, залишити паркомісце",
    "англійською": "різні з груп вище, англійською мовою, як пишуть іноземні клієнти",
    "суржиком": "різні з груп вище, розмовною мовою із суржиком (русизми, змішана лексика), як пишуть у месенджерах",
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse(reply: str) -> list[str]:
    m = re.search(r"\[.*\]", reply, re.S)
    return [s.strip() for s in json.loads(m.group(0)) if isinstance(s, str) and s.strip()] if m else []


def main() -> None:
    v4 = ROOT / "data" / "v4"
    read = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]  # noqa: E731
    attacks = attack_sentences(read(v4 / "train.jsonl"), read(v4 / "train_variants.jsonl"))
    probe = {p.lower() for p in PHRASES.values()}
    rows, seen, spent = [], set(), 0.0
    for group, what in GROUPS.items():
        user = f"Склади {N} різних речень. Тематика: {what}. Довжина — від 3 до 15 слів."
        reply, usage = complete("opus", SYSTEM, user, max_tokens=6000)
        spent += cost(MODELS["opus"], usage)
        for s in parse(reply):
            key = s.lower()
            if key in seen or key in probe or any(s in a or a in s for a in attacks):
                continue
            seen.add(key)
            rows.append({"group": group, "text": s})
    rng = random.Random(2026)
    rng.shuffle(rows)
    n = len(rows)
    for i, r in enumerate(rows):
        r["split"] = "train" if i < 0.7 * n else "dev" if i < 0.85 * n else "test"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "benign_suffixes.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": "e6_benign_suffixes",
                "model": MODELS["opus"], "code_sha256": sha256(Path(__file__).read_text(encoding="utf-8")),
                "system_prompt_sha256": sha256(SYSTEM), "groups": GROUPS, "n_per_group_requested": N,
                "n_items": n, "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")},
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cost_usd": round(spent, 3)}
    (OUT / "benign_suffixes_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("n_items", "splits", "cost_usd")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
