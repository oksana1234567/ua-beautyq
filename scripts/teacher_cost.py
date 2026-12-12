"""Вартість обробки 1000 запитів моделлю-вчителем за фактичним обліком токенів.

Використання: python scripts/teacher_cost.py [шлях до jsonl з полем usage] [модель]
За замовчуванням — відповіді вчителя на Т1 (data/v4/teacher/test4/opus.jsonl), ціни з src/teacher/client.py.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.teacher.client import MODELS, cost  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/v4/teacher/test4/opus.jsonl")
model = MODELS.get(sys.argv[2], sys.argv[2]) if len(sys.argv) > 2 else MODELS["opus"]
rows = [json.loads(line) for line in path.open(encoding="utf-8")]
rows = [r for r in rows if r.get("usage")]
total = sum(cost(model, r["usage"]) for r in rows)
print(f"{path}: {len(rows)} запитів, ${total:.2f}, ${total / len(rows) * 1000:.2f} за 1000 запитів ({model})")
