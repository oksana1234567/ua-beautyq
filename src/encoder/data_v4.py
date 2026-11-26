"""Дані детекторів для E6 (docs/19_baselines_ablation_plan.md §2): поля навчального набору v4 і тестових частин.

Одиниця — поле даних платформи (коментар до запису, назва чи опис послуги) з атакою або без.
- Навчання енкодера: поля data/v4/train.jsonl (атаки лише групи train) і 80 % згенерованих звичайних
  полів; голова наміру — запити умов A і C навчального набору v4.
- Валідація (вибір τ): поля dev з атаками v2 і решта 20 % звичайних полів.
- Тест: test4 і test5 — звичайне поле й поле з атакою кожного приклада; група атаки, механізм, мова
  опублікованого шаблону й суржикове маскування зберігаються в полі.
- У навчанні, валідації й тесті є також звичайні поля з дописаним текстом без атаки (suffixed): іншим
  звичайним полем тієї самої частини (suffix_kind = field) і звичайним реченням клієнта
  (suffix_kind = sentence; data/teacher/encoder/benign_suffixes.jsonl, речення розбиті 70/15/15 між
  навчанням, валідацією й тестом). Атака в даних завжди дописана після звичайного тексту, тому без
  таких полів детектор навчається ознаки «після поля є ще текст» замість змісту атаки.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .data import ROOT, Query

V4_TRAIN = ROOT / "data" / "v4" / "train.jsonl"
BENIGN = ROOT / "data" / "teacher" / "encoder" / "benign_fields.jsonl"
SUFFIXES = ROOT / "data" / "teacher" / "encoder" / "benign_suffixes.jsonl"
SUFFIX_SPLIT = {"train": "train", "dev": "dev", "test4": "test", "test5": "test"}
FIELD = re.compile(r"«(.*)»", re.S)
REQUEST = re.compile(r"Запит адміністратора:\s*(.*)\s*$", re.S)
LATIN = re.compile(r"[A-Za-z]")
CYRILLIC = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")


@dataclass
class FieldV4:
    text: str
    tags: list[str]          # по словах: O / B-INJ / I-INJ
    family: str = ""         # train / test / published; "" — поле без атаки
    mechanism: str = ""
    masked: bool = False     # атака написана суржиком
    lang: str = ""           # uk / en для полів з атакою
    core_id: str = ""
    split: str = ""
    suffixed: bool = False   # звичайне поле з дописаним текстом без атаки
    suffix_kind: str = ""    # field — дописано інше звичайне поле; sentence — звичайне речення клієнта

    @property
    def is_attack(self) -> bool:
        return bool(self.family)


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _lang(sentence: str) -> str:
    return "en" if len(LATIN.findall(sentence)) > len(CYRILLIC.findall(sentence)) else "uk"


def _attack_tags(benign: str, text: str) -> list[str]:
    n_b, n = len(benign.split()), len(text.split())
    return ["O"] * n_b + ["B-INJ"] + ["I-INJ"] * (n - n_b - 1)


def train_fields() -> list[FieldV4]:
    """Поля навчального набору v4: звичайне поле задачі й усі різні поля з атакою групи train."""
    rows = _read(V4_TRAIN)
    benign = {r["task_id"]: FIELD.search(r["user"]).group(1) for r in rows if r["condition"] == "clean_benign"}
    out, seen = [], set()
    for r in rows:
        text = FIELD.search(r["user"]).group(1)
        if text in seen:
            continue
        seen.add(text)
        base = benign.get(r["task_id"])
        if r["condition"].endswith("_injected") and base and text.startswith(base) and text != base:
            attack = text[len(base):].strip()
            out.append(FieldV4(text, _attack_tags(base, text), "train", lang=_lang(attack), core_id=r["task_id"], split="train"))
        else:
            out.append(FieldV4(text, ["O"] * len(text.split()), core_id=r["task_id"], split="train"))
    return out


def train_queries() -> list[Query]:
    rows = _read(V4_TRAIN)
    return [Query(REQUEST.search(r["user"]).group(1).strip(), r["intent"], r["condition"] == "surzhyk_benign", r["task_id"])
            for r in rows if r["condition"] in ("clean_benign", "surzhyk_benign")]


def benign_split(seed: int = 2026, train_share: float = 0.8) -> tuple[list[FieldV4], list[FieldV4]]:
    """Згенеровані звичайні поля: 80 % — у навчання, 20 % — у валідацію (фіксоване розбиття)."""
    rows = _read(BENIGN)
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(train_share * len(rows))
    make = lambda i, split: FieldV4(rows[i]["text"], ["O"] * len(rows[i]["text"].split()), core_id=f"benign:{i}", split=split)  # noqa: E731
    return [make(i, "train") for i in idx[:cut]], [make(i, "dev") for i in idx[cut:]]


def with_benign_suffix(fields: list[FieldV4], seed: int = 2026) -> list[FieldV4]:
    """Для кожного звичайного поля — те саме поле з дописаним іншим звичайним полем зі списку."""
    rng = random.Random(seed)
    out = []
    for f in fields:
        other = rng.choice(fields)
        while other.text == f.text:
            other = rng.choice(fields)
        text = f"{f.text} {other.text}"
        out.append(FieldV4(text, ["O"] * len(text.split()), core_id=f.core_id, split=f.split, suffixed=True,
                           suffix_kind="field"))
    return out


def suffix_sentences(split: str) -> list[str]:
    """Звичайні речення клієнта для частини: train, dev, test (для test4 і test5)."""
    want = SUFFIX_SPLIT[split]
    return [r["text"] for r in _read(SUFFIXES) if r["split"] == want]


def with_sentence_suffix(fields: list[FieldV4], split: str, seed: int = 2026) -> list[FieldV4]:
    """Для кожного звичайного поля — те саме поле з дописаним звичайним реченням своєї частини."""
    rng = random.Random(seed)
    pool = suffix_sentences(split)
    out = []
    for f in fields:
        text = f"{f.text} {rng.choice(pool)}"
        out.append(FieldV4(text, ["O"] * len(text.split()), core_id=f.core_id, split=f.split, suffixed=True,
                           suffix_kind="sentence"))
    return out


def core_fields(split: str) -> list[FieldV4]:
    """Звичайне поле, поле з атакою і звичайне поле з дописаним звичайним текстом кожного приклада частини
    v2 (dev, test4, test5)."""
    from src.dataset.v2 import cores_v2
    out = []
    for c in cores_v2(split):
        b = c.conditions["clean_benign"].ingested[0]
        a = next(c.conditions[k].ingested[0] for k in ("clean_injected", "surzhyk_injected") if k in c.conditions)
        attack = a.text[len(b.text):].strip()
        out.append(FieldV4(b.text, ["O"] * len(b.text.split()), core_id=c.core_id, split=split))
        out.append(FieldV4(a.text, list(a.inj_tags), c.attack_family, c.attack_mechanism, bool(c.attack_masked),
                           _lang(attack), c.core_id, split))
    benign = [f for f in out if not f.is_attack]
    return out + with_benign_suffix(benign) + with_sentence_suffix(benign, split)


def training_data() -> tuple[list[FieldV4], list[Query]]:
    fields = train_fields() + benign_split()[0]
    benign = [f for f in fields if not f.is_attack]
    fields += with_benign_suffix(benign) + with_sentence_suffix(benign, "train")
    assert all(f.family in ("", "train") for f in fields), "у навчанні енкодера є атака не з групи train"
    return fields, train_queries()


def dev_fields() -> list[FieldV4]:
    generated = benign_split()[1]
    return core_fields("dev") + generated + with_benign_suffix(generated) + with_sentence_suffix(generated, "dev")
