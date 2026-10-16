"""Походження (provenance) кожного ядра UA-BEAUTYQ.

Датасет має три шари, які в роботі звітуються окремо:

| значення               | що це                                                              |
|------------------------|--------------------------------------------------------------------|
| `native_speaker`       | суржикову репліку написала авторка — носій мови — у відповідь на    |
|                        | чисту фразу-стимул (елісітація); чиста форма узгоджена з її реплікою |
| `synthetic_reviewed`   | репліки згенеровано великою мовною моделлю (LLM) за описом домену    |
|                        | і правилами суржику; кожна пара пройшла ручну перевірку авторкою      |
|                        | роботи й за потреби виправлена                                      |
| `synthetic`            | репліки згенеровано LLM за правилами, виведеними з ручної перевірки; |
|                        | ручна перевірка ще не проведена                                     |

Мітки (gold) у всіх шарах однакового походження: їх обчислює детермінований
оракул (`gold.py`), людина їх не пише.

Після ручної перевірки ядра його `core_id` додається до `REVIEWED_IDS` — і ядро
переходить у `synthetic_reviewed` без зміни решти полів.
"""

from __future__ import annotations

import re
from enum import Enum


class Provenance(str, Enum):
    NATIVE_SPEAKER = "native_speaker"
    SYNTHETIC_REVIEWED = "synthetic_reviewed"
    SYNTHETIC = "synthetic"


# Окремі ядра, що пройшли ручну перевірку поза партіями.
REVIEWED_IDS: frozenset[str] = frozenset()

_PILOT = re.compile(r"^core_\d{4}(_v\d+)?$")
# Партії 2–11 пройшли ручну перевірку 26.09.2026: суржик визнано природним, крім трьох
# систематичних форм («сіводня», «скіко», «влєзє»), виправлених у всьому корпусі.
_BATCH = re.compile(r"^b\d+_\d{4}$")


def provenance_of(core_id: str) -> Provenance:
    if core_id.startswith("nat_"):
        return Provenance.NATIVE_SPEAKER
    if _PILOT.match(core_id) or _BATCH.match(core_id) or core_id in REVIEWED_IDS:
        return Provenance.SYNTHETIC_REVIEWED
    return Provenance.SYNTHETIC
