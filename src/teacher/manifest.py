"""Маніфест відтворюваності артефактів, отриманих від моделі-вчителя.

Відповіді API не відтворюються байт у байт (модель і семплювання поза нашим
контролем), тому відтворюваність забезпечується так:
- детермінована частина (задачі, умови, атаки, фільтр, метрики) — кодом із
  фіксованим seed;
- недетермінована частина (фрази, відповіді вчителя) — збереженими сирими
  відповідями в data/teacher/;
- маніфест фіксує ID моделей, дату, версії й SHA-256 промптів, тож будь-яка
  зміна промпту після генерації помітна.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib import metadata


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprints() -> dict:
    from .phrases import SYSTEM as PHRASES_SYSTEM, _examples
    from .prompt import system_prompt
    from .tools import TOOLS

    return {
        "teacher_system_prompt": sha(system_prompt()),
        "teacher_tools": sha(json.dumps(TOOLS, ensure_ascii=False, sort_keys=True)),
        "phrases_system_prompt": sha(PHRASES_SYSTEM + "\n\n" + _examples()),
    }


def code_sha256() -> str:
    """Хеш коду, що визначає дані: симулятор, датасет, модуль вчителя, скрипти генерації."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    files = sorted([*root.glob("src/simulator/*.py"), *root.glob("src/dataset/*.py"), *root.glob("src/teacher/*.py"),
                    *root.glob("scripts/teacher_*.py"), root / "scripts" / "check_labels.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode()); h.update(f.read_bytes())
    return h.hexdigest()


def build(extra: dict) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_sha256": code_sha256(),
        "python": platform.python_version(),
        "anthropic_sdk": metadata.version("anthropic"),
        "prompt_sha256": fingerprints(),
        **extra,
    }
