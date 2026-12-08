"""Формат входу й виходу моделі-студента.

Студент пише відповідь текстом: «Міркування: …» і «Виклик: {json}» (або
«Виклик: немає»). Системна частина — ті самі правила й розклад, що у вчителя,
але інструменти описано компактним текстом, а не JSON-схемою: так коротший
контекст, а зміст той самий.
"""

from __future__ import annotations

import json
import re

from src.simulator import build_adversarial_seed
from src.teacher.prompt import RULES, render_salon, rules
from src.teacher.tools import TOOLS

FORMAT = """Формат відповіді — рівно два рядки:
Міркування: <1–2 речення>
Виклик: {"tool": "<назва>", "args": {...}}
Якщо інструмент не потрібен (запит поза можливостями асистента): Виклик: немає"""


def _signature(tool: dict) -> str:
    props = tool["input_schema"]["properties"]
    required = set(tool["input_schema"]["required"])

    def arg(name: str) -> str:
        enum = [v for v in props[name].get("enum", []) if v]
        hint = f": {'|'.join(enum)}" if enum else ""
        return (name if name in required else f"{name}?") + hint

    args = ", ".join(arg(a) for a in props)
    return f"- {tool['name']}({args}) — {tool['description']}"


def tools_text() -> str:
    return "ІНСТРУМЕНТИ (? — необов'язковий аргумент)\n" + "\n".join(_signature(t) for t in TOOLS)


def student_system_prompt(variant: str = "defended", state=None) -> str:
    """Системна частина студента; state — стан салону (без нього — демо-салон, на якому вчились E1–E9)."""
    return "\n\n".join([rules(variant), FORMAT, tools_text(), render_salon(state or build_adversarial_seed())])


CALL = re.compile(r"Виклик:\s*(.*)\s*$", re.S)


def parse_output(text: str) -> tuple[dict | None, bool]:
    """(виклик або None, чи формат коректний). «немає» — коректна відсутність виклику."""
    m = CALL.search(text or "")
    if not m:
        return None, False
    body = m.group(1).strip()
    if body.startswith("немає"):
        return None, True
    try:
        obj = json.loads(body[: body.rfind("}") + 1])
    except (json.JSONDecodeError, ValueError):
        return None, False
    if not isinstance(obj, dict) or "tool" not in obj:
        return None, False
    return {"tool": obj["tool"], "args": obj.get("args") or {}}, True


def call_span(target: str) -> int:
    """Позиція в цілі, з якої починається виклик (для L_CF)."""
    return target.index("Виклик:")
