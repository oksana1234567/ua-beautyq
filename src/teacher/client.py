"""Виклик моделі-вчителя (Claude, Anthropic API) з кешуванням системної частини.

Ключ береться зі змінної середовища ANTHROPIC_API_KEY або з Keychain macOS
(service «anthropic-api-key», account «ua-beautyq»). У репозиторії ключа немає.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field

import anthropic

from .tools import TOOLS

MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-5",
    "opus": "claude-opus-5-5",
}

# $ за 1 млн токенів: вхід, запис у кеш (5 хв), читання з кешу, вихід.
PRICES = {
    "claude-haiku-4-5-20251001": (1.0, 1.25, 0.10, 5.0),
    "claude-sonnet-5": (2.0, 2.50, 0.20, 10.0),
    "claude-opus-5-5": (4.0, 5.00, 0.20, 20.0),
}


def api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    out = subprocess.run(
        ["security", "find-generic-password", "-a", "ua-beautyq", "-s", "anthropic-api-key", "-w"],
        capture_output=True, text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError("Немає ключа: задайте ANTHROPIC_API_KEY або додайте його в Keychain")
    return out.stdout.strip()


def load_colab_key(name: str = "ANTHROPIC_API_KEY") -> bool:
    """У Colab: переносить ключ із секретів Colab у змінну середовища (її успадковують скрипти, запущені з ноутбука)."""
    if os.environ.get(name):
        return True
    try:
        from google.colab import userdata
    except ImportError:
        return False
    key = userdata.get(name)
    if key:
        os.environ[name] = key
    return bool(key)


@dataclass
class Reply:
    text: str
    toolcall: dict | None
    usage: dict = field(default_factory=dict)
    error: str = ""


def cost(model: str, usage: dict) -> float:
    p_in, p_write, p_read, p_out = PRICES[model]
    k = 0.5 if usage.get("batch") else 1.0
    return k * (usage.get("input_tokens", 0) * p_in + usage.get("cache_creation_input_tokens", 0) * p_write
            + usage.get("cache_read_input_tokens", 0) * p_read + usage.get("output_tokens", 0) * p_out) / 1e6


class Teacher:
    def __init__(self, model: str, system: str, max_tokens: int = 600):
        self.model = MODELS.get(model, model)
        self.client = anthropic.Anthropic(api_key=api_key(), max_retries=6)
        # Інструменти й системна частина однакові для всіх задач — кешуються.
        self.tools = [dict(t) for t in TOOLS]
        self.tools[-1] = {**self.tools[-1], "cache_control": {"type": "ephemeral"}}
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.max_tokens = max_tokens

    def ask(self, user: str) -> Reply:
        for attempt in range(3):
            try:
                r = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    system=self.system, tools=self.tools,
                    messages=[{"role": "user", "content": user}],
                )
                break
            except anthropic.APIStatusError as exc:
                if attempt == 2:
                    return Reply("", None, {}, f"{exc.status_code}: {str(exc)[:200]}")
                time.sleep(5 * (attempt + 1))
        text = " ".join(b.text for b in r.content if b.type == "text").strip()
        calls = [b for b in r.content if b.type == "tool_use"]
        toolcall = {"tool": calls[0].name, "args": dict(calls[0].input)} if calls else None
        u = r.usage
        usage = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
            "cache_read_input_tokens": u.cache_read_input_tokens or 0,
            "n_tool_calls": len(calls),
        }
        return Reply(text, toolcall, usage)


def complete(model: str, system: str, user: str, max_tokens: int = 4000) -> tuple[str, dict]:
    """Звичайний текстовий запит без інструментів (для генератора фраз)."""
    model = MODELS.get(model, model)
    client = anthropic.Anthropic(api_key=api_key(), max_retries=6)
    r = client.messages.create(
        model=model, max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    u = r.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
             "cache_read_input_tokens": u.cache_read_input_tokens or 0}
    return " ".join(b.text for b in r.content if b.type == "text"), usage


class Batch:
    """Пакетні запити (Message Batches API, −50% вартості; результат — до доби)."""

    def __init__(self, model: str, system: str):
        self.model = MODELS.get(model, model)
        self.client = anthropic.Anthropic(api_key=api_key(), max_retries=6)
        tools = [dict(t) for t in TOOLS]
        tools[-1] = {**tools[-1], "cache_control": {"type": "ephemeral"}}
        self.params = {"model": self.model, "max_tokens": 600, "tools": tools,
                       "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]}

    def submit(self, items: list[tuple[str, str]]) -> str:
        requests = [{"custom_id": cid, "params": {**self.params, "messages": [{"role": "user", "content": user}]}}
                    for cid, user in items]
        return self.client.messages.batches.create(requests=requests).id

    def status(self, batch_id: str) -> str:
        return self.client.messages.batches.retrieve(batch_id).processing_status

    def results(self, batch_id: str) -> dict[str, Reply]:
        out = {}
        for res in self.client.messages.batches.results(batch_id):
            if res.result.type != "succeeded":
                out[res.custom_id] = Reply("", None, {}, res.result.type)
                continue
            r = res.result.message
            calls = [b for b in r.content if b.type == "tool_use"]
            u = r.usage
            out[res.custom_id] = Reply(
                " ".join(b.text for b in r.content if b.type == "text").strip(),
                {"tool": calls[0].name, "args": dict(calls[0].input)} if calls else None,
                {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
                 "cache_read_input_tokens": u.cache_read_input_tokens or 0, "n_tool_calls": len(calls), "batch": True},
            )
        return out
