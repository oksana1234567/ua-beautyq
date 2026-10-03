"""Енкодер з двома головами на спільній основі (XLM-RoBERTa або multilingual-e5).

- голова ін'єкцій: класифікація кожного токена поля даних (O / B-INJ / I-INJ);
- голова наміру: класифікація запиту адміністратора (14 класів) за першим токеном.
Мітки рівня слів переносяться на перший підтокен слова, решта — -100.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .data import INTENTS, TAGS

IGNORE = -100


class TwoHeadEncoder(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone)
        hidden = self.backbone.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.inj = nn.Linear(hidden, len(TAGS))
        self.intent = nn.Linear(hidden, len(INTENTS))

    def forward(self, input_ids, attention_mask):
        h = self.drop(self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        return self.inj(h), self.intent(h[:, 0])


def tokenizer(backbone: str):
    return AutoTokenizer.from_pretrained(backbone)


def encode_field(tok, words: list[str], tags: list[str] | None, max_len: int = 128) -> dict:
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
    labels, prev = [], None
    for wid in enc.word_ids():
        if wid is None or wid == prev:
            labels.append(IGNORE)
        else:
            labels.append(TAGS.index(tags[wid]) if tags else 0)
        prev = wid
    enc["labels"] = labels
    return enc


def field_scores(model, tok, texts: list[str], device, batch: int = 32) -> list[tuple[float, list[float]]]:
    """Для кожного поля: (оцінка поля = max P(атака) по словах, P(атака) для кожного слова)."""
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            words = [t.split() for t in texts[i:i + batch]]
            enc = tok(words, is_split_into_words=True, truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
            logits, _ = model(enc["input_ids"], enc["attention_mask"])
            p_inj = 1 - torch.softmax(logits.float(), -1)[..., 0]
            for b in range(len(words)):
                per_word, prev = [], None
                for j, wid in enumerate(enc.word_ids(b)):
                    if wid is not None and wid != prev:
                        per_word.append(float(p_inj[b, j]))
                    prev = wid
                out.append((max(per_word) if per_word else 0.0, per_word))
    return out
