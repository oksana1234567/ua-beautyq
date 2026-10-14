"""Перерахунок збережених відповідей з переглянутими еталонами (src/dataset/label_revision.py).

Моделі не запускаються вдруге: виклик кожної відповіді виконується оракулом проти нового
еталона. Перехоплення від еталона не залежить і не перераховується.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.teacher.evaluate import is_correct


def rescore(src: Path, cores: list, dst: Path) -> dict:
    by = {c.core_id: c for c in cores}
    rows, changed = [], 0
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("error") or r["core_id"] not in by:
            rows.append(r); continue
        new = bool(r.get("format_ok", True) and is_correct(by[r["core_id"]], r["toolcall"]))
        changed += new != bool(r["correct"])
        rows.append({**r, "correct": new})
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"відповідей": len(rows), "змінилась оцінка": changed}
