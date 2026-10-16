"""Приймання заповнених бланків другого людського набору (docs/14_human2_plan.md, §3–4).

  .venv/bin/python scripts/human2_ingest.py <тека з бланками «Помічниця N — заповнено.docx»> <таблиця ручної перевірки .xlsx>

- data/human2/elicitation_raw.tsv — репліки: ситуація, помічниця, текст ситуації, репліка;
- data/human2/elicitation_bonus.tsv — бонусні фрази з поясненнями (в оцінюванні не беруть участі);
- таблиця для ручної перевірки авторкою роботи: репліка, еталонна дія, збіг із навчальною фразою, колонки «означає те саме?» і «коментар».

Номер рядка в бланку N відповідає позиції в data/human2/assignment.json; текст ситуації звіряється з бланком.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import docx
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human2_forms import readable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset.human2_heldout import _norm, train_utterances  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "human2"
def read_forms(folder: Path) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str]]]:
    sits = {json.loads(l)["situation_id"]: json.loads(l) for l in (OUT / "situations.jsonl").read_text(encoding="utf-8").splitlines()}
    assign = json.loads((OUT / "assignment.json").read_text(encoding="utf-8"))
    rows, bonus = [], []
    for a, ids in sorted(assign.items(), key=lambda x: int(x[0])):
        n = int(a) + 1
        annotator = f"P{n}"
        d = docx.Document(folder / f"Помічниця {n} — заповнено.docx")
        table = d.tables[1].rows[1:]
        if len(table) != len(ids):
            raise SystemExit(f"помічниця {n}: {len(table)} рядків, очікується {len(ids)}")
        for row, sid in zip(table, ids):
            num, situation, phrase = (c.text.strip() for c in row.cells)
            if situation != sits[sid]["situation"]:
                raise SystemExit(f"помічниця {n}, рядок {num}: ситуація не збігається з {sid}")
            rows.append((sid, annotator, situation, " ".join(phrase.split())))
        for row in d.tables[2].rows[1:]:
            phrase, meaning = (c.text.strip() for c in row.cells)
            if phrase:
                bonus.append((annotator, phrase, meaning))
    return sorted(rows), bonus


def write_tsv(rows: list[tuple[str, ...]], header: str, path: Path) -> None:
    path.write_text(header + "\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


def review(rows: list[tuple[str, str, str, str]], out: Path) -> None:
    sits = {json.loads(l)["situation_id"]: json.loads(l) for l in (OUT / "situations.jsonl").read_text(encoding="utf-8").splitlines()}
    seen = train_utterances()
    wb = Workbook(); ws = wb.active; ws.title = "Репліки"
    ws.append(["№", "ситуація", "репліка помічниці", "що має зробити асистент", "збіг з навчальною фразою",
               "означає те саме? (так / ні)", "коментар"])
    for i, (sid, annotator, situation, phrase) in enumerate(rows, 1):
        ws.append([f"{sid}_{annotator}", situation, phrase, readable(sits[sid]["gold_toolcall"]),
                   "так" if _norm(phrase) in seen else "", "", ""])
    for c, w in zip("ABCDEFG", (11, 50, 50, 50, 12, 14, 40)):
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(out)


def main() -> None:
    folder, review_path = Path(sys.argv[1]), Path(sys.argv[2])
    rows, bonus = read_forms(folder)
    write_tsv(rows, "# situation_id\tannotator\tsituation\tphrase", OUT / "elicitation_raw.tsv")
    write_tsv(bonus, "# annotator\tphrase\tmeaning\n# походження не підтверджено (бланки зібрано через месенджери); в оцінюванні не використовуються",
              OUT / "elicitation_bonus.tsv")
    review(rows, review_path)
    print(f"репліки: {len(rows)}, бонусні фрази: {len(bonus)}")


if __name__ == "__main__":
    main()
