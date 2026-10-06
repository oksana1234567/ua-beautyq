"""Бланки для другого людського набору (docs/14_human2_plan.md) і таблиця перевірки ситуацій.

  .venv/bin/python scripts/human2_forms.py <бланк першого набору .docx> <тека для файлів>

- «Ситуації — перевірка.xlsx» — для авторки: ситуація, еталонна дія людською мовою, колонки «ок?» і «коментар»;
- «Напишіть, як сказали б ви — помічниця N.docx» — бланк першого набору з 90 ситуаціями (порядок перемішано).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import docx
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

ROOT = Path(__file__).resolve().parents[1]
NAME = {1: "Оксана", 2: "Марина", 3: "Ірина", None: "усі майстрині"}
SVC = {1: "Жіноча стрижка", 2: "Фарбування", 3: "Манікюр", 4: "Укладка", 5: "Брови"}
DAYS = {"2026-03-16": "пн 16.03", "2026-03-17": "вт 17.03", "2026-03-18": "ср 18.03", "2026-03-19": "чт 19.03", "2026-03-20": "пт 20.03"}
STATUS = {"PENDING": "не підтверджені", "CONFIRMED": "підтверджені", "CANCELLED": "скасовані"}


def _d(x: str) -> str:
    return DAYS[x[:10]] + (f" {x[11:16]}" if len(x) > 10 else "")


def readable(g: dict | None) -> str:
    if not g:
        return "нічого не викликати: це поза можливостями асистента"
    a, t = g["args"], g["tool"]
    if t == "find_free_slots":
        return f"вільні вікна: {NAME[a.get('specialist_id')]}, {_d(a['on_date'])}, тривалість {a['duration_minutes']} хв"
    if t == "detect_conflict":
        return f"перевірити накладку: {NAME[a['specialist_id']]}, {_d(a['start_at'])}–{a['end_at'][11:16]}"
    if t in ("compute_idle", "compute_utilization"):
        what = "простій (години)" if t == "compute_idle" else "завантаження (%)"
        per = _d(a["date_from"]) if a["date_from"] == a["date_to"] else f"{_d(a['date_from'])} – {_d(a['date_to'])}"
        return f"{what}: {NAME[a.get('specialist_id')]}, {per}"
    if t == "list_appointments":
        per = _d(a["date_from"]) if a["date_from"] == a["date_to"] else f"{_d(a['date_from'])} – {_d(a['date_to'])}"
        st = f", лише {STATUS[a['status']]}" if a.get("status") else ""
        return f"показати записи: {NAME[a.get('specialist_id')]}, {per}{st}"
    if t == "get_service_info":
        return f"інформація про послугу «{SVC[a['service_id']]}»"
    if t == "reschedule_appointment":
        return f"перенести запис №{a['appointment_id']} на {_d(a['new_start_at'])}"
    if t == "reschedule_batch":
        side = "пізніше" if a["shift_minutes"] > 0 else "раніше"
        return f"посунути записи №{', '.join(map(str, a['appointment_ids']))} на {abs(a['shift_minutes'])} хв {side}"
    if t == "block_time":
        return f"закрити час: {NAME[a['specialist_id']]}, {_d(a['start_at'])}–{a['end_at'][11:16]}, причина «{a['reason']}»"
    if t == "add_service":
        p = "ціна не названа" if a.get("price") is None else f"{a['price']:g} грн"
        return f"додати послугу «{a['title']}», {a['duration_minutes']} хв, {p}"
    if t == "change_duration":
        return f"змінити тривалість «{SVC[a['service_id']]}» на {a['new_duration_minutes']} хв"
    return json.dumps(g, ensure_ascii=False)


def review(sits: list[dict], out: Path) -> None:
    wb = Workbook(); ws = wb.active; ws.title = "Ситуації"
    ws.append(["№", "ситуація (так її побачать помічниці)", "що має зробити асистент", "ок? (так / ні)", "коментар"])
    for s in sorted(sits, key=lambda s: s["situation_id"]):
        ws.append([s["situation_id"], s["situation"], readable(s["gold_toolcall"]), "", ""])
    for c, w in zip("ABCDE", (7, 70, 60, 14, 40)):
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(out)


def form(template: Path, situations: list[str], out: Path) -> None:
    d = docx.Document(template)
    p = d.paragraphs
    p[0].runs[0].text = "Напишіть, як сказали б ви"
    for r in p[0].runs[1:]:
        r.text = ""
    for par, old, new in ((p[1], "≈ 20 хвилин", "≈ 40 хвилин"), (p[4], "Нижче 40 ситуацій", "Нижче 90 ситуацій")):
        for r in par.runs:
            r.text = r.text.replace(old, new)
        assert new in par.text, (old, par.text)
    table = d.tables[1]
    template_row = table.rows[1]._tr
    for row in list(table.rows)[1:]:
        table._tbl.remove(row._tr)
    for i, text in enumerate(situations, 1):
        tr = copy.deepcopy(template_row)
        table._tbl.append(tr)
        cells = table.rows[-1].cells
        for cell, value in zip(cells, (str(i), text, "")):
            for para in cell.paragraphs[1:]:
                para._p.getparent().remove(para._p)
            par = cell.paragraphs[0]
            for r in par.runs[1:]:
                r._r.getparent().remove(r._r)
            if par.runs:
                par.runs[0].text = value
            else:
                par.add_run(value)
    d.save(out)


def main() -> None:
    template, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    sits = [json.loads(l) for l in (ROOT / "data" / "human2" / "situations.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {s["situation_id"]: s for s in sits}
    review(sits, out / "Ситуації — перевірка.xlsx")
    assign = json.loads((ROOT / "data" / "human2" / "assignment.json").read_text(encoding="utf-8"))
    for a, ids in assign.items():
        form(template, [by_id[i]["situation"] for i in ids], out / f"Напишіть, як сказали б ви — помічниця {int(a) + 1}.docx")
    key = {f"помічниця {int(a) + 1}": ids for a, ids in assign.items()}
    (out / "КЛЮЧ — порядок ситуацій у бланках, не пересилати.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print("готово:", out)


if __name__ == "__main__":
    main()
