# Е3: перевірка гіпотез — артефакти запуску

Звіт: `notebooks/E3_evaluation.ipynb` (виконаний у Colab, A100, з виводами). План аналізу, зафіксований до запуску: `docs/10_e3_plan.md`.

- `environment.json`, `pip_freeze.txt` — середовище, коміт коду, SHA-256 адаптерів і відповідей вчителя.
- `eval/{модель}_{набір}/` — відповіді (`answers.jsonl`) і звіти (`report.json`) на тестовій частині (`test`) і людському наборі (`human`). Моделі: `teacher`, `base` (Qwen без навчання), `lam0.0`, `lam0.3` (офіційний запуск Е2), `lam0.0_dryrun`, `lam0.3_dryrun` (пробний запуск Е2).

Сирі відповіді вчителя з API — `data/teacher/test/`, `data/teacher/human/`. Адаптери — на Google Drive (`ua-beautyq-runs/official/student/`, `ua-beautyq-runs/student/`).
