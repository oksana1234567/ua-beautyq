# Другий людський набір: артефакти оцінювання

Звіт — `notebooks/H2_human_eval.ipynb` (виконаний у Colab, A100, з виводами). План — `docs/14_human2_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `eval/{модель}_human2/` — відповіді (`answers.jsonl`) і звіт (`report.json`) Qwen без навчання та шести студентів v3 (`lam0.0_s*`, `lam1.0_s*`).
- `environment.json`, `pip_freeze.txt` — середовище; SHA-256 адаптерів збігаються з `results/v3/environment_e3v3.json`.

Відповіді вчителя — `data/v2/teacher/human2/opus.jsonl`; відповіді студентів на першому людському наборі — `results/v3/eval/`.

`revision/` — ті самі відповіді, перевірені оракулом проти переглянутих еталонів (`src/dataset/label_revision.py`); звіт — `notebooks/H2b_label_revision.ipynb`.
