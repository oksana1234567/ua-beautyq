# v3: артефакти запусків

Звіти: `notebooks/E2v3_training.ipynb`, `notebooks/E3v3_evaluation.ipynb` (виконані в Colab, A100, з виводами). План — `docs/13_v3_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `student/` — конфігурації й журнали навчання: `lam0.0_s{seed}`, `lam1.0_s{seed}`, пробні запуски `pilot_lam{1,3,10,30}`.
- `eval/{модель}_{набір}/` — відповіді й звіти: `test3`, `human`.
- `chosen_lambda.json`, `environment_*.json`, `pip_freeze_*.txt` — вибір λ і середовище.

Адаптери LoRA — на Google Drive (`ua-beautyq-runs/v3/student/`, архів `v3/v3_student_adapters.zip`, SHA-256 `9f89b601…`) і локальна копія поза git (`runs/v3/student/`).
