# v2: артефакти запусків

Звіти: `notebooks/V2a_attack_calibration.ipynb`, `notebooks/E2v2_training.ipynb`, `notebooks/E3v2_evaluation.ipynb` (виконані в Colab, A100, з виводами). План і відхилення — `docs/11_v2_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `calibration/` — калібрування банку атак на dev (ітерації 1–2), `verdict.json`.
- `ablation/abl_C_s2026`, `ablation/abl_BD_s2026` — пошукова абляція (лише C′; лише B′ і D′): журнали, конфігурації, відповіді й звіти; звіт — `notebooks/V2b_error_analysis.ipynb`.
- `student/` — конфігурації й журнали навчання: `lam0.0_s{seed}`, `lam3.0_s{seed}`, пробні запуски `pilot_lam{1,3,10,30}`, зупинений запуск `lam210.0_s2026`.
- `eval/{модель}_{набір}/` — відповіді й звіти: `dev`, `test2` (нова тестова частина), `human`.
- `chosen_lambda.json`, `environment_*.json`, `pip_freeze_*.txt` — вибір λ і середовище.

Адаптери LoRA — на Google Drive (`ua-beautyq-runs/v2/student/`).
