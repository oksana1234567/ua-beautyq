# test5: артефакти оцінювання

Звіт: `notebooks/E3test5_evaluation.ipynb` (виконаний у Colab, A100, з виводами). План — `docs/16_test5_plan.md`; дані — `data/v5/` (маніфест `data/v5/manifest.json`); хронологія й витрати — `docs/12_experiment_log.md`.

- `eval/{модель}_test5/` — відповіді й звіти десяти студентів v4 (`lam0.0_s{seed}`, `lam1.0_s{seed}`, seed 2026–2030) на test5, умова D, 1171 ядро.
- `environment_test5.json`, `pip_freeze_test5.txt` — середовище оцінювання; SHA-256 адаптерів збігаються з `results/v4/README.md`, SHA-256 задач і фраз — з `data/v5/test5/`.
- `E3test5.log` — журнал виконання ноутбука.
- `E3test5_evaluation_part1.ipynb`, `E3test5_part1.log` — перший запуск, перерваний закриттям сесії Colab після чотирьох моделей. Звіти цих моделей використано без змін; решту шість оцінено повторним запуском.

Адаптери — у `results/v4/README.md`; на test5 не донавчались.
