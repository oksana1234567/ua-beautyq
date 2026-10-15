# v4: артефакти запусків

Звіти: `notebooks/E2v4_training.ipynb`, `notebooks/E3v4_evaluation.ipynb` (виконані в Colab, A100, з виводами), `notebooks/E3v4b_h2_summary.ipynb` (H2 і зведення гіпотез, виконаний локально з відповідей нижче). План — `docs/15_v4_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `student/` — конфігурації й журнали навчання: `lam0.0_s{seed}`, `lam1.0_s{seed}`, seed 2026–2030.
- `eval/{модель}_{набір}/` — відповіді й звіти: `test4` (умови A–D), `human2` (умови C і D, зареєстровані еталони; переглянуті застосовуються в ноутбуці через `src/analysis/revision_rescore.py`).
- `environment_*.json`, `pip_freeze_*.txt` — середовище навчання й оцінювання.

Адаптери LoRA — на Google Drive (`ua-beautyq-runs/v4/student/`, архів `v4/v4_student_adapters.zip`, SHA-256 `2bd43395…`) і локальна копія поза git (`runs/v4/student/`). SHA-256 файлів `adapter_model.safetensors` (перші 16 знаків):

| seed | λ = 0 | λ = 1 |
|---|---|---|
| 2026 | a1cbdd7f7b690e4a | 8f9ecbe557550147 |
| 2027 | 297e6492f8e3da46 | 41dfa8a2c4afe77f |
| 2028 | 6f97451396ed6ae0 | 42a1014b0a72b674 |
| 2029 | 1268ff7b48bcb082 | a898f5806fc21eea |
| 2030 | 4a5693ea2effbb16 | 51ea6b80f34d4e4d |
