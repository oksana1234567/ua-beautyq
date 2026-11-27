# λ = 0 з розміченими додатковими формулюваннями (E8): артефакти

Звіт: `notebooks/E8_labeled_variants.ipynb` (виконаний у Colab, NVIDIA A100, з виводами; коміт коду 9f67e79). План —
`docs/19_baselines_ablation_plan.md` §4; дані — `data/e8/`; хронологія — `docs/12_experiment_log.md`.

- `eval/lab_s{seed}_test5/` — відповіді й звіти трьох студентів (seed 2026–2028) на test5, умова D (1171 приклад).
- `eval/lab_s{seed}_test4/` — те саме на test4, умови A–D.
- `compare_e8.json` — λ = 1 (v4) проти E8, E8 проти λ = 0 (v4), λ = 1 проти λ = 0: регресія з поправкою на seed і
  Мак-Немар за seed.
- `adapters_sha256.json` — перші 16 знаків SHA-256 адаптерів і архіву. Адаптери — на Google Drive
  (`ua-beautyq-runs/e8/student/`, позначка «НЕ ВИДАЛЯТИ») і локально в `runs/e8/E8_student_adapters.zip` (поза git).
- `environment_e8.json`, `pip_freeze_e8.txt` — середовище.
