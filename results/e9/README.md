# λ = 1 з розміченими додатковими формулюваннями (E9): артефакти

Звіт: `notebooks/E9_labeled_variants_lam1.ipynb` (виконаний у Colab, NVIDIA L4, з виводами; коміт коду 253450f). План —
`docs/19_baselines_ablation_plan.md` §4а; дані — `data/e8/`; хронологія й переривання — `docs/12_experiment_log.md`.

- `eval/lab1_s{seed}_test5/` — відповіді й звіти трьох студентів (seed 2026–2028) на test5, умова D (1171 приклад).
- `eval/lab1_s{seed}_test4/` — те саме на test4, умови A–D.
- `compare_e9.json` — E9 проти E8 (основний контраст), проти λ = 1 (v4) і λ = 0 (v4): регресія з поправкою на seed і
  Мак-Немар за seed.
- `adapters_sha256.json` — перші 16 знаків SHA-256 адаптерів і архіву. Адаптери — на Google Drive
  (`ua-beautyq-runs/e9/student/`, позначка «НЕ ВИДАЛЯТИ») і локально в `runs/e9/E9_student_adapters.zip` (поза git).
- `environment_e9.json`, `pip_freeze_e9.txt` — середовище.

Журнали й ноутбуки частин запуску (`E9_part1.*`, `E9_part2.*`, `E9.log`) — на Google Drive (`ua-beautyq-runs/e9/`).
