# Студенти E8 на другому наборі реальних запитів: артефакти

Звіт: `notebooks/E8h_human2.ipynb` (виконаний у Colab, NVIDIA L4, з виводами; коміт коду 6c26c80). План —
`docs/19_baselines_ablation_plan.md` §4б; хронологія — `docs/12_experiment_log.md`.

- `eval/lab_s{seed}_human2/` — відповіді й звіти трьох студентів E8 (seed 2026–2028), умови C і D.
- `eval_revised/` — відповіді студентів E8 і студентів v4 (λ = 0, λ = 1; ті самі seed), перераховані проти
  переглянутих еталонів (`src/dataset/label_revision.py`).
- `compare_e8h.json` — E8 проти λ = 0 і проти λ = 1 в умовах D і C: регресія з поправкою на seed (кластер — ситуація)
  і Мак-Немар за seed.
- `environment_e8h.json`, `pip_freeze_e8h.txt` — середовище.

Журнал запуску (`E8h.log`) і архів коду (`ua-beautyq-code-e8h.tar.gz`) — на Google Drive (`ua-beautyq-runs/`).
