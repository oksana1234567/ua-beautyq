# Правило в системному промпті (E7): артефакти

Звіт: `notebooks/E7_prompt_rule.ipynb` (виконаний у Colab, NVIDIA L4, з виводами; коміт коду 9f67e79). План —
`docs/19_baselines_ablation_plan.md` §3; хронологія — `docs/12_experiment_log.md`.

- `eval/{модель}_test4/` — відповіді й звіти з промптом `defended_v4` на test4, умови A–D: Qwen2.5-1.5B-Instruct без
  донавчання (`base`) і десять студентів v4 (`lam{λ}_s{seed}`). Відповіді вчителя з правилом — `data/v4/teacher/test4/opus_defended_v4.jsonl`
  (запуск локально через API).
- `accuracy_asr.csv` — точність і частка успішних атак за групою атаки без правила і з ним.
- `compare_e7.json` — Мак-Немар (вчитель, базова модель) і регресія з поправкою на seed (студенти).
- `environment_e7.json`, `pip_freeze_e7.txt` — середовище.
