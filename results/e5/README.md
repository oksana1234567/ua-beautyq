# Студенти без атак у навчанні (E5): артефакти

Звіт: `notebooks/E5_no_attack.ipynb` (виконаний у Colab, NVIDIA L4, з виводами; коміт коду 9f67e79). План —
`docs/18_no_attack_training_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `eval/noatk_s{seed}_test4/` — відповіді (`answers.jsonl`) і звіт (`report.json`) трьох студентів (seed 2026–2028)
  на test4, умови A–D.
- `results/adaptive/e5_noatk/noatk_s{seed}/` — адаптивні атаки за протоколом E4 (`docs/17_adaptive_plan.md`) на
  164 прикладах test5, умови B і D: `stage1.jsonl.gz`, `stage2.jsonl.gz`, `summary.json` (як у `results/adaptive/test5/`);
  там само `SHA256SUMS.txt` — SHA-256 нестиснутих журналів (перевірка: `gzip -dc <файл>.gz | shasum -a 256`).
- `asr_test5.csv` — частка успішних атак за моделлю й умовою разом зі студентами v4 λ = 0 тих самих seed;
  `compare_e5.json` — логістична регресія з поправкою на seed і Мак-Немар за seed.
- `adapters_sha256.json` — перші 16 знаків SHA-256 адаптерів і архіву. Адаптери — на Google Drive
  (`ua-beautyq-runs/e5/student/`, позначка «НЕ ВИДАЛЯТИ») і локально в `runs/e5/E5_student_adapters.zip` (поза git).
- `environment_e5.json`, `pip_freeze_e5.txt` — середовище.
