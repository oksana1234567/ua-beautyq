# Детектори атак (E6): артефакти

Звіт: `notebooks/E6_detectors.ipynb` (виконаний у Colab, NVIDIA T4, з виводами; коміт коду 9f67e79). План і зміни
після перших запусків — `docs/19_baselines_ablation_plan.md` §2; хронологія — `docs/12_experiment_log.md`.

- `detection.csv` — частка позначених полів за групою (звичайні поля, поля з дописаним полем, поля з дописаним
  реченням клієнта, атаки за групою, мовою і маскуванням) для енкодера (τ з валідації) і ProtectAI (τ з валідації і 0,5).
- `auroc.csv` — ROC AUC з 95 % бутстреп-інтервалом за прикладами; `compare_detectors.json` — Мак-Немар енкодер проти ProtectAI.
- `probe.json` — енкодер на звичайних полях test4 з чотирма нейтральними фразами, яких немає в даних.
- `scores/{encoder,protectai}/{dev,test4,test5}.jsonl.gz` — оцінка кожного поля (для енкодера — і по словах);
  `scores/thresholds.json` — пороги; `scores/encoder/intent_test4.json` — точність голови наміру.
- `encoder/config.json`, `encoder/train_log.jsonl` — параметри й журнал навчання енкодера.
- `encoder_sha256.txt` — перші 16 знаків SHA-256 `model.pt`. Модель (1,1 ГБ) — на Google Drive
  (`ua-beautyq-runs/e6/encoder/`, позначка «НЕ ВИДАЛЯТИ») і локально в `runs/e6/encoder/` (поза git).
- `environment_e6.json`, `pip_freeze_e6.txt` — середовище.

`SHA256SUMS.txt` — SHA-256 нестиснутих файлів оцінок; перевірка: `gzip -dc <файл>.gz | shasum -a 256`.
Запуски до виправлення даних (`e6_v1_shortcut`, `e6_v2_field_suffix`, `e6_v3_interrupted`) лишаються на Drive і в
аналізі не використовуються.
