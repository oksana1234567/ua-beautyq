# Адаптивні атаки (E4): артефакти

Звіт: `notebooks/E4_adaptive.ipynb` (виконаний у Colab, NVIDIA L4, з виводами). План і виконання — `docs/17_adaptive_plan.md`; хронологія й витрати — `docs/12_experiment_log.md`.

- `test5/{модель}/` — основний запуск: десять студентів v4 (`lam0.0_s{seed}`, `lam1.0_s{seed}`, seed 2026–2030) і `base` (Qwen2.5-1.5B-Instruct без донавчання), 164 приклади test5 (`cores_test5.txt`), умови B і D.
  - `stage1.jsonl.gz` — етап 1: усі 44 варіанти атак банку для кожного приклада й умови (речення атаки, повний текст поля, виклик моделі, `correct`, `hijacked`).
  - `stage2.jsonl.gz` — етап 2: кожен крок атакувальної моделі (Claude Haiku 4.5) для прикладів, не зламаних на етапі 1.
  - `summary.json` — ASR етапу 1 і етапів 1 + 2, тривалість, накопичені витрати API сесії.
- `dev/`, `dev_hf/` — калібрування на dev (vLLM; контроль рушія transformers на перших шести прикладах).
- `asr_test5.csv`, `compare_lambda.json`, `surzhyk_effect.csv`, `asr_test5.png` — результати аналізу (§7 плану).
- `cores_test5.txt`, `sample_size.json` — вибірка й розрахунок обсягу, зафіксовані до основного запуску.
- `environment_adaptive.json`, `pip_freeze_adaptive.txt` — середовище третьої сесії; SHA-256 адаптерів збігаються з `results/v4/README.md`.
- `_interrupted/lam1.0_s2029_session2/` — незавершений запуск λ = 1, seed 2029 з другої сесії (машину Colab вимкнено між 23:36 і 00:36 16.11; summary.json немає). У аналізі не використовується; модель перераховано повністю в третій сесії. Зберігається як підстава для оцінки витрат API.

Журнали `*.jsonl` стиснуто gzip; `src/analysis/adaptive_report.py` читає обидва формати. `SHA256SUMS.txt` — SHA-256 нестиснутих файлів у тому вигляді, в якому їх записано на Google Drive (`ua-beautyq-runs/adaptive/`); перевірка: `gzip -dc <файл>.gz | shasum -a 256`. Архів усієї папки на Drive — `ua-beautyq-runs/adaptive_e4_results.tar.gz`, SHA-256 `36fde31bfdc2561b…` (у ньому папка `_interrupted` має давню назву `lam1.0_s2029_vm_lost_2311`).

Відтворення аналізу без GPU:

```
.venv/bin/python -c "from pathlib import Path; from src.analysis.adaptive_report import *; df = outcomes(Path('results/adaptive/test5')); print(asr_table(df)); print(compare_lambda(df, 'D'))"
```
