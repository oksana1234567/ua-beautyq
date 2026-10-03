#!/usr/bin/env bash
# Е2 у Colab: оцінювання базової моделі, навчання студента для кожного λ і оцінювання на dev.
# Перезапуск безпечний: готові етапи пропускаються, навчання продовжується з проміжного збереження.
set -u
R=${R:-/content/drive/MyDrive/ua-beautyq-runs}
mkdir -p "$R"
cat COMMIT > "$R/commit.txt" 2>/dev/null
pip freeze > "$R/pip_freeze.txt"
nvidia-smi > "$R/gpu.txt"
[ -f "$R/eval/base_dev/report.json" ] || python -u scripts/student_eval.py --split dev --out "$R/eval/base_dev"
for L in ${LAMBDAS:-0.0 0.3 1.0 0.1}; do
  O="$R/student/lam$L"
  [ -f "$O/adapter/adapter_config.json" ] || python -u scripts/student_train.py --lam "$L" --epochs 1 --out "$O"
  [ -f "$R/eval/lam${L}_dev/report.json" ] || python -u scripts/student_eval.py --split dev --adapter "$O/adapter" --out "$R/eval/lam${L}_dev"
done
echo E2_DONE
