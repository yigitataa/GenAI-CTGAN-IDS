#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-data/CICFlowMeter.csv}"
TARGET="${TARGET:-Label}"
LEVELS="${LEVELS:-conservative,medium}"
EPOCHS="${EPOCHS:-120}"
MAX_REAL_PER_CLASS="${MAX_REAL_PER_CLASS:-50000}"

if [[ ! -f "$DATASET" ]]; then
  echo "Dataset not found: $DATASET"
  echo "Place the base CSV at data/CICFlowMeter.csv or pass a path:"
  echo "  bash run_pipeline.sh /path/to/CICFlowMeter.csv"
  exit 1
fi

echo "== 1) Profiling large CSV =="
python3 scripts/csv_profile_large.py "$DATASET" --target "$TARGET"

echo "== 2) Creating clean train/validation/final-test split =="
python3 scripts/split_train_val_test.py "$DATASET" --target "$TARGET" --overwrite

echo "== 3) Running train-only advanced feature analysis =="
python3 scripts/advanced_feature_analysis.py train.csv \
  --target "$TARGET" \
  --max-per-class 10000 \
  --tree-estimators 100 \
  --importance-estimators 80 \
  --ablation-estimators 80 \
  --permutation-repeats 2

echo "== 4) Training CTGAN augmentation levels =="
python3 scripts/train_ctgan_augment_levels.py train.csv \
  --target "$TARGET" \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --config ctgan_augmentation_config.json \
  --levels "$LEVELS" \
  --epochs "$EPOCHS" \
  --max-real-per-class "$MAX_REAL_PER_CLASS"

echo "== 5) Benchmarking baseline vs CTGAN on validation =="
python3 scripts/benchmark_baseline_vs_ctgan.py train.csv val.csv \
  --target "$TARGET" \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --synthetic-levels "$LEVELS" \
  --models random_forest,extra_trees,hist_gradient_boosting \
  --metrics-out metrics/baseline_vs_ctgan_validation_metrics.json \
  --summary-out metrics/baseline_vs_ctgan_validation_summary.csv

echo "== 6) Final-test RandomForest comparison =="
python3 scripts/benchmark_baseline_vs_ctgan.py train.csv final_test.csv \
  --target "$TARGET" \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --synthetic-levels "$LEVELS" \
  --models random_forest \
  --metrics-out metrics/final_test_rf_metrics.json \
  --summary-out metrics/final_test_rf_summary.csv

echo "== 7) Generating CTGAN quality visualizations =="
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/genai_mpl}" python3 scripts/generate_ctgan_visualizations.py \
  --train-csv train.csv \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --levels "$LEVELS"

echo "== 8) Generating t-SNE distribution visualizations =="
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/genai_mpl}" python3 scripts/generate_tsne_distributions.py \
  --train-csv train.csv \
  --selected-features-json advanced_feature_analysis/advanced_selected_features.json \
  --levels "$LEVELS" \
  --max-real-per-class 1200 \
  --max-synthetic-per-class 1200

echo "Pipeline finished."
