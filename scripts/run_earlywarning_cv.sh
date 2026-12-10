#!/usr/bin/env bash
# Operational CV of the sequence early-warning classifiers at the 15 bp depeg threshold
# (protocol of onchain-insights Quantlet 8: event-balanced expanding folds, 48 h embargo, NP alert cutoff per
# fold, declustered events, alert episodes, pooled event recall / false-alert burden / cost-loss value).
# Training target: depeg onset 2-24 h ahead, already-depegged hours censored.
#
#   bash scripts/run_earlywarning_cv.sh                 # all models, full + price-only, one seed
#   SEEDS="1233 7 42" bash scripts/run_earlywarning_cv.sh
#   MODELS="ANGEL" FEATURE_SETS="full" bash scripts/run_earlywarning_cv.sh
#   REMOTE_LOGGING=" " bash scripts/run_earlywarning_cv.sh   # local only, no MLflow
# Runs are tracked on the remote MLflow server of .env (MLflow experiment "ts-classifier").
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY="${PY:-.venv/bin/python}"
ALPHA="${ALPHA:-0.1}"
THRESHOLD="${THRESHOLD:-15}"
EXPERIMENT="${EXPERIMENT:-earlywarning_cv_${THRESHOLD}bps_$(date +%Y-%m-%d)}"
MODELS="${MODELS:-ANGEL TimeXer TiDE iTransformer}"
FEATURE_SETS="${FEATURE_SETS:-full price_only}"
SEEDS="${SEEDS:-1233}"
DATASET_FILE="${DATASET_FILE:-preprocessed_datasets/dataset_alpha_${ALPHA}_full.parquet}"
# Quantlet 8 experiment to pool with (same folds / events), e.g. the Kumo-Tabular ablations; empty to skip.
Q8_EXPERIMENT_DIR="${Q8_EXPERIMENT_DIR:-../onchain-insights/8. Early-Warning Classifier Cross Validation/lightning_logs/kumo_ablation_cv_2026-11-18}"

for SEED in ${SEEDS}; do
  for FS in ${FEATURE_SETS}; do
    echo "=== ${FS}, seed ${SEED} ==="
    "${PY}" cv_earlywarning.py \
      --alpha "${ALPHA}" --target_threshold "${THRESHOLD}" --dataset_file "${DATASET_FILE}" \
      --experiment_name "${EXPERIMENT}" --run_name "${FS}_seed${SEED}" \
      --feature_set "${FS}" --random_state "${SEED}" --model_names ${MODELS} \
      --min_lead_hours 2 --max_lead_hours 24 \
      --seq_len 168 --n_epochs 50 --patience 8 --batch_size 256 --learning_rate 1e-4 \
      --validation_metric auprc --scaler robust --clip 20 \
      ${REMOTE_LOGGING:---remote_logging --mlflow_experiment ts-classifier}
  done
done

# Untrained reference scores (current |depeg_bps| and its 24 h max) through the same CV / alert pipeline.
if [[ -n "${BASELINES:-naive_abs_depeg naive_max_abs_depeg_24h}" ]]; then
  "${PY}" cv_earlywarning.py \
    --alpha "${ALPHA}" --target_threshold "${THRESHOLD}" --dataset_file "${DATASET_FILE}" \
    --experiment_name "${EXPERIMENT}" --run_name "baseline" --feature_set price_only \
    --model_names ${BASELINES:-naive_abs_depeg naive_max_abs_depeg_24h} --min_lead_hours 2 --max_lead_hours 24 \
    ${REMOTE_LOGGING:---remote_logging --mlflow_experiment ts-classifier}
fi

"${PY}" cv_earlywarning_report.py --experiment_name "${EXPERIMENT}"
if [[ -n "${Q8_EXPERIMENT_DIR}" && -d "${Q8_EXPERIMENT_DIR}" ]]; then
  "${PY}" cv_earlywarning_report.py --experiment_name "${EXPERIMENT}" \
    --include_experiment_dir "${Q8_EXPERIMENT_DIR}" \
    --output_dir "lightning_logs/${EXPERIMENT}/report_with_quantlet8"
fi
