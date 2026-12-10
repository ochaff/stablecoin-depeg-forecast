#!/usr/bin/env bash
# Global early-warning pool at 15 bp: tabular models (trees, Kumo-Tabular, TabICL-v2), sequence models (ANGEL,
# TimeXer, TiDE, iTransformer) and naive baselines, all with the same 2-24 h onset target (already-depegged hours
# censored), the same Quantlet 8 folds / NP alert policy, tracked in MLflow "ts-classifier" with tag pool=<POOL>.
#
#   bash scripts/run_earlywarning_pool.sh
#   STAGES="tabular" bash scripts/run_earlywarning_pool.sh       # subset of: tabular ablation sequence baseline
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

PY="${PY:-/home/jovyan/.conda/envs/GPU/bin/python}"          # env with torch, lightning, trees and sdm
ALPHA="${ALPHA:-0.1}"
THRESHOLD="${THRESHOLD:-15}"
POOL="${POOL:-earlywarning_pool_${THRESHOLD}bps}"
EXPERIMENT="${EXPERIMENT:-${POOL}_$(date +%Y-%m-%d)}"
DATASET_FILE="${DATASET_FILE:-preprocessed_datasets/dataset_alpha_${ALPHA}_full.parquet}"
STAGES="${STAGES:-tabular ablation sequence baseline}"
TABULAR="xgboost lightgbm catboost random_forest kumo_tabular tabicl_v2"
SEQUENCE="ANGEL TimeXer TiDE iTransformer"
FEATURE_SETS="${FEATURE_SETS:-full no_market core price_only}"
TAB_SEEDS="${TAB_SEEDS:-1233 7 42}"
SEQ_SEEDS="${SEQ_SEEDS:-1233}"
BLOCKS="uniswap_v3_liquidity_curve curve_3pool_liquidity broader_market liquidity_ownership_positions trading_velocity_flows aave_lending"

run() {   # run <run_name> <feature_set> <seed> <models...>
  local name=$1 fs=$2 seed=$3; shift 3
  echo "=== ${name} (${fs}, seed ${seed}): $*"
  "${PY}" cv_earlywarning.py --alpha "${ALPHA}" --target_threshold "${THRESHOLD}" --dataset_file "${DATASET_FILE}" \
    --experiment_name "${EXPERIMENT}" --run_name "${name}" --feature_set "${fs}" --random_state "${seed}" \
    --model_names "$@" --min_lead_hours 2 --max_lead_hours 24 \
    --seq_len 168 --n_epochs 50 --patience 8 --batch_size 256 --learning_rate 1e-4 --validation_metric auprc \
    --scaler robust --clip 20 --remote_logging --mlflow_experiment ts-classifier --mlflow_tag "pool=${POOL}"
}

for stage in ${STAGES}; do
  case "${stage}" in
    tabular)  for seed in ${TAB_SEEDS}; do for fs in ${FEATURE_SETS}; do run "${fs}_seed${seed}" "${fs}" "${seed}" ${TABULAR}; done; done ;;
    ablation) for b in ${BLOCKS}; do run "without_${b}_seed1233" "without_${b}" 1233 ${TABULAR}; done ;;
    sequence) for seed in ${SEQ_SEEDS}; do for fs in ${FEATURE_SETS}; do run "${fs}_seed${seed}" "${fs}" "${seed}" ${SEQUENCE}; done; done ;;
    baseline) run "baseline" price_only 1233 naive_abs_depeg naive_max_abs_depeg_24h ;;
  esac
done

"${PY}" cv_earlywarning_report.py --experiment_name "${EXPERIMENT}"
