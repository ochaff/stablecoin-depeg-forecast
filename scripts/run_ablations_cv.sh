#!/usr/bin/env bash
# Input ablations of SCQF on the 2024 CV: the CV counterpart of scripts/run_ablations.sh (holdout, tab:scqf_ablation).
# Same variants, datasets, settings and six seeds as the holdout ablation; the CV protocol of the paper's SCQF CV runs
# (cv_forecaster_exceedance.py: the four 2024 outer folds placed by the 15 bp onsets, refit per fold, early stopping
# on the fold's validation block). Every run stores, per fold, the forecast scores on the test block (CRPS, twCRPS,
# quantile losses: fold_metrics.csv fc_test_*) and the exceedance probability for the early warning
# (operational_scores.parquet), so forecast and early-warning results can be compared fold by fold.
#
#   variant         dataset (as run_ablations.sh)                         batch
#   full            preprocessed_datasets/dataset_alpha_0.1_full.parquet    20   (98 features)
#   core_features   preprocessed_datasets/dataset_alpha_0.1_core.parquet    20   (63)
#   no_liq_shape    preprocessed_datasets/dataset_alpha_0.1_no_liq_shape    200  (39)
#   price_only      preprocessed_datasets/dataset_alpha_0.1_target_only     200  (1: the peg deviation)
# Hyper-parameters: the reference run ANGEL_full_seed_1000 (MLflow 9b530a5c...), which matches every setting of
# run_ablations.sh; the only override is batch_size=200 where the holdout ablation uses it.
#
#   nohup scripts/run_ablations_cv.sh &                       # all variants, six seeds (about 6 h on a T4)
#   VARIANTS="price_only no_liq_shape" bash scripts/run_ablations_cv.sh
#   SEEDS="1000 1001" DRY_RUN=1 bash scripts/run_ablations_cv.sh   # print the commands only
#   REMOTE=1 ...                                              # also log to MLflow (experiment ts-classifier)
# Restartable: runs whose operational_scores.parquet exists are skipped. Logs: logs/ablations_cv/.
# Output: lightning_logs/$EXP/fc_<variant>_seed<seed>_ANGEL_fc_exceedance_alpha_0.1/
set -uo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PY:-/home/jovyan/.conda/envs/GPU/bin/python}"
EXP="${EXP:-earlywarning_ablations_cv_stress_2026-12-10}"   # 2026-12-09: first run, no per-origin loss paths
VARIANTS="${VARIANTS:-full core_features no_liq_shape price_only}"
SEEDS="${SEEDS:-1011 1101 1001 1111 1000 1010}"              # the six seeds of the holdout ablation
REFERENCE=9b530a5c7b5f4eb08871f28544a77d78                 # ANGEL_full_seed_1000
LOG=logs/ablations_cv; mkdir -p "$LOG"
REMOTE_ARGS=(); [[ "${REMOTE:-0}" == 1 ]] && REMOTE_ARGS=(--remote_logging --mlflow_tag pool=ablations_cv)

for v in $VARIANTS; do
  case "$v" in
    full|core_features|no_liq_shape|price_only) ;;
    *) echo "unknown variant: $v (full, core_features, no_liq_shape, price_only)"; exit 1 ;;
  esac
done

{
  for s in $SEEDS; do
    for v in $VARIANTS; do
      override=()
      case "$v" in
        full)          ds=preprocessed_datasets/dataset_alpha_0.1_full.parquet ;;
        core_features) ds=preprocessed_datasets/dataset_alpha_0.1_core.parquet ;;
        no_liq_shape)  ds=preprocessed_datasets/dataset_alpha_0.1_no_liq_shape.parquet; override=(--override batch_size=200) ;;
        price_only)    ds=preprocessed_datasets/dataset_alpha_0.1_target_only.parquet;  override=(--override batch_size=200) ;;
      esac
      [[ -f "$ds" ]] || { echo "missing dataset: $ds"; exit 1; }
      run=lightning_logs/$EXP/fc_${v}_seed${s}_ANGEL_fc_exceedance_alpha_0.1
      if [[ -f "$run/artifacts/cv/operational_scores.parquet" ]]; then
        echo "skip (done): $v seed $s"; continue
      fi
      cmd=("$PY" cv_forecaster_exceedance.py --dataset_file "$ds" --feature_set full --alpha 0.1
           --random_state "$s" --reference_run "$REFERENCE" --experiment_name "$EXP"
           --run_name "fc_${v}_seed${s}" "${override[@]}" "${REMOTE_ARGS[@]}")
      if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf '%q ' "${cmd[@]}"; printf '\n'; continue
      fi
      echo "[$(date -u +%FT%TZ)] START $v seed $s"
      "${cmd[@]}"
      echo "[$(date -u +%FT%TZ)] END $v seed $s rc=$?"
    done
  done
} 2>&1 | tee -a "$LOG/run.log"
