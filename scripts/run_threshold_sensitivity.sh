#!/usr/bin/env bash
# Onset-threshold sensitivity of the early-warning comparison (slides/threshold_sensitivity.ipynb).
# Every run keeps the paper's CV folds (placed by the 15 bp onsets: --fold_threshold 15) and changes only the onset
# threshold of the target / events. Forecasters are fitted once and store their exceedance probability at every
# threshold of EXTRA (columns p_<t> of operational_scores.parquet); classifiers are retrained per threshold.
# The 15 bp runs of the paper (lightning_logs/earlywarning_pool_15bps_2026-11-19, earlywarning_trees_holdout_2026-11-23)
# are reused, not rerun.
#
#   bash scripts/run_threshold_sensitivity.sh cpu     # trees (CV + holdout), GARCH-t and ARIMA CV (ARIMA ~70 min)
#   bash scripts/run_threshold_sensitivity.sh gpu     # SCQF, TiDE, TimeXer CV; TabICL and SCQF classifier
#   bash scripts/run_threshold_sensitivity.sh kumo    # Kumo CV + holdout at KUMO_THRESHOLDS (default 10), Quantlet 8
# Both stages can be re-run after an interruption: runs whose operational_scores.parquet exists are skipped.
#   REMOTE=1 ...                                      # also log to MLflow (experiment ts-classifier)
# Logs: logs/threshold_sensitivity/
set -uo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PY:-/home/jovyan/.conda/envs/GPU/bin/python}"       # env with torch, lightning, trees, neuralforecast
EXP="${EXP:-earlywarning_threshold_sens_2026-12-09}"
DS=preprocessed_datasets/dataset_alpha_0.1_full.parquet
RETRAIN="${RETRAIN:-10 12 18 20}"                         # classifier target thresholds (15 = the paper's runs)
EXTRA="10 11 12 13 14 16 17 18 19 20"                    # forecaster exceedance thresholds besides 15
SEEDS="1233 7 42"
TREES="xgboost lightgbm catboost random_forest"
LOG=logs/threshold_sensitivity; mkdir -p "$LOG"
REMOTE_ARGS=(); [[ "${REMOTE:-0}" == 1 ]] && REMOTE_ARGS=(--remote_logging --mlflow_experiment ts-classifier --mlflow_tag pool=threshold_sens)

run() { echo "[$(date -u +%FT%TZ)] START $1"; shift; "$@"; local rc=$?; echo "[$(date -u +%FT%TZ)] END rc=$rc"; }
done_run() { [[ -f "lightning_logs/$EXP/$1/artifacts/cv/operational_scores.parquet" ]]; }   # restart: skip finished runs
todo() {     # todo <run prefix> <models...> -> the models whose run <prefix>_<model>_alpha_0.1 has not finished
  local pre=$1; shift; local m out=(); for m in "$@"; do done_run "${pre}_${m}_alpha_0.1" || out+=("$m"); done
  echo "${out[@]}"
}

cv_clf() {   # cv_clf <threshold> <seed> <models...>  -- same settings as scripts/run_earlywarning_pool.sh
  local k=$1 s=$2; shift 2
  set -- $(todo "full_t${k}_seed${s}" "$@"); (( $# )) || return 0
  run "CV t=$k seed $s: $*" "$PY" cv_earlywarning.py --alpha 0.1 --target_threshold "$k" --fold_threshold 15 \
    --dataset_file "$DS" --experiment_name "$EXP" --run_name "full_t${k}_seed${s}" --feature_set full \
    --random_state "$s" --model_names "$@" --min_lead_hours 2 --max_lead_hours 24 --seq_len 168 --n_epochs 50 \
    --patience 8 --batch_size 256 --learning_rate 1e-4 --validation_metric auprc --scaler robust --clip 20 \
    "${REMOTE_ARGS[@]}"
}

ho_clf() {   # ho_clf <threshold> <seed> <models...>  -- same protocol as scripts/run_extra_seeds.sh
  local k=$1 s=$2; shift 2
  set -- $(todo "holdout_t${k}_seed${s}" "$@"); (( $# )) || return 0
  run "holdout t=$k seed $s: $*" "$PY" cv_earlywarning.py --alpha 0.1 --dataset_path "$DS" --dataset_file "$DS" \
    --experiment_name "$EXP" --cv_start 2025-01-15T15:00 --cv_end 2026-05-07 --n_splits 1 \
    --holdout_start 2030-01-01T00:00:00+00:00 --n_bootstrap 10 --target_threshold "$k" --fold_threshold 15 \
    --run_name "holdout_t${k}_seed${s}" --random_state "$s" --model_names "$@" "${REMOTE_ARGS[@]}"
}

case "${1:-}" in
cpu)
  {
    for k in $RETRAIN; do for s in $SEEDS; do cv_clf "$k" "$s" $TREES; ho_clf "$k" "$s" $TREES; done; done
    done_run bench_arima_seed1_ARIMA_fc_exceedance_alpha_0.1 || run "GARCH-t / ARIMA CV" "$PY" cv_benchmark_exceedance.py --models garch_t arima --experiment_name "$EXP" \
      --extra_thresholds $EXTRA "${REMOTE_ARGS[@]}"
  } 2>&1 | tee -a "$LOG/cpu.log" ;;
gpu)
  {
    for s in $SEEDS; do
      done_run "fc_full_seed${s}_ANGEL_fc_exceedance_alpha_0.1" && continue
      run "SCQF CV seed $s" "$PY" cv_forecaster_exceedance.py --feature_set full --random_state "$s" \
        --reference_run 9b530a5c7b5f4eb08871f28544a77d78 --experiment_name "$EXP" --extra_thresholds $EXTRA \
        "${REMOTE_ARGS[@]}"
    done
    for s in 1 7 42; do
      done_run "bench_timexer_sg_seed${s}_TimeXer_SG_fc_exceedance_alpha_0.1" && continue
      run "TiDE / TimeXer CV seed $s" "$PY" cv_benchmark_exceedance.py --models tide_sg timexer_sg --random_state "$s" \
        --experiment_name "$EXP" --extra_thresholds $EXTRA "${REMOTE_ARGS[@]}"
    done
    for k in $RETRAIN; do
      for s in $SEEDS; do cv_clf "$k" "$s" tabicl_v2; ho_clf "$k" "$s" tabicl_v2; done
      cv_clf "$k" 1233 ANGEL
    done
  } 2>&1 | tee -a "$LOG/gpu.log" ;;
kumo)  # Kumo in the Quantlet 8 pipeline (onchain-insights), the paper's specification (all fitting rows as context)
  {
    Q8="../onchain-insights/8. Early-Warning Classifier Cross Validation"
    KDS=preprocessed_datasets/cv_time_safe/dataset_alpha_1.0_full_binarytarget_win-24_thresh-15_both_dynamic-False.parquet
    for k in ${KUMO_THRESHOLDS:-10}; do
      for s in $SEEDS; do
        [[ -f "$Q8/lightning_logs/kumo_threshold_sens_2026-12-09/all_t${k}_seed${s}_kumo_tabular_alpha_1.0/artifacts/cv/operational_scores.parquet" ]] && continue
        run "Kumo CV t=$k seed $s" bash -c "cd \"$Q8\" && CC=\$HOME/.conda/envs/GPU/bin/gcc PATH=\$HOME/.conda/envs/GPU/bin:\$PATH \
          python cv_model_comparison.py --experiment_name kumo_threshold_sens_2026-12-09 --run_name all_t${k}_seed$s \
          --random_state $s --kumo_context all --alpha 1.0 -t -w 24 -th $k --fold_threshold 15 \
          --gegen_center_end 2024-01-01 --dataset_file $KDS --model_names kumo_tabular"
      done
      run "Kumo holdout t=$k" bash -c "cd \"$Q8\" && CC=\$HOME/.conda/envs/GPU/bin/gcc PATH=\$HOME/.conda/envs/GPU/bin:\$PATH \
        python kumo_native_holdout_seeds.py --threshold $k --seeds $SEEDS"
    done
  } 2>&1 | tee -a "$LOG/kumo.log" ;;
*) echo "usage: $0 cpu|gpu|kumo"; exit 1 ;;
esac
