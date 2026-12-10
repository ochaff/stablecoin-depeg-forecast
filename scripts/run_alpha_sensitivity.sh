#!/usr/bin/env bash
# Gegenbauer-alpha sensitivity of SCQF on the 2024 CV (slides/alpha_sensitivity.ipynb): the paper's SCQF CV refit
# (cv_forecaster_exceedance.py, reference hyper-parameters, seeds 1233 / 7 / 42) on the full dataset built with
# alpha = 0.5 (unweighted / OLS fit), 1 and 2 instead of 0.1. Only the 57 liquidity-shape columns (Gegenbauer coefficients, their energies and derived
# features) differ between the two datasets; folds, target and every other input are the same.
# The alpha = 0.1 runs are the identical refits of scripts/run_threshold_sensitivity.sh
# (lightning_logs/earlywarning_threshold_sens_2026-12-09/fc_full_seed*_ANGEL_fc_exceedance_alpha_0.1).
#
#   for a in 0.5 1 2; do .venv/bin/python -m utils.build_dataset --alpha $a --dataset_path preprocessed_datasets/alpha_sensitivity; done
#   nohup scripts/run_alpha_sensitivity.sh &         # about 20 min per alpha and seed on a T4; restartable
#   ALPHAS="2" nohup scripts/run_alpha_sensitivity.sh &   # one alpha only
#   .venv/bin/python slides/compute_alpha_sensitivity.py  # compares every alpha found with 0.1
set -uo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
PY="${PY:-/home/jovyan/.conda/envs/GPU/bin/python}"
EXP="${EXP:-earlywarning_alpha_sens_2026-12-09}"
ALPHAS="${ALPHAS:-0.5 1 2}"                     # alpha = 1 ran 2026-12-09 (skipped when done)
LOG=logs/alpha_sensitivity; mkdir -p "$LOG"
{
  for al in $ALPHAS; do
    DS=preprocessed_datasets/alpha_sensitivity/dataset_alpha_$(printf '%.1f' "$al")_full.parquet
    [[ -f "$DS" ]] || { echo "missing $DS (build it first)"; exit 1; }
    for s in 1233 7 42; do
      run=lightning_logs/$EXP/fc_full_seed${s}_ANGEL_fc_exceedance_alpha_${al}
      [[ -f "$run/artifacts/cv/operational_scores.parquet" ]] && continue
      echo "[$(date -u +%FT%TZ)] START SCQF CV alpha $al seed $s"
      "$PY" cv_forecaster_exceedance.py --dataset_file "$DS" --alpha "$al" --feature_set full --random_state "$s" \
        --reference_run 9b530a5c7b5f4eb08871f28544a77d78 --experiment_name "$EXP"
      echo "[$(date -u +%FT%TZ)] END rc=$?"
    done
  done
} 2>&1 | tee -a "$LOG/gpu.log"
