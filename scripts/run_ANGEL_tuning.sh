#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_executable=${PYTHON:-python}
dataset_path=${DATASET_PATH:-preprocessed_datasets/dataset_alpha_0.1_full.parquet}
if [[ ! -f "$dataset_path" ]]; then
    printf 'Missing ANGEL dataset: %s\n' "$dataset_path" >&2
    exit 1
fi

command=("$python_executable" hyperparameter_tuning.py
    --n_trials "${N_TRIALS:-30}"
    --study_name "${STUDY_NAME:-ANGEL_tuning}"
    --storage "${STORAGE:-sqlite:///optuna_angel.db}"
    --dataset_path "$dataset_path"
    --monitor "${MONITOR:-val_loss}"
    --experiment_name "${EXPERIMENT_NAME:-stablecoin-paper-angel-optuna}"
    --sampler_seed "${SAMPLER_SEED:-1233}"
    --trial_seed "${TRIAL_SEED:-1233}")

if [[ -n ${TIMEOUT:-} ]]; then
    command+=(--timeout "$TIMEOUT")
fi
if [[ ${REMOTE_LOGGING:-1} == 1 ]]; then
    command+=(--remote_logging)
fi

printf '%q ' "${command[@]}"
printf '\n'
if [[ ${DRY_RUN:-0} != 1 ]]; then
    "${command[@]}"
fi
