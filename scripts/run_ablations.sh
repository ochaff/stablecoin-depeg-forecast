#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root so data paths and local logs resolve consistently.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Use the Python on PATH (for example, the active conda GPU environment).
python_executable=${PYTHON:-python}
test_output_mode=${TEST_OUTPUT_MODE:-minimal}
case "$test_output_mode" in
    full) save_test_diagnostics=1 ;;
    minimal) save_test_diagnostics=0 ;;
    *) printf 'Invalid TEST_OUTPUT_MODE: %s (expected full or minimal)\n' "$test_output_mode" >&2; exit 1 ;;
esac

full_dataset=preprocessed_datasets/dataset_alpha_0.1_full.parquet
no_liq_dataset=preprocessed_datasets/dataset_alpha_0.1_no_liq_shape.parquet
price_dataset=preprocessed_datasets/dataset_alpha_0.1_target_only.parquet
core_dataset=preprocessed_datasets/dataset_alpha_0.1_core.parquet

for dataset in "$full_dataset" "$no_liq_dataset" "$price_dataset" "$core_dataset"; do
    if [[ ! -f "$dataset" ]]; then
        printf 'Missing dataset: %s\n' "$dataset" >&2
        exit 1
    fi
done

# Settings of the paper's ablation runs (MLflow experiment 3603; verified against the hyper-parameters stored in
# their checkpoints): batch 20 and n_cheb 5 for the full model and every variant, except batch 200 for no_sparsity,
# no_liq_shape and price_only. Each variant changes only the arguments listed in its case below; every variant uses
# the same six seeds. VARIANTS="core_features" bash scripts/run_ablations.sh runs a subset.
common_args=(
    --alpha 0.1
    --model_name ANGEL
    --method forecast
    --experiment_name ablations-v2
    --remote_logging
    --n_epochs 100
    --patience 5
    --verbose 1
    --seq_len 168
    --pred_len 24
    --val_split 0.55
    --test_split 0.7
    --test_batch_size 1000
    --revin_type revin
    --affine 1
    --n_cheb 5
    --twcrps_side two_sided
    --twcrps_smooth_h 1
    --u_grid_size 256
    --grid_density power-tail
    --quantile_decomp spline
    --knot_kind power-tail
    --knot_p 3.0
    --spline_degree 3
    --gpd_u_low 0.1
    --gpd_u_high 0.9
    --gpd_xi_min 0.0
    --gpd_xi_max 1
    --attn_activation softmax
    --fusion_n_layers 1
    --fusion_n_heads 2
    --cov_n_layers 1
    --cov_n_heads 2
    --learning_rate 1e-5
    --rho_combined 0.7
    --rho_schedule none
    --d_model 128
    --cov_d_ff 128
    --selector_hidden 128
    --fusion_d_ff 128
    --dropout 0.0796
)

for seed in 1011 1101 1001 1111 1000 1010; do
    for variant in ${VARIANTS:-patch_encoder}; do
        dataset=$full_dataset
        forecast_task=distribution
        dist_loss=combined
        tail_model=gpd
        batch_size=20
        selector_activation=sparsemax
        l0_lambda=1e-5
        extra_args=()
        case "$variant" in
            crps_only) dist_loss=crps ;;
            no_gpd) tail_model=none ;;
            gaussian) forecast_task=gaussian; tail_model=none ;;
            no_sparsity) selector_activation=softmax; l0_lambda=0; batch_size=200 ;;
            no_liq_shape) dataset=$no_liq_dataset; batch_size=200 ;;
            price_only) dataset=$price_dataset; batch_size=200 ;;
            core_features) dataset=$core_dataset ;;
            patch_encoder) extra_args=(--time_encoder patch --patch_len 12 --patch_n_heads 2 --patch_n_layers 2) ;;
            no_fusion) extra_args=(--fusion_n_layers 0) ;;
            linear_fusion) extra_args=(--fusion_type linear) ;;
        esac

        command=("$python_executable" main_lightning.py
            "${common_args[@]}"
            "${extra_args[@]}"
            --forecast_task "$forecast_task"
            --dist_loss "$dist_loss"
            --tail_model "$tail_model"
            --selector_activation "$selector_activation"
            --l0_lambda "$l0_lambda"
            --test_output_mode "$test_output_mode"
            --save_test_diagnostics "$save_test_diagnostics"
            --dataset_path "$dataset"
            --batch_size "$batch_size"
            --seed "$seed"
            --run_name "ANGEL_${variant}_seed_${seed}")
        printf '%q ' "${command[@]}"
        printf '\n'
        if [[ ${DRY_RUN:-0} != 1 ]]; then
            "${command[@]}"
        fi
    done
done

if [[ ${DRY_RUN:-0} != 1 ]]; then
    kill-nb || printf 'Warning: kill-nb failed — notebook may still be running\n' >&2
fi
