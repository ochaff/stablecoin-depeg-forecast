#!/usr/bin/env bash
# ANGEL retrain for the second LP backtest period: same specification as scripts/run_ANGEL.sh (seed 1233),
# dataset extended to 2026-11-02 with the original frozen Gegenbauer fit, expanding window:
# train rows [0, 32315), validation [32315, 38022) (5,707 h as originally), test origins from 2026-05-05 05:00.
set -euo pipefail
cd /home/jovyan/cloned_gits/stablecoin-depeg-forecast
export MLFLOW_TRACKING_URI="file://$PWD/mlruns_lp_backtest" ARTIFACT_URI="file://$PWD/mlruns_lp_backtest/artifacts"
~/.conda/envs/GPU/bin/python main_lightning.py \
    --dataset_path ./preprocessed_datasets/lp_backtest_2026H2/dataset_alpha_0.1_full.parquet \
    --alpha 0.1 --forecast_task distribution --model_name ANGEL --method forecast --seed 1233 \
    --experiment_name lp-backtest-2026H2 --run_name ANGEL_1233_test_2026-05 \
    --n_epochs 100 --patience 10 --verbose 1 --seq_len 168 --pred_len 24 \
    --val_split 32315 --test_split 38022 \
    --batch_size 20 --test_batch_size 1000 --revin_type revin --affine 1 --dist_loss combined --n_cheb 6 \
    --twcrps_side two_sided --twcrps_smooth_h 1 --u_grid_size 256 --grid_density power-tail --quantile_decomp spline \
    --knot_kind power-tail --knot_p 3.0 --spline_degree 3 --tail_model gpd --gpd_u_low 0.1 --gpd_u_high 0.9 \
    --gpd_xi_min 0.0 --gpd_xi_max 1 --remote_logging --selector_activation sparsemax --attn_activation softmax \
    --l0_lambda 1e-5 --fusion_n_layers 1 --fusion_n_heads 1 --fusion_d_ff 128 --tcn_channels 128 --tcn_n_levels 4 \
    --cov_n_layers 2 --cov_n_heads 4 --cov_d_ff 128 --learning_rate 2.6e-5 --rho_combined 0.7 --rho_schedule none \
    --save_test_diagnostics 1 --d_model 128 --selector_hidden 128 --dropout 0.0689
