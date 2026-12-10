#!/usr/bin/env bash
# Top-1 trial of the ANGEL_tuning Optuna study (optuna_angel.db, trial 5, val_loss 1.00712) retrained on the six
# seeds of the full-model ablation runs (MLflow 3603), with test evaluation, for comparison with the 6-seed SCQF.
# Fixed arguments are those of the ablation "full" runs (= hyperparameter_tuning.py STATIC_ARGS); only the tuned
# hyper-parameters differ. Usage: bash scripts/run_top1_tuning_seeds.sh [seeds...]   (logs in logs/top1_tuning/)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/jovyan/.conda/envs/GPU/bin/python
LOG=logs/top1_tuning; mkdir -p "$LOG"
SEEDS=${*:-1011 1101 1001 1111 1000 1010}
for s in $SEEDS; do
  echo "[$(date -u +%FT%TZ)] START seed $s"
  $PY main_lightning.py --alpha 0.1 --model_name ANGEL --method forecast --experiment_name scqf-top1-tuning \
    --remote_logging --n_epochs 100 --patience 5 --verbose 1 --seq_len 168 --pred_len 24 --val_split 0.55 \
    --test_split 0.7 --batch_size 15 --test_batch_size 200 --revin_type revin --affine 1 --n_cheb 6 \
    --twcrps_side two_sided --twcrps_smooth_h 1 --u_grid_size 256 --grid_density power-tail --quantile_decomp spline \
    --knot_kind power-tail --knot_p 3.0 --spline_degree 3 --gpd_xi_min 0.0 --gpd_xi_max 1 --attn_activation softmax \
    --rho_combined 0.7 --rho_schedule none --forecast_task distribution --dist_loss combined --tail_model gpd \
    --selector_activation sparsemax --test_output_mode minimal --save_test_diagnostics 0 \
    --dataset_path preprocessed_datasets/dataset_alpha_0.1_full.parquet \
    --learning_rate 2.6143952215331907e-05 --lr_scheduler none --d_model 128 --dropout 0.06886888507123681 \
    --tcn_channels 128 --tcn_n_levels 4 --cov_n_layers 2 --cov_n_heads 4 --cov_d_ff 256 --selector_hidden 128 \
    --fusion_n_layers 3 --fusion_n_heads 2 --fusion_d_ff 128 --l0_lambda 1e-5 \
    --gpd_u_low 0.17826453109797574 --gpd_u_high 0.9385586220642234 \
    --seed $s --run_name SCQF_top1_seed_$s > "$LOG/seed_$s.log" 2>&1
  rc=$?; echo "[$(date -u +%FT%TZ)] END seed $s rc=$rc"
done
