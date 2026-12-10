#!/usr/bin/env bash
# Seed-stability ablation for ANGEL (time-safe dataset). Cumulative ladder:
#   opt       AdamW (wd 1e-3), lr 2e-4 warm-up + cosine, batch 128, patience 10, max 40 epochs, EMA weights 0.997
#   opt_small + d_model/TCN 64, per-horizon embedding head, smaller selector/FF  (~0.25 M vs 1.3 M parameters)
#   opt_small_sel + entmax-1.5 selector, fixed temperature, no entropy penalty
# Baseline (reference hyper-parameters) = earlywarning_pool_15bps_timesafe_2026-11-20.
# usage: [EXP=<experiment>] scripts/run_angel_regularisation.sh <variant> <feature_set>...
# variants: reference | opt | opt_small | opt_small_sel
set -u
EXP=${EXP:-earlywarning_angel_reg_timesafe_2026-11-20}
OPT="learning_rate=2e-4 weight_decay=1e-3 batch_size=128 patience=10 n_epochs=40 lr_scheduler=warmup_cosine lr_warmup_epochs=2"
SMALL="d_model=64 tcn_channels=64 target_head=embedding selector_hidden=64 cov_d_ff=64"
SEL="selector_activation=entmax15 l0_lambda=0 selector_learn_temperature=0"
variant=$1; shift
EMA=0.997
case $variant in
  reference) OV="n_epochs=100"; EMA=0 ;;          # the reference hyper-parameters (no-op override)
  opt) OV="$OPT" ;;
  opt_small) OV="$OPT $SMALL" ;;
  opt_small_sel) OV="$OPT $SMALL $SEL" ;;
  *) echo "unknown variant $variant"; exit 1 ;;
esac
for s in 1233 7 42; do for fs in "$@"; do
  echo "=== $variant $fs seed $s $(date -u +%H:%M)"
  .venv/bin/python cv_forecaster_exceedance.py --dataset_file preprocessed_datasets/dataset_alpha_0.1_full_timesafe.parquet \
    --feature_set $fs --random_state $s --experiment_name $EXP --run_name fc_${fs}_${variant}_seed${s} \
    --ema_decay $EMA --override $OV --remote_logging \
    --mlflow_tag pool=earlywarning_pool_15bps dataset=timesafe_gegen_fit_end_2023-05-27 ablation=$variant 2>&1 \
    | grep --line-buffered -v -i -E "warn|tip:|LOCAL_RANK|GPU available|TPU available|Seed set|stepping batches|treespec"
done; done
