#!/usr/bin/env bash
set -euo pipefail

# Train on the first 80% of all available observations and use the final 20%
# only for validation/early stopping. No held-out test pass is run.
repo="${GITHUB_REPOSITORY:-QuantLet/onchain-insights}"
version="${MODEL_VERSION:-$(date -u +%Y%m%dT%H%M%SZ)}"
dataset_dir="${DATASET_DIR:-./preprocessed_datasets}"
dataset="${dataset_dir}/dataset_alpha_0.1_full.parquet"
run_name="${version}"
checkpoint_dir="./model_checkpoints/AMMonitor/${version}"
preprocessing="./model_artifacts/AMMonitor/${version}/angel_preprocessing.npz"
bundle_dir="./release_assets/AMMonitor/${version}"
tag="amm-angel-${version}"

if [[ ! "${version}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    printf 'MODEL_VERSION may contain only letters, digits, dots, underscores, and hyphens.\n' >&2
    exit 2
fi
if gh release view "${tag}" --repo "${repo}" >/dev/null 2>&1; then
    printf 'Release already exists; choose a new MODEL_VERSION: %s\n' "${tag}" >&2
    exit 1
fi
if gh api "repos/${repo}/git/ref/tags/${tag}" >/dev/null 2>&1; then
    printf 'Git tag already exists; refusing to reuse model version: %s\n' "${tag}" >&2
    exit 1
fi
for path in "${checkpoint_dir}" "./model_artifacts/AMMonitor/${version}" "${bundle_dir}"; do
    if [[ -e "${path}" ]]; then
        printf 'Version output already exists; choose a new MODEL_VERSION: %s\n' "${path}" >&2
        exit 1
    fi
done

bash update_data.sh
mkdir -p "$(dirname "${preprocessing}")"

python main_lightning.py \
    --alpha 0.1 \
    --forecast_task distribution \
    --model_name ANGEL \
    --method forecast \
    --seed 1233 \
    --experiment_name AMMonitor-checkpoints \
    --run_name "${run_name}" \
    --n_epochs 100 \
    --patience 5 \
    --verbose 1 \
    --seq_len 168 \
    --pred_len 24 \
    --val_split 0.8 \
    --test_split 1 \
    --batch_size 20 \
    --test_batch_size 1000 \
    --revin_type revin \
    --affine 1 \
    --dist_loss combined \
    --n_cheb 6 \
    --twcrps_side two_sided \
    --twcrps_smooth_h 1 \
    --u_grid_size 256 \
    --grid_density power-tail \
    --quantile_decomp spline \
    --knot_kind power-tail \
    --knot_p 3.0 \
    --spline_degree 3 \
    --tail_model gpd \
    --gpd_u_low 0.1 \
    --gpd_u_high 0.9 \
    --gpd_xi_min 0.0 \
    --gpd_xi_max 1 \
    --remote_logging \
    --selector_activation sparsemax \
    --attn_activation softmax \
    --l0_lambda 1e-5 \
    --fusion_n_layers 1 \
    --fusion_n_heads 1 \
    --fusion_d_ff 128 \
    --tcn_channels 128 \
    --tcn_n_levels 4 \
    --cov_n_layers 2 \
    --cov_n_heads 4 \
    --cov_d_ff 128 \
    --learning_rate 2.6e-5 \
    --rho_combined 0.7 \
    --rho_schedule none \
    --save_test_diagnostics 0 \
    --d_model 128 \
    --selector_hidden 128 \
    --dropout 0.0689 \
    --dataset_path "${dataset_dir}" \
    --checkpoint_dir "${checkpoint_dir}" \
    --preprocessing_artifact_path "${preprocessing}" \
    --last_date None \
    --skip_test

if [[ ! -f "${dataset}" ]]; then
    printf 'Expected dataset file was not created: %s\n' "${dataset}" >&2
    exit 1
fi

checkpoint="$(find "${checkpoint_dir}" -maxdepth 1 -type f -name '*.ckpt' -print -quit)"
if [[ -z "${checkpoint}" ]]; then
    printf 'No model checkpoint found in %s\n' "${checkpoint_dir}" >&2
    exit 1
fi

python scripts/package_AMMonitor_model.py \
    --checkpoint "${checkpoint}" \
    --dataset "${dataset}" \
    --preprocessing "${preprocessing}" \
    --output-dir "${bundle_dir}" \
    --version "${version}" \
    --alpha 0.1 --seq-len 168 --pred-len 24

last_date="$(python -c 'import pandas as pd, sys; d=pd.read_parquet(sys.argv[1]); t=pd.Timestamp(d.index.max()); t=t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC"); print(t.isoformat())' "${dataset}")"
printf -v release_notes 'AMMonitor ANGEL CPU inference bundle\n\nVersion: %s\nTraining data end: %s\nThis is a non-prerelease model release. All three bundle assets are staged and CPU-validated before publication.' "${version}" "${last_date}"

# Create as a draft, upload and verify every stable-name asset, then publish.
gh release create "${tag}" --repo "${repo}" --draft \
    --title "AMMonitor ANGEL ${version}" --notes "${release_notes}"
gh release upload "${tag}" \
    "${bundle_dir}/angel.ckpt" \
    "${bundle_dir}/angel_preprocessing.npz" \
    "${bundle_dir}/ammonitor-angel.json" \
    --repo "${repo}"
assets="$(gh release view "${tag}" --repo "${repo}" --json assets --jq '.assets[].name')"
for asset in angel.ckpt angel_preprocessing.npz ammonitor-angel.json; do
    if ! grep -Fxq "${asset}" <<<"${assets}"; then
        printf 'Release is still a draft because asset verification failed: %s\n' "${asset}" >&2
        exit 1
    fi
done
gh release edit "${tag}" --repo "${repo}" --draft=false

printf 'Published ANGEL bundle to https://github.com/%s/releases/tag/%s\n' "${repo}" "${tag}"
