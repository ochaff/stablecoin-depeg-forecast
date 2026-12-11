# Paper tables and figures: where they are

Paths are relative to the parent folder that holds both repositories:
- `onchain-insights/` (`S12` = `onchain-insights/12. Evaluation of Probabilistic Forecasts`)
- `stablecoin-depeg-forecast/` (this repository; `SL` = `stablecoin-depeg-forecast/slides`, the folder of this file)

The model is called **SCQF** (formerly ANGEL) in every table listed here.

## Seeds

| Part | Seeds |
|---|---|
| Forecast evaluation (Section 5.2: benchmark, DM, VaR/ES, calibration figure) | 6 per trained model: SCQF = the six full-model ablation runs (MLflow 3603, seeds 1000, 1001, 1010, 1011, 1101, 1111; rerun 2026-11-30, run ids in `SL/data/ablation/run_manifest.csv`); TiDE and TimeXer (spline + GPD head) = seeds 1, 7, 42, 100, 1233, 2026. GARCH, ARIMA, Naive: deterministic, 1 run |
| Ablation | 6 matched seeds per variant (same seeds as above) |
| Early-warning comparison (`tab:wanbc`, since 2026-12-11) | 6 per trained model, CV and holdout: SCQF = the forecast-evaluation seeds above (holdout: the six ablation full runs; CV: `lightning_logs/earlywarning_ablations_cv_2026-12-09/fc_full_seed*`, from `scripts/run_ablations_cv.sh`); TiDE and TimeXer = 1, 7, 42, 100, 1233, 2026 (CV refits 100 / 1233 / 2026 and holdout scoring of the existing Quantlet 12 forecasts added 2026-12-11); Kumo, TabICL, CatBoost, LightGBM, XGBoost, random forest = 1233, 7, 42 + 1, 100, 2026 (added 2026-12-11 by `scripts/run_wanbc_6seeds.sh`; Kumo trained locally with `sdm`, CV runs in Quantlet 8 `lightning_logs/kumo_extra_seeds_2026-12-11`). XGBoost's holdout scores do not depend on the seed (all six identical). ARIMA, GARCH-t: 1 run; SCQF classifier (not in the paper): 1 run. Before: 3 seeds (SCQF CV 1233 / 7 / 42, holdout 1000 / 1001 / 1010); 3-seed outputs not kept in the repo (git history) |

## Forecast evaluation (Section 5.2)

| Paper table / figure | File (LaTeX unless stated) | Data | Generator |
|---|---|---|---|
| Benchmark, all horizons (`tab:benchmark`) | `S12/benchmark_tables/seed_benchmark/benchmark_distributional_all_horizons.tex` | `.csv`, SD over seeds in `_sd.csv`, improvements in `benchmark_distributional_improvements_all_horizons.csv` | `S12/tables/table_seed_benchmark.py` |
| Benchmark at h = 1, 12, 24 | `.../seed_benchmark/benchmark_distributional_{h1,h12,h24}.tex` | same pattern | same |
| Pairwise DM tests (24 h and pooled 1-24 h) | `.../seed_benchmark/section_529_pairwise_dm_seed_bootstrap_SCQF_{24h,1_24h}.tex` | `.csv` | same |
| VaR / ES backtests per seed (`tab:var_es_backtests_seeds`) | `S12/benchmark_tables/var_es_backtests/var_es_backtests_seed_summary.tex` | `var_es_backtests_seed_summary.csv`, every seed in `var_es_backtests_per_seed.csv` | `S12/tables/table_var_es_seed_backtests.py` |
| PIT / VaR / ES calibration figure | `S12/PIT_VAR_ES_calibration_seeds.{png,pdf}` (replaces `PIT_VAR_ES_calibration.png`) | `S12/benchmark_tables/var_es_backtests/pit_var_es_seed_bands.csv` | `S12/tables/figure_pit_var_es_seeds.py` |

Three-seed versions (SCQF 1000/1001/1010; TiDE/TimeXer 1/7/42), kept for reference (`var_es_backtests/*_3seeds.*` and
the `_3seeds` figure were regenerated with the rerun SCQF seeds; `seed_benchmark_3seeds/` was not, as its three seeds
moved by at most 0.0004 in CRPS): `S12/benchmark_tables/seed_benchmark_3seeds/`,
`var_es_backtests/*_3seeds.*`, `S12/PIT_VAR_ES_calibration_seeds_3seeds.{png,pdf}`.
Old single-run tables (superseded, do not cite): `S12/benchmark_tables/full_benchmark/`, `dm_tests/`,
`var_es_backtests/var_es_backtests_24h_comparison.tex`, `angel_var_es_backtests.tex`.

Key six-seed numbers (all horizons, seed means; full-model reruns of 2026-11-30): SCQF CRPS 0.8264, twCRPS 0.0688;
best benchmark TimeXer 1.0279 / 0.0858. SCQF vs TimeXer: CRPS -19.6%, twCRPS -19.7%, QL 1% -29.4%, QL 99% -36.1%.
SCQF vs GARCH (1-24 h): CRPS -62.7%, twCRPS -35.1%. Every DM comparison is significant (24 h twCRPS vs GARCH is the
weakest: p = 0.023, CI [-0.037, -0.001]; 24 h twCRPS vs TiDE: 28/36 seed pairs significant). Exceptions to "SCQF best
everywhere": TiDE has the lowest QL 1% and QL 99% at h = 1; TimeXer the lowest lower-tail twCRPS at h = 24.
Before the rerun: CRPS 0.8253, twCRPS 0.0687.

VaR / ES (six seeds): SCQF is not rejected at 0.5% for nearly all seeds; the 12 h lower tail at 1% is under-covered for
every seed (17-21 breaches vs 9.5 expected; VaR rejected for 6/6, ES for 4/6); at 24 h / 1% one of six seeds is
rejected per tail (VaR). TiDE and GARCH are
rejected in every cell, TimeXer in most (strong seed dependence: 5-90 breaches at 12 h / 0.5% lower).

## Ablation

| Paper table | File | Data | Generator |
|---|---|---|---|
| SCQF ablation (`tab:scqf_ablation`): A. forecast losses, B. holdout early warning | `SL/tables/scqf_ablation.tex` | `SL/data/ablation/scqf_ablation_table.csv`, per seed `scqf_ablation_early_warning_seeds.csv` | `SL/compute_ablation_table.py` (early-warning inputs from `SL/compute_ablation_ew.py`) |
| Ablations in calm vs stressed origins (`tab:scqf_ablation_stress`) and figure | `SL/tables/scqf_ablation_stress.tex`; figure `SL/figures/scqf_ablation_stress.{png,pdf}` | `SL/data/ablation/scqf_ablation_stress.csv` (all six metrics; calm / stressed / all origins; CIs; seeds worse than full) | `SL/compute_ablation_stress.py` |

Variants (six seeds each, MLflow experiment 3603, listed in `SL/data/ablation/run_manifest.csv`): three groups —
*Probabilistic head*: CRPS loss only, no GPD tails, Gaussian output;
*Architecture*: no sparsity (dense attention), patch encoder (non-overlapping 12 h patches + 2-layer self-attention, no TCN);
*Feature set*: core features, no liquidity shape, price only.
Core features keeps the Uniswap v3 liquidity-curve block and the peg deviation (63 of 98 inputs;
`preprocessed_datasets/dataset_alpha_0.1_core.parquet`, the `core` preset of `early_warning/cv.py`); no liquidity
shape removes 59 of those 63 columns (it keeps `tvlUSD_100/500`, `swap_size_imbalance`, `depeg_bps`), so the two
are near-complements.

Training settings (from the hyper-parameters stored in the run checkpoints; `scripts/run_ablations.sh` reproduces
them): batch 20 and `n_cheb` 5 for the full model and every variant, except batch 200 for no sparsity, no liquidity
shape and price only. The command lines in `ablations.out` (batch 15, `n_cheb` 6) do not describe these runs.
The full-model runs were rerun on 2026-11-30 with these settings (run ids `4bb6672d` 1011, `7fb8ff9b` 1101,
`8e4ad0a1` 1001, `37260ec2` 1111, `1a3b8dd5` 1000, `70ca1032` 1010) and replace the earlier six (`8318c982`,
`66c62a85`, `ed7cbb7b`, `8607d400`, `9b530a5c`, `19b62fe7`, still in MLflow under the same run names). Five seeds
reproduce the earlier runs to within 0.0004 in CRPS; seed 1101 does not (0.8231 -> 0.8295): training is not
deterministic on the GPU and early stopping can pick a different epoch. Because the full model is the reference,
every percentage, interval and "seeds below full" count of the ablation and stress tables was recomputed; the
holdout exceedance probabilities `ANGEL_full_seed_*` in `lightning_logs/holdout_exceedance_eval/scores.parquet`
(also used by the holdout SCQF row of `tab:wanbc`) were replaced. `cv_forecaster_exceedance.py --reference_run`
still points to the earlier seed-1000 run (hyper-parameters only; identical settings).
Core features uses the runs pinned in `SL/compute_ablation_core.py` (`3e49afc3`, `898fc9b9`, `58fa8f60`, `19eca16f`,
`50be42f5`, `1ca0945d`); a later repeat under the same run names with batch 15 / `n_cheb` 6 is not used.

Rebuild after adding or changing a variant: `ANGEL_ablation_analysis.ipynb` (or, for core only,
`SL/compute_ablation_core.py`) -> `SL/compute_ablation_ew.py` -> `SL/compute_ablation_table.py`,
`SL/compute_ablation_stress.py`, `SL/compute_value_curves.py`.

Key numbers, core features vs full (% change, 95% joint interval): CRPS -0.2 [-0.8, 0.4], twCRPS -0.8 [-3.0, 1.2],
QL 1% +0.4 [-4.1, 5.1], QL 99% -0.5 [-4.4, 3.8]; stressed origins QL 1% / QL 99% -7.4 / -4.4 (intervals include 0);
holdout WA-NBC simple 0.375 (full 0.384), AUC 0.810 (full 0.803), full and core catch 3 of 5 events on every seed.
No liquidity shape: CRPS +2.5 [1.5, 3.5], QL 1% +10.8 [4.5, 18.4], QL 99% +10.8 [2.5, 17.4]; stressed origins
QL 1% +15.3, QL 99% +28.0 (significant); WA-NBC 0.282 (price only 0.278, no sparsity 0.262). Price only: QL 1%
+17.6, QL 99% +7.0 [0.9, 12.7] (significant since the rerun). Gaussian output's CRPS +0.4 is no longer significant.
Patch encoder vs full (% change, 95% joint interval): CRPS +0.7 [-0.6, 2.0], twCRPS +0.5 [-2.1, 3.7], QL 1% -4.0
[-10.8, 3.7], QL 99% +3.6 [-1.3, 9.1]; no metric significant. In `tab:scqf_ablation` (event-state mask): holdout
WA-NBC simple 0.267 (full 0.384, 6/6 seeds below), AUC 0.855 (full 0.803) — the best discrimination of any variant
but much worse decision value (its exceedance probabilities are too sharp at short horizons: h = 1 VaR 1% coverage
0.30x lower / 0.39x upper). Unmasked, from `tables/angel_ablation_paper_table.py`: WA-NBC LP 0.293 (full 0.422),
AUC 0.844 (full 0.788), mean AUVC 0.167 vs 0.212.
Seed sensitivity: CRPS SD 0.0071 vs 0.0019 (full, 3.8×); twCRPS SD 0.000593 vs 0.000547 (comparable). The
sensitivity is concentrated in the CRPS body and in decision metrics: AUVC SD 0.044 vs 0.027 (full), WA-NBC LP SD
0.070 vs 0.020 — roughly 3–4× on holdout value, suggesting the patch encoder's attention heads are more sensitive to
random initialisation in the stress-regime tail than the dilated TCN.
Patch encoder run ids: `0505d547` 1011, `db76c494` 1101, `35a789bf` 1001, `021de2a4` 1111, `de1559e0` 1000, `0a3ef776` 1010.
Panel B uses the event-state mask (see the early-warning section); without it (`ablation_policy_grid_unmasked.csv`,
`auc_unmasked` in `ablation_ranking.csv`) full is 0.358.

### Feature-set ablations on the CV (added 2026-12-10; not yet a paper table)

| Output | Data | Generator |
|---|---|---|
| Per fold and pooled CV: forecast losses, WA-NBC, AUC, AUPRC, recall and false alerts at r = 0.1 | `SL/data/ablation_cv/{tallies,per_run,per_fold}.csv` | `SL/compute_ablation_cv.py --exp <experiment>` |

Runs: `scripts/run_ablations_cv.sh` (`cv_forecaster_exceedance.py`), full / core features / no liquidity shape /
price only on the six seeds of `tab:scqf_ablation` (1011 1101 1001 1111 1000 1010), reference hyper-parameters,
batch 200 for no liquidity shape and price only as in the holdout ablation; fixed 15 bp folds, paper rule (raw
exceedance probability, event-state mask, simple prior). Experiment `earlywarning_ablations_cv_2026-12-09`
(5 h 58 min on the T4) has fold-level losses only; the calm / stressed split needs the per-origin
`cv/test_loss_paths.parquet` written since 2026-12-10, i.e. the rerun `earlywarning_ablations_cv_stress_2026-12-10`
(start with `EXP=earlywarning_ablations_cv_stress_2026-12-10 bash scripts/run_ablations_cv.sh`).
The csvs currently hold the 2026-12-09 runs.

Key numbers (2026-12-09 runs, pooled CV, mean over 6 seeds; % change vs full, positive = worse loss):

| Variant | CRPS | twCRPS | QL 1% | QL 99% | WA-NBC (range) | seeds below full | recall / FA per month at 0.1 |
|---|---|---|---|---|---|---|---|
| Full | 1.4735 | 0.2595 | 0.1858 | 0.1585 | 0.465 (0.439-0.509) | | 0.56 / 1.18 |
| Core features | -0.1 | +0.9 | +0.6 | +2.1 | 0.454 (0.411-0.482) | 4/6 | 0.54 / 1.11 |
| No liquidity shape | +1.2 | -2.2 | -0.1 | -1.1 | 0.414 (0.380-0.450) | 5/6 | 0.44 / 1.12 |
| Price only | +1.6 | -1.9 | +1.5 | -2.0 | 0.408 (0.371-0.422) | 6/6 | 0.44 / 0.87 |

Same direction as the holdout (core ~ full; dropping the liquidity shape lowers WA-NBC through recall), about half
the size (holdout -26 / -27%, CV -11 / -12%); fold 2 carries most of the gap. twCRPS improves without the liquidity
shape on all six seeds (holdout: +1.0 / +1.3%, not significant). Batch size is confounded with the feature set
(batch 20 for full and core, 200 for the other two); the 3-seed batch-20 runs below show no gap.

Early warning in the ablation table is evaluated on the holdout only (5 eligible events); the CV folds were not
rerun for the ablation variants (see the CV section above). Exception: the CV pool experiment (`lightning_logs/earlywarning_pool_15bps_2026-11-19`)
has core-feature runs with the full-model settings (`fc_core_seed{1233,7,42}`). Scored like the paper's CV row,
CV WA-NBC simple is 0.328 [0.279, 0.378] for core vs 0.322 [0.280, 0.354] for full, and 0.341 [0.325, 0.364] for
price only (`fc_price_only_seed{1233,7,42}`, batch 20, not 200 as in the holdout ablation). These three are without the
event-state mask, use the cost-loss prior before the 2026-12-07 change (hourly-close L, see below), were not rerun and
are not in a paper table.

The manuscript currently contains an older hand-edited version (`tab:ablation`); a standalone copy is in
`stablecoin-depeg-forecast/comparison_nn_vs_arima/angel_ablation_study/ablation_table_manuscript.tex`. Use
`SL/tables/scqf_ablation.tex` instead. The older calm/stressed table without intervals
(`angel_ablation_study/stress_vs_calm.tex`) is superseded by `SL/tables/scqf_ablation_stress.tex`.
The working generated table with 3 sub-groups (probabilistic head / architecture / feature set) and patch encoder is
`stablecoin-depeg-forecast/comparison_nn_vs_arima/angel_ablation_study/ablation_paper_table.tex`; generator is
`stablecoin-depeg-forecast/tables/angel_ablation_paper_table.py`. Underlying data for patch encoder:
`horizon_metrics.csv`, `summary_long.csv`, `test_loss_paths.parquet`, `loss_path_block_bootstrap.csv`,
`early_warning/ablation_ew_seeds.csv` updated 2026-12-02 by `add_patch_encoder.py`.

## Early warning: value and WA-NBC

| Paper table / figure | File | Data | Generator |
|---|---|---|---|
| WA-NBC of every model, CV and holdout (`tab:wanbc`) | `SL/tables/wanbc.tex` | `SL/data/paper/wanbc.csv` (also LP prior, V(0.1), seed ranges) | `SL/compute_value_curves.py` |
| Value curves (standard and lead-time-aware), for plotting | n/a (figure to be drawn) | `SL/data/paper/value_curves.csv` (every run), `value_curves_summary.csv` (mean / min / max over seeds) | same |
| Decision curves V(r), 2024 CV and holdout, with the cost-loss weights (SCQF, TimeXer, Kumo, GARCH-t) | `SL/figures/paper/warning_decision_curves.{png,pdf}` | `SL/data/paper/value_curves_summary.csv`, `SL/data/simple_cost_loss_weights.csv` | `SL/figure_decision_curves.py` |
| Cost-loss prior (weights of WA-NBC) | n/a | `SL/data/simple_cost_loss_weights.csv`; inputs `SL/data/cost_loss_sims.csv` (events), `SL/data/event_swaps.parquet` (swap prices in the event windows) | `SL/compute_simple_cost_loss_prior.py`; swaps from `SL/fetch_event_swaps.py` (Uniswap V3 subgraph, needs `GRAPH_API_KEY`) |

Upstream of these: `SL/compute_results.py` (`cv`, `holdout`, `policy` stages) and `SL/compute_calibrated.py`
(`SL/data/calibrated_policy_grid.csv`). Rebuild order: `compute_results.py {cv,holdout,policy}` ->
`compute_calibrated.py` -> `compute_simple_cost_loss_prior.py` -> `compute_ablation_ew.py` ->
`compute_value_curves.py`, `figure_decision_curves.py`, `compute_ablation_table.py` (about 10 min in total).

**Loss L of the cost-loss prior (changed 2026-12-07).** r = c / E[L], with L the loss a timely warning avoids on each
of the 35 pool 15 bp onsets before the holdout. L was the peak |deviation| of the pool's *hourly close* in the onset
hour and the 24 h after it, which misses intra-hour extremes. It is now the peak of the pool's *minute close* (price
after the last swap of each minute, from the swaps of the event windows; the swaps' last price of each hour equals
the panel's hourly close exactly). Not the hourly high/low or single swaps: on the 0.01% pool these are set by swaps
through empty ticks that are arbitraged back within the minute (lows of 0.12-0.6, single-swap peaks up to 71,000 bp);
requiring the deviation to hold for two consecutive minutes changes mean L only from 73.0 to 67.6 bp. Mean L 58.9 ->
73.0 bp (excl. USDC 2023-03 23.2 -> 30.1), median 17.1 -> 20.5; the mean rises mostly through USDC 2023-03
(1,274 -> 1,533 bp) and 2022-11 (141 -> 277). Mean r under the prior 0.126 -> 0.103. Every WA-NBC simple value was
recomputed; the LP prior (vault PnL, not the peak) is unchanged. Rankings are unchanged except on the holdout, where
TimeXer passes Kumo (2nd / 3rd) and TiDE passes GARCH-t (4th / 5th); Kumo is the only model whose WA-NBC falls.

**Event-state mask (all early-warning numbers since 2026-11-30).** For every model, and for the ablation variants,
no alert is issued at an hour where |d| >= 15 bp at any hour in [t-23, t]. The paper's argument: the task is to warn
of new onsets (the exit decision); during an event and its 24 h reset window the breach is public and a further
breach would not be a new onset. The rule uses only past prices and has no fitted parameter (a fitted version,
logit p = logit s + b * recent, gave b of about -4 to -10, i.e. the same rule, and did worse on the CV). It is applied
after calibration, in `policy_tallies` of `SL/compute_calibrated.py` (`MASK_HOURS = 24`, `recent_breach`). The
probability rule is unchanged: raw for the forecasters, Platt for the classifiers. Unmasked results, for an
appendix, are in `SL/data/calibrated_policy_grid_unmasked.csv`, `SL/data/ablation/ablation_policy_grid_unmasked.csv`
and `SL/data/paper/wanbc_unmasked.csv`; they equal the numbers before the change exactly. `calibrated_brier.csv` is
computed on the unmasked scores. The mask was chosen after seeing CV and holdout results; say so in the paper.
ARIMA (probability about 0.76 at every hour) drops from 0.000 to -0.136 / -0.163: unmasked it alerted constantly in a
single episode; the mask splits that episode into many.
`SL/data/cv_summary.csv`, `holdout_summary.csv`, `cv_policy_r0p1_*` and `holdout_policy_r0p1.csv` (from
`compute_results.py`, not in a paper table) were not rerun and are unmasked; `simple_cost_loss_wanbc.csv` (not in a
paper table) is a by-product of `compute_simple_cost_loss_prior.py`.

Key numbers (WA-NBC, simple prior, holdout / CV, six seeds; unmasked in brackets): SCQF 0.384 / 0.465
(0.358 / 0.399), TimeXer 0.140 / 0.225, Kumo 0.081 / 0.087, TiDE 0.070 / 0.147, GARCH-t 0.055 / 0.315,
XGBoost -0.012 / 0.101, CatBoost -0.040 / 0.079, TabICL -0.051 / 0.045, LightGBM -0.058 / 0.033, random forest
-0.107 / 0.080, ARIMA -0.127 / -0.106, SCQF classifier (CV only) 0.019. Holdout ranking unchanged from three
seeds; on the CV XGBoost moves from 7th to 5th, Kumo 5th -> 6th, random forest 8th -> 7th, CatBoost 6th -> 8th
(all within 0.02 of each other). Three seeds (until 2026-12-11): SCQF 0.398 / 0.452 (0.374 / 0.383),
TimeXer 0.098 / 0.249, Kumo 0.083 / 0.108, TiDE 0.057 / 0.155, XGBoost -0.012 / 0.093, CatBoost -0.043 / 0.096,
TabICL -0.060 / 0.037, LightGBM -0.105 / 0.025, random forest -0.115 / 0.087.
Before the 2026-12-07 change of L: SCQF 0.354 / 0.418 (0.314 / 0.322), Kumo 0.095 / 0.103, TimeXer 0.043 / 0.233,
GARCH-t 0.031 / 0.281, TiDE 0.020 / 0.115.

## Early warning: onset-threshold sensitivity (added 2026-12-09)

| Paper table / figure | File | Data | Generator |
|---|---|---|---|
| WA-NBC at a 10 bp event threshold, same layout as `tab:wanbc` (`tab:wanbc_10bp`, appendix) | `SL/tables/wanbc_10bp.tex` | `SL/data/threshold_sensitivity/wanbc.csv` (all thresholds 10, 12, 15, 18, 20; also V(0.1) and the fixed 15 bp prior) | `SL/compute_threshold_sensitivity.py` |
| WA-NBC against the threshold, CV and holdout, every model (not yet in the paper) | `SL/figures/threshold_sensitivity_wanbc.{png,pdf}` | same | `SL/threshold_sensitivity.ipynb` (also rank tables, Kendall tau vs 15 bp, CV vs holdout) |
| Cost-loss prior per threshold | n/a | `SL/data/threshold_sensitivity/{loss,prior_weights}.csv`; swaps in `SL/data/threshold_sensitivity/swaps.parquet` | `SL/compute_threshold_sensitivity.py`; swaps from `SL/fetch_event_swaps.py --thresholds 10 12 15 18 20` |

**Design.** Only the event definition moves: onsets of |d| >= k (24 h reset), the 2-24 h timely-warning target,
the classifiers' Platt map, the event-state mask, and both cost-loss priors (simple and excl. USDC, refitted on the
pre-holdout onsets at k with the same minute-close L and sample period as the 15 bp prior). Fixed: the CV folds (placed by
the 15 bp onsets, `cv_earlywarning.py --fold_threshold 15`), lead window, alert reset and decision rule.
Forecasters are not retrained: their exceedance probability is read at k from the same predictive distributions;
on the holdout from the stored quantile grids, on the CV from refits of the paper's runs that store it at
10-20 bp (`--extra_thresholds`; the refits' 15 bp WA-NBC is within 0.002 of the paper's). Classifiers (trees,
TabICL, SCQF classifier) are retrained at every k with the paper's settings; Kumo at 10 bp only, in its Quantlet 8
pipeline (`cv_model_comparison.py --fold_threshold 15`, `kumo_native_holdout_seeds.py --threshold 10`, stage `kumo`
of the run script; outputs in Quantlet 8 `lightning_logs/kumo_threshold_sens_2026-12-09/` and
`artifacts/kumo_context_design_holdout/holdout_predictions_native_t10_seed*.parquet`). At k = 15 the
script reproduces `tab:wanbc` exactly (all three columns, both periods) for every model that was not refitted, and
checks it on every run. Runs: `scripts/run_threshold_sensitivity.sh {cpu,gpu}` (about 3 h on a T4, restartable),
output in `lightning_logs/earlywarning_threshold_sens_2026-12-09/`. Evaluation about 25 min.

Events (CV / holdout): 10 bp 36 / 15, 12 bp 29 / 8, 15 bp 18 / 5, 18 bp 10 / 2, 20 bp 9 / 1. Mean L of the prior
46.7 / 52.5 / 73.0 / 124.9 / 146.8 bp, mean r 0.147 / 0.136 / 0.103 / 0.077 / 0.069.

Key numbers (WA-NBC simple, own prior; CV / holdout): SCQF ranks 1st on both at 10, 12 and 15 bp: 0.418 / 0.329
at 10 bp (next: GARCH-t 0.374 on the CV, TiDE 0.146 on the holdout), 0.410 / 0.378 at 12 bp (TiDE 0.264 / 0.239).
At 18 and 20 bp SCQF is 2nd / 3rd on the CV (0.153 / 0.091 vs GARCH-t 0.213 / 0.131) and 1st on the holdout
(0.680 / 0.672, but 2 and 1 events). Retrained classifiers: at most 0.215 on the CV (10 bp), <= 0.002 on the
holdout at every threshold. Kumo at 10 bp: 0.202 / -0.449; its holdout probabilities run higher than on the CV
(mean 0.153 vs 0.130), so the CV-fitted Platt map over-alerts (61-123 false alerts at r = 0.1-0.2, 3-7 of 15 events). Kendall tau of the model ranking vs 15 bp: CV 0.56 / 0.64 / 0.45 / -0.05, holdout
0.69 / 0.73 / 0.58 / 0.45 (10 / 12 / 18 / 20 bp). SCQF's rank is the same with the fixed 15 bp prior.

## Not covered here

LP vault backtest tables (`14. LP vault backtest/paper/generated/`, from `paper_tables.py`) and the early-warning
classifier CV tables of Section 8 (e.g. `tab:cv_model_alpha_results`, `tab:ablation_15_kumo_tabular`) were not changed
in this update.
