**Seeds matter.** ANGEL seed 1233 was the lucky one: under NP the full model catches 14 / 13 / 10 of 18 events across
seeds 1233 / 7 / 42 (mean 12.3, V(0.1) 0.45 ± 0.09). Every single-seed row (GARCH-t, ARIMA, TiDE, TimeXer, |d|,
ANGEL without the Uniswap curve / no market) should be read with a ±2-event band. ARIMA, GARCH-t and |d| have no seed
variance (deterministic fits); their uncertainty is the event sample, see the LOFO ranges.

1. **No score dominates on 18 events.** Threshold-free (section 6), the top group is ANGEL core (AUVC 0.277 ± 0.013
   over seeds), |d| now (0.251), ARIMA (0.246), ANGEL price-only (0.242) and ANGEL full (0.227); the leave-one-fold-out
   ranges overlap (≈ 0.20-0.32). Under NP, |d| now is still the best single rule (14/18, V(0.1) 0.59).
2. **ANGEL's distinctive advantage is calibration, not ranking.** ANGEL is the only learned model whose raw
   probability is a usable decision rule with no fitted cutoff: $P\ge0.1$ gives 10/18 at 1.9 false alerts/month,
   $r^*=0.31$, V(0.1) 0.42 in CV and 3/5 at 0.58/month on the holdout. At the same rule Kumo (both contexts) and ARIMA
   produce no value (miscalibrated). After Platt recalibration on the validation block ($P_{cal}\ge0.1$), ANGEL
   full/core (V 0.46) still lead ARIMA (0.36), |d| (0.33) and Kumo price-bin (0.29).
3. **Liquidity information: the Uniswap curve + price ("core") is the robust gain; the full set adds noise.** Over
   3 seeds, core vs price-only: 13.0 vs 11.3 events under NP (core sd 0), V(0.1) 0.51 vs 0.39, AUVC 0.277 vs 0.242,
   $P_{cal}\ge0.1$ V 0.47 vs 0.35. Full vs price-only is small and seed-dependent (12.3 vs 11.3 events, AUVC 0.227 vs
   0.242, equal at raw $P\ge0.1$). On the holdout (6 seeds, paper models) full > price-only on AUVC (0.212 vs 0.189)
   and at raw $P\ge0.1$ / 0.2 (2.8 vs 1.8 / 1.7 vs 0.8 of 5 events), and +5 h lead at matched burden.
4. **Kumo vs ANGEL.** In CV, Kumo price-bin matches ANGEL full under NP (12.3 events, V(0.1) 0.455 vs 0.453) and has
   the best recall at ≤ 1 false alert/month, but its probabilities are unusable as a rule. On the holdout Kumo
   all-rows has the best event operating curve (5/5 at 2 alerts/month, pAUC 0.83) and the best envelope for
   $r\lesssim0.09$, while ANGEL has the larger value area (0.21 vs 0.18) and wins under deployable policies.
5. **Forecast → exceedance beats direct classification.** The same ANGEL backbone trained as an onset classifier has
   V(0.1) ≈ 0; trees and tabular FMs on the full feature set catch 2-8 events. Their price-only versions are better
   (Kumo-Tabular / TabICL catch 13-15 but at 7.8 false alerts/month).
6. **GARCH-t** has the only positive onset BSS (+0.056) and the longest lead (18 h) but is conservative (9/18);
   **TimeXer / TiDE forecasters** trail on every metric.

**For the paper.** Lead with policy-free evidence (value envelope area, event operating curve, LOFO/seed spread),
then the deployable rules ($P\ge r$, $P_{cal}\ge r$, NP) as operating points. The defensible claims are (i) ANGEL is in
the top group on ranking and is the only model whose probabilities are directly actionable, and (ii) the liquidity
curve improves recall/value over price-only across seeds and policies; avoid "ANGEL beats |d|" on this sample.
