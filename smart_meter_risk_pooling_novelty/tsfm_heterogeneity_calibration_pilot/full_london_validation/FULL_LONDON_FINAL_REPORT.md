# Full-London validation of dual-layer adaptive calibration (M12) for probabilistic household load forecasts

*Final report, 12 December 2026. Every number comes from completed runs on IBEX; nothing is projected. Tables are in
`full_london_validation/tables/` (T01–T22, CSV + Markdown), figures in `full_london_validation/figures/`
(Fig. 1–15, vector PDF, each with its plotted data in `figures/data/`). The 200-household report
(`final_validation/FINAL_REPORT.pdf`) has the same section logic; §16 maps the two.*

## 1. Summary

**Question.** The 200-household London study found that M12 (global split conformal → state-localised Layer A →
per-household online Layer B) gives efficient, household- and state-calibrated intervals on top of any point or
quantile forecaster. Does this survive when **every eligible London household** (3,957–3,965 per window, ≈ 20× more)
is forecast, combined, calibrated and evaluated, with the same windows, methods, grids, thresholds and Holm families?

**Design.** Six confirmatory windows (w0, w1, w3, w4, w5, w7), 90 % primary, 80 % secondary, 60 % sensitivity.
Config A (persistence temperature) is primary; Config B (realised, oracle temperature — the configuration of the
original study) is a labelled sensitivity. All global and cluster models were already trained on all households, so
no forecaster was refitted; the missing pieces (Chronos-2 / TimesFM-2.5 for the other households, AdaptV pools on the
full population, N-HiTS L-ft per household) were generated with the unchanged scripts. Calibration used an exact
parallel engine that reproduces the stored 200-household outputs bitwise (IMPLEMENTATION_EQUIVALENCE_AUDIT.md).
**Full London is not an independent external validation**: it shares windows and the 200 households with the
original study. SSEN remains the independent validation. London is in the pretraining corpora of both FMs.

**Main findings (Config A unless stated).**

1. **M12 keeps its advantage on 6 of the 7 primary Track I backbones** (T21 F1/F2, Fig. 3). Against global + online
   correction (M03) the interval-score (IS) ratio is 0.892–0.984 (median 0.967), with lower household RMSCE
   (−0.2 to −0.5 pp) and much lower worst-decile state error (SCE_max −3 to −7 pp); against global conformal (M01)
   0.889–0.979, RMSCE −0.9 to −1.4 pp. Coverage stays within 0.2 pp of nominal for every core method.
2. **The one reversal is F05 (Ridge Local) and it is caused by a single household-window.** On F05, M12 has an IS
   17 % worse than M03 (CI 1.115–1.238). Excluding household MAC002612 in window w0 (1 of 23,768 household-windows),
   the ratio is 0.964; M12 is better for 87 % of household-windows (median ratio 0.947; T20b). The primary result
   stays a failure; the exclusion is a labelled post-hoc diagnostic. It exposes a real robustness gap of Layer A: an
   extreme point forecast drives a very wide localised interval.
3. **A and B are still complementary** (T09, Fig. 2). B alone (M03 vs M01) improves household calibration on 7/7
   (RMSCE −0.7 to −1.0 pp) but barely changes IS (0.984–0.997). A alone (M09 vs M01) lowers SCE_max by 2.5–5 pp but
   *raises* household RMSCE on 6/7 (+0.3 to +1.4 pp) and its IS gain is smaller than at N = 200 (median 0.987 vs
   0.960). Adding B to A (M12 vs M09) helps on 7/7. Only the combination is consistently good.
4. **The scale effect is an evaluation-population effect, not a calibration effect** (T20, Fig. 11). Scored on the
   original 200 households, the full-population calibration reproduces the 200-household results (e.g. M12 vs M03:
   F03 0.950 vs 0.955, AV-P6 0.966 vs 0.967, F05 0.950 vs 0.954). Nested N = 200 → 500 → 1000 → 2000 moves the M12
   ratios by ≤ 0.011. The full population is harder (heavier tail of badly forecast households), and that is where
   the small erosion comes from.
5. **Competitiveness (RQ4).** M12 meets the rule against ACI, AgACI, PID, PID-SC, CQR and conditional conformal on
   6/7 (F05 fails throughout), and against PID on 7/7. **Conditional conformal + B is the closest competitor: 5/7 at
   90 %, 4/7 at 80 %** (200 subset: 6/7). Its IS gap to M12 is small (median 0.983) and it is the only baseline whose
   state calibration (SCE_max) is close to M12's.
6. **Native FM intervals (RQ3).** Layer B fixes native under-coverage (Chronos-2 86.5 → 89.8 %, TimesFM-2.5 81.4 →
   89.9 % at 90 %; RMSCE −3.5 / −8.4 pp). M12 then removes most of the remaining state error (SCE_max 1.9 → 0.2 pp on
   Chronos-2). But **on Chronos-2 the IS gain is negligible** (M12 vs native + B 0.996; M12 vs M03 0.998, not met at
   90 %), exactly as in the 200-household study: Chronos-2 native intervals leave little room in IS. On TimesFM-2.5
   M12 vs native + B is 0.942 at 90 % (an 80 % base for 90 % construction) and 0.977 at 80 %.
7. **AdaptV and FMs (RQ5)** (T05, T06, Fig. 1). Adding the two FMs to the conventional pool lowers AdaptV nMSE by
   10 % (P6 vs P0, ratio 0.899); adding N-HiTS to P0 lowers it by 5.5 % (P2), but adds nothing once the FMs are in
   (P7 vs P6 1.0007). But AdaptV(P6) is only **0.35 % better than TimesFM-2.5 alone** (0.9965; household
   win rate 51 %) and **1.4 % worse than the Chronos-2 quantile-average point** (1.014). AdaptV(P6) puts 80 % of its
   weight on the two FMs (T07). AdaptV does not beat the strongest single FM point forecast.
8. **Partial pooling is still not useful (T12).** M14 vs M12: IS 0.995 median (statistically below 1 on most
   backbones but above the 0.99 threshold), met on 1/7 (F05 only, where pooling damps the outlier).
9. **Energy decisions (T15).** Provisioning at the M12 τ-quantile is 1–3 % cheaper than at AgACI / M01 / M03 / ACI /
   PID (median over backbones), 7–8 % cheaper than CQR, 6–14 % cheaper than PID-SC, and 15–120 % cheaper than
   provisioning at the point forecast. M14 is 0.3 % cheaper than M12 at τ = 0.9 and 0.95 (CIs exclude 0).
10. **Computation (RQ6, T18, Fig. 12).** About 4,000 households is routine on CPU nodes. Layer A at fixed
    hyper-parameters costs ≈ 200 s wall per window with 16–24 workers (≈ 1 ms per household-day), Layer B < 0.2 s;
    the full final-validation method set per backbone and window takes about 1 h wall (up to 13 h with all ablations). Cost grows linearly in N.
    The whole study used ≈ 28,000 CPU-hours and ≈ 12 GPU-hours.
11. **Robustness.** Config A and B give the same decision on 95 % of backbone × contrast cells (T17). Block length
    3/7/14 days and the two-way household × day bootstrap leave the IS conclusions unchanged; RMSCE differences have
    a bootstrap bias that makes basic CIs exclude the point estimate in many cells (T16; known from the 200 study).
12. **Representativeness (RQ7, T20c).** The original 200 were representative in mean consumption, variability,
    profiles, peak share, residual scale, disagreement and cluster shares (|SMD| ≤ 0.12; percentile among 1,000 random
    subsets 29–82). They missed the **extreme tail** of forecast error: mean F05 nMSE 1.03 in the subset vs 1.50 in
    the population (medians close).

**Bottom line.** Full London *confirms* the core claims (M12 > M03/M01/online/adaptive baselines on point backbones;
B fixes household calibration; A fixes state calibration and efficiency; pooling not needed) on 6/7 primary
backbones, with effect sizes very close to N = 200. It *weakens* two claims: (i) robustness to every backbone — one
extreme household breaks Layer A on a local linear model; (ii) the margin over conditional conformal + B, which is
smaller at full scale. It *confirms* the negative findings: no IS gain on Chronos-2 native intervals, and AdaptV does
not beat the best FM point forecast.

## 2. What is new relative to the 200-household study

| Item | 200-household study | Full London |
|---|---|---|
| Households per window | 200 | 3,957–3,965 (all eligible) |
| Forecasts | cached for 200 | FM inference, AdaptV pools, N-HiTS L-ft generated for all; stage-1 global models unchanged (already fitted on all) |
| Temperature | realised (oracle) | Config A persistence (primary) + Config B realised (sensitivity) |
| Calibration code | serial | exact parallel engine over (day, slot) units; bitwise reproduction of stored outputs |
| Separation of effects | – | evaluation population, calibration population, nested N |
| Inference | B = 1000 main | B = 2000 main (L = 7), L = 3/14 and two-way B = 5000 |

No method, grid, feature, selection rule or threshold was changed after seeing full-London results.

## 3. Data, protocol and population (T01–T03)

- London smart-meter panel, 3,976 households in the file; eligible per window (original live mask): 3,965, 3,963,
  3,959, 3,957, 3,963, 3,961 (11–19 excluded). First test dates 1 May – 27 Nov 2013. 84 training, 28 validation,
  28 test days; day-ahead, 48 half-hours; interval days 8–55 of the 56-day calibration span, tuning on days 14–27,
  test on days 28–55.
- Backbones (T03): Track I point-based F01, F03, F05, F07a, F08, AV-P0, AV-P6 (primary), F07m, AV-P3 (secondary),
  N-HiTS block F06, AV-P2, AV-P7 (Config B only); Track II native C2N, TFN. F07a is the Chronos-2 quantile-average
  point, not an exact predictive mean.
- Cache audit (T02, CACHE_REUSE_AUDIT.md): 2,410 preserved files checksummed before and after; **all unchanged**
  (`results/manifest_compare.csv`).

## 4. Implementation and equivalence (IMPLEMENTATION_EQUIVALENCE_AUDIT.md)

- The only computational change is parallel execution of the identical per-(day, slot) Layer A body in forked
  workers with BLAS threads = 1. Test 1: 6/6 tasks bitwise identical to the stored 200-household `raw` and `fv`
  arrays, identical selected hyper-parameters (two JSON tuning scores differ in the last digit from BLAS
  summation order). Test 2: AdaptV P0/P6 rebuilt on the full panel reproduces the FM pilot's full-panel pools bitwise
  (80 files). Test 3: FM inference for the 200 households is identical to the 200-household caches in 10 of 12
  model × window cases; the other two differ by ≤ 3.5e-4 (Chronos-2 w0) and ≤ 0.016 (TimesFM-2.5 w3) because they ran
  on different GPUs; the test MSEs agree to 6 digits.
- No approximation (subsampling, ANN, altered bandwidths) was used. K = 256 centroids on ≤ 20,000 state vectors is a
  fixed constant of the method and was not changed, so centroids are fitted on a smaller share of states at full N.

## 5. Point accuracy and AdaptV (T05–T07, Fig. 1, Fig. 9)

| Forecast (Config A, mean household nMSE) | nMSE | nMAE |
|---|---|---|
| lin:Global / lin:Local / lgbm:Global / lgbm:K4 / lgbm:Local | 1.030 / 1.124 / 0.893 / 0.888 / 1.452 | 0.917 / 0.932 / 0.851 / 0.852 / 0.974 |
| AdaptV(P0) | 0.812 | 0.816 |
| Chronos-2 median / TimesFM-2.5 median | 0.771 / 0.733 | 0.680 / 0.734 |
| AdaptV(P3) (FMs only) / AdaptV(P6) (mixed) | 0.732 / 0.730 | 0.712 / 0.718 |

Pairwise (T06; geometric mean over windows, block bootstrap L = 7, B = 2000, Holm):
- (1) AdaptV(P0) vs the validation-selected conventional single: 0.868 [0.865, 0.870].
- (3) AdaptV(P6) vs AdaptV(P0): 0.899 [0.898, 0.901] — the FMs carry a 10 % gain.
- (6a/6b) AdaptV(P3) vs Chronos-2 median 0.949, vs TimesFM-2.5 0.999.
- (8a) AdaptV(P6) vs TimesFM-2.5: **0.9965** [0.9956, 0.9981]; household win rate 0.51, date win rate 0.79.
- (7a) AdaptV(P6) vs Chronos-2 quantile-average: **1.014** [1.013, 1.016] — the quantile-average point beats AdaptV.
- (9a/10a) The validation-selected and hindsight-best P6 candidate are both TimesFM-2.5, so these equal (8a).
- Config B gives the same picture (AdaptV(P6) vs TimesFM-2.5 0.9957).
- N-HiTS pools (P2, P7, Config B only): see §5a.

Family weights (T07, Fig. 9): AdaptV(P0) puts 74 % on LightGBM (92 % of households majority-LightGBM); AdaptV(P6)
puts 80 % on the two FMs (household 5–95 % range 0.68–0.91; 99.4 % of households majority-FM), 15 % on LightGBM and
5 % on Ridge. Weights are stable across windows and slots.

### 5a. N-HiTS (deep-learning) candidates, Config B

| Config B, mean household nMSE | nMSE | nMAE |
|---|---|---|
| N-HiTS Global (frozen G, seed 0) / N-HiTS L-ft (per household, seed 0) | 0.874 / 0.937 | 0.775 / 0.820 |
| AdaptV(P0) / AdaptV(P2) = P0 + 2 N-HiTS | 0.808 / 0.763 | 0.811 / 0.759 |
| AdaptV(P6) / AdaptV(P7) = P6 + 2 N-HiTS | 0.730 / 0.730 | 0.718 / 0.717 |

- (2) AdaptV(P2) vs AdaptV(P0): 0.945 [0.944, 0.948] — N-HiTS adds 5.5 % on top of the conventional pool.
- (4) AdaptV(P7) vs AdaptV(P2): 0.957 — the FMs still add 4.3 % on top of conventional + N-HiTS.
- (5) AdaptV(P7) vs AdaptV(P6): **1.0007** [1.0006, 1.0008] — once the FMs are in, N-HiTS adds nothing (slightly
  worse; household win rate 0.42).
- (7b/8b) AdaptV(P7) vs Chronos-2 quantile-average 1.014, vs TimesFM-2.5 0.9964: same conclusion as for P6.
- N-HiTS L-ft per household is worse than the frozen global N-HiTS at full scale (0.937 vs 0.874).

## 6. Main comparison: M12 vs global, online and advanced baselines (T08, T10, T21, Fig. 3, Fig. 4)

Config A, 90 %, 7 primary Track I backbones (backbone-groups meeting the frozen rule / harm):

| Contrast | Full London met | IS ratio median (range) | dRMSCE pp median | dSCE_max pp median | 200 subset met |
|---|---|---|---|---|---|
| M12 vs M03 | 6/7 (F05 harm) | 0.967 (0.892–1.167) | −0.27 | −4.37 | 7/7 |
| M12 vs M01 | 6/7 (F05 harm) | 0.960 (0.889–1.149) | −1.11 | −4.08 | 7/7 |
| M12 vs ACI (M05) | 6/7 | 0.960 | −0.83 | −4.11 | 7/7 |
| M12 vs AgACI | 6/7 | 0.959 | −0.42 | −3.96 | 7/7 |
| M12 vs PID (M06) | 7/7 | 0.922 | −0.23 | −3.17 | 7/7 |
| M12 vs PID-SC | 6/7 | 0.841 | −0.04 | −4.33 | 7/7 |
| M12 vs CQR (M07) | 6/7 | 0.954 | −4.11 | −3.97 | 7/7 |
| M12 vs conditional conformal (CC) | 6/7 | 0.968 | −2.26 | −0.25 | 7/7 |
| M12 vs CC + B | **5/7** (F05, AV-P0) | 0.983 (0.912–1.212) | −0.21 | −0.01 | 6/7 |

- At 80 % the counts are the same or better (M12 vs M01 7/7, vs ACI 7/7) except CC + B (4/7).
- PID and PID-SC intervals are much less efficient at full scale than on the 200 subset (M12/PID-SC IS ratio
  0.57–1.03, median 0.84, vs 0.80–0.92 at N = 200; M12/PID 0.64–0.95 vs 0.89–0.99): their online updates produce very
  wide intervals for some of the extra households. This instability, not a better M12, drives most of that gap.
- CQR keeps an oracle-temperature LightGBM quantile base in both configs (favours CQR).
- Track II and the N-HiTS block: M12 vs M03 met on TFN, F06, AV-P2, AV-P7; not on C2N.

## 7. Conditional calibration (Fig. 5–7, T15c)

- Coverage by disagreement decile (Fig. 5): M01 and M03 under-cover the top disagreement deciles (≈ 84 %) and
  over-cover the bottom ones; M09 and M12 are much flatter (within ≈ 1–2 pp) at both N = 200 and full scale.
- Width (Fig. 6): M12 widens with forecast level, disagreement, ramp and volatility; M01/M03 widths are nearly flat.
- Household coverage (Fig. 7): M03 and M12 tighten the household distribution around 90 %; M09 and M01 have the
  widest. Dotted (original 200 within the full calibration) and solid (all households) curves almost coincide.
  Cumulative RMSCE over test days was not recomputed (needs per-day household arrays; the per-household totals in
  Fig. 7 carry the same information at day 28).
- Forecast-time risk strata (T15c, median over primary backbones, 90 %): coverage in the top disagreement decile is
  M01 84.3 %, M03 84.0 %, AgACI 84.4 %, CC + B 88.6 %, M09 92.7 %, M12 91.2 %; top forecast level M01 83.9 %,
  M03 83.6 %, M12 88.0 %; top forecast ramp M01 82.3 %, M03 81.7 %, M12 86.1 %. M12 removes most, not all, of the
  under-coverage in high-level and high-ramp periods. Morning and evening peaks are within 0.2 pp for every method.

## 8. Native foundation-model intervals (T13, T13b, Fig. 8)

| Config A | level | M00 native cov / RMSCE / SCE_max / IS | M04 native + B | M12 |
|---|---|---|---|---|
| Chronos-2 | 90 % | 86.5 % / 4.80 / 5.10 / 3.044 | 89.8 % / 1.28 / 1.87 / 3.045 | 89.9 % / 1.73 / 0.16 / 3.032 |
| Chronos-2 | 80 % | 75.2 % / 6.41 / 8.20 / 2.327 | 79.8 % / 1.37 / 3.80 / 2.332 | 79.9 % / 2.52 / 0.27 / 2.319 |
| TimesFM-2.5 | 90 %* | 81.4 % / 9.11 / 14.2 / 3.771 | 89.9 % / 0.73 / 3.45 / 3.436 | 90.0 % / 1.43 / 0.51 / 3.237 |
| TimesFM-2.5 | 80 % | 81.4 % / 3.34 / 4.20 / 2.514 | 79.8 % / 1.70 / 5.74 / 2.505 | 80.1 % / 2.30 / 0.80 / 2.448 |

\* TimesFM's 0.1–0.9 pair is its native 80 % interval; at 90 % it is an 80 % base for 90 % construction.

- B on native intervals (M04 vs M00) is met on both FMs at all levels (RMSCE −1.6 to −8.4 pp).
- M12 vs M04 is met on both FMs, but by SCE_max and (for TimesFM) IS; household RMSCE is 0.4–1.8 pp *worse* than
  native + B, because Layer A trades a little household calibration for state calibration.
- **Chronos-2: no material IS gain from any calibration** (all IS ratios 0.994–1.003). Calibration repairs coverage
  and state calibration, not efficiency. Crossing frequency of the native Chronos-2 quantiles: 0.13–0.23 % of
  forecasts (TimesFM 0).

## 9. Ablations (T09, T11, T12, Fig. 2, Fig. 10)

**Four-arm ablation (90 %, Config A, 7 primary backbones):** M09 vs M01 5/7 met (household RMSCE point estimate
worse on 6/7; RMSCE harm flagged on 7/7 by the basic CI, see §13 on bias), M03 vs M01 7/7, M12 vs M03 6/7, M12 vs M09 7/7, M12 vs M01 6/7, M14 vs M12 1/7.
The pattern "A improves state calibration and IS but worsens household calibration; B repairs household calibration;
both together balance" is reproduced at full scale (Fig. 2). Layer A's *IS* contribution on its own is weaker on the
full population (median M09/M01 0.987 vs 0.960 at N = 200); scored on the 200 households it is 0.956–0.967 again, so
the difference is the harder households.

**Disagreement (T11; 5 ablation backbones, 90 %).** Adding disagreement d to (level, scale) with B: met on 4/5 (not
C2N), IS ratio ≈ 0.998 (tiny) but SCE_max −1.5 pp median; adding d to level only with B: 2/5. At N = 200 the counts
were 4/5 and 1/5. **Disagreement adds state-calibration information beyond level and scale at large N, but almost no
IS**; its value is in the worst-state error, not in average efficiency.

**Kernel vs linear conditional (M12 vs CC + B):** 7/11 across all Track I + II backbones at full scale (11/14 at
N = 200); IS median 0.983.

**Pooling (T12):** M14 vs M12 met on 1/7 (F05) at 90 %, 0/7 at 80 %; median IS 0.995–0.997. Heterogeneity-aware
shrinkage was not rerun (outside the final London scope).

**Feedback latency (T14a):** one extra day of delay changes M12 by ≤ 0.5 % IS and ≤ 0.08 pp RMSCE; M12 still beats
M03 under lag 2 on F03, F07a, AV-P6 (not C2N), with or without η re-selection.

**Cold start (T14b, T14c).** The cold-start simulation was run at full scale (`flv_cold.py`, a path-only copy of the
original `fv_cold.py`, on the parallel engine). Setup:
- 30 % of households (7,131 target household-windows) are masked to D ∈ {0, 1, 3, 7, 14, 28} days of own feedback
  before the test period, or "none" (unseen);
- backbones C2N and AV-P6, 6 windows, 90 %;
- the same target-household cluster bootstrap as the 200-household T12 (`flv_cold_analysis.py`, path-only copy).

(A first submission was cancelled after 16 minutes because squeue's MM:SS elapsed time was misread as hours; the rerun
took 45–87 min per task, ≤ 12.6 GB per worker. Earlier versions of this report wrongly said it exceeded the time limit.)

| Contrast (target RMSCE, pp) | 200 households | Full London |
|---|---|---|
| H9 primary M14 vs M03, C2N | not met at any D (−0.09 to +0.02) | not met; small significant harm at h = 28 for D = 0…28 (+0.07 to +0.10) |
| H9 primary M14 vs M03, AV-P6, h = 7 | met for all D (−0.7 to −1.3) | met only for unseen (−1.10); D = 0…28 −0.3 to −0.8, not met (IS guardrail) |
| H9 primary M14 vs M03, AV-P6, h = 28 | met for D = 14, 28, none | met only for unseen (−1.11) |
| M12 vs M03, C2N | significant harm (+0.15 to +0.27) | mostly significant harm, smaller (−0.01 to +0.18) |
| M12 vs M03, AV-P6 | met for most D at h = 7; unseen met | −0.2 to −0.6 for D = 0…28, not met (IS guardrail); unseen met (−1.10, IS 0.928) |
| M03 vs M01 (Layer B), both | met for most D | met for most D (C2N −0.3 to −0.8; AV-P6 −0.4 to −1.0) |

- **Why AV-P6 no longer meets the rule:** the IS guardrail fails. Pooled over windows, the IS ratio of M12 vs M03 for
  D = 0…28 is 0.989–1.042 (200 households: 0.914–0.964).
- **The same single household drives this.** MAC002612 in window w0, the household behind the F05 failure, is a
  target there and accounts for 107 % of M12's excess Winkler score in that window at D = 0. Without it the pooled
  ratio is 0.957–0.968 for every D and horizon (M14: 0.964–0.972), and at D = 0 (28 days) M12 beats M03 for 90–95 % of
  targets in every window. This diagnosis is post hoc; the primary result stands as "not met".
- **Unseen households:** M12 and M14 gain 1.1 pp RMSCE and 7 % IS over M03 at full N (200 households: 1.3 pp).
- **Conclusion.** Cold-start conclusions are unchanged for C2N: H9 is not supported, and Layer A slightly hurts
  short-history households. For AV-P6, the RMSCE gains for short-history households persist in size, but they no
  longer pass the IS guardrail because of one household. H9 is therefore **not supported at full scale** except for
  unseen households (weakened from "partially supported").

## 10. Scalability (RQ6; T18, T19, Fig. 11, Fig. 12, COMPUTATIONAL_SCALABILITY_REPORT.md)

- **Calibration vs N (nested, forecasts fixed, Config A, 90 %).** M12 vs M03 IS ratio across N = 200, 500, 1000,
  2000, all: F03 0.955, 0.947, 0.954, 0.958, 0.967; F07a 0.892, 0.891, 0.891, 0.893, 0.892; AV-P6 0.968, 0.966,
  0.967, 0.966, 0.974; C2N 1.000, 0.999, 0.999, 0.998, 0.998. Decisions are identical at every N (met on F03, F07a,
  AV-P6; not on C2N). Calibration does not degrade with more calibration households; the small change at "all" is
  the evaluation population (§11).
- **Cost.** Layer A at fixed (τ, λ): 13, 28, 57, 127, 198 s wall per window for N = 200 … all (≈ 1.0–1.4 ms per
  household-day with 16–24 workers); Layer B 0.004–0.17 s; global conformal 2–40 s; the level-only grid (A1) 91–1,186 s.
  A run_cell (tuning grids) takes 1.3 h median (10–90 %: 0.7–3.2 h) and an fv_cell (all methods) 1.1 h median
  (0.3–3.3 h) per backbone-window at full N; the original-scope runs with the full method set or all ablations
  (AV-P6, F07a at 90 %) take up to 13 h. Peak RSS ≤ 23 GB parent, ≤ 24 GB per worker at full N. Whole study: ≈ 27,200 CPU-h calibration (A + B),
  ≈ 900 CPU-h nested, ≈ 7 GPU-h FM inference (12 jobs), ≈ 5 GPU-h N-HiTS (A100).
- Deployment cost for M12 alone (fixed hyper-parameters, daily update) is ≈ 3–4 CPU-minutes per window for 4,000
  households — computationally trivial relative to forecasting.

## 11. Original 200 vs full London: separating the effects (T20, T20b, T20c, Fig. 15)

| M12 vs M03, 90 %, IS ratio | orig. 200 (B) | full B on 200 | full B | nested 200 (A) | full A on 200 | full A |
|---|---|---|---|---|---|---|
| F01 | 0.942 | 0.932 | 0.946 | – | 0.935 | 0.950 |
| F03 | 0.955 | 0.952 | 0.965 | 0.955 | 0.950 | 0.967 |
| F05 | 0.954 | 0.950 | 1.127 | – | 0.950 | 1.167 |
| F07a | 0.892 | 0.887 | 0.890 | 0.892 | 0.888 | 0.892 |
| AV-P0 | 0.962 | 0.962 | 0.984 | – | 0.964 | 0.984 |
| AV-P6 | 0.967 | 0.966 | 0.974 | 0.968 | 0.966 | 0.974 |
| C2N | 1.000 | 0.998 | 0.998 | 1.000 | 0.998 | 0.998 |

- **Calibration population** (orig. 200 → full B on 200; nested 200 A → full A on 200): changes ≤ 0.01. Calibrating
  on 4,000 households instead of 200 does not change how well the 200 are calibrated.
- **Evaluation population** (full B on 200 → full B): this is where the ratios move (+0.01–0.02 on most backbones,
  +0.18 on F05).
- **Global-model retraining:** zero by construction (all global models were trained on all households already).
- **AdaptV population:** AV-P0 / AV-P6 calibration results on the 200 are within 0.002 of the 200-household study
  even though AdaptV was rebuilt on the full population (Config B).
- **F05 diagnosis (T20b):** household MAC002612 in w0 accounts for more than the whole excess (121 %); without it
  M12/M03 = 0.964 (A) / 0.956 (B). The next nine most influential household-windows together move the ratio by only
  a further 0.01. Primary results are unchanged; this is a robustness weakness of Layer A with very poor local
  point forecasts, not a scale effect.
- **Representativeness (T20c, RQ7).** All 17 descriptors have |SMD| ≤ 0.12 and the subset mean lies between the
  29th and 82nd percentile of 1,000 random 200-household subsets; no KS rejection at 0.05 after accounting for
  102 tests (min p 0.014). Mean forecast-error descriptors are lower in the subset because the population has a
  heavier tail (e.g. F05 nMSE mean 1.03 vs 1.50; F07a 0.72 vs 0.72). Five further random 200-household subsets were
  not run (priority 11; budget used for completing Configs A and B).

## 12. Energy decisions (T15, Fig. 13)

Provisioning at the M12 τ-quantile vs other arms (ratio arm / M12 of mean scaled pinball loss, median over the 7
primary backbones, Config A; > 1 = M12 cheaper):

| τ | M01 | M03 | M09 | ACI | AgACI | PID | PID-SC | CQR | CC + B | M14 | point |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.95 | 1.026 | 1.023 | 1.004 | 1.026 | 1.030 | 1.026 | 1.141 | 1.079 | 1.017 | 0.996 | 2.222 |
| 0.90 | 1.021 | 1.017 | 1.001 | 1.022 | 1.021 | 1.022 | 1.117 | 1.066 | 1.007 | 0.997 | 1.531 |
| 0.80 | 1.025 | 1.020 | 1.002 | 1.023 | 1.022 | 1.029 | 1.065 | – | 1.004 | 0.998 | 1.146 |

- M12 is cheaper than every global, online and adaptive baseline on 6–7 of 7 backbones (paired CIs). The exception is
  F05 at τ = 0.95, where M03, CC + B and PID are 0.9–1.2 % cheaper (the same outlier).
- M14 (pooling) is marginally cheaper than M12 (0.2–0.4 %, CI excluding 0 on 6/7 at τ ≥ 0.9). This is the only
  place where pooling shows a measurable benefit, and it is below any practical threshold.
- In forecast-time high-risk strata M12 under-covers by 0–4 pp (top disagreement +1.2, top level −2.0, top ramp
  −3.9 pp) where M01/M03 under-cover by 6–8 pp (T15c).
- The loss is a scaled pinball loss of a stylised provisioning rule; no monetary saving is claimed.

## 13. Statistical robustness (T16, STATISTICAL_INFERENCE_AUDIT.md)

- Main analysis: paired moving-block bootstrap over test days, L = 7, B = 2000, blocks shared by all households and
  methods of a window, windows independent; Holm within backbone × level × metric over the 35-comparison list.
- IS conclusions are insensitive to L = 3, 7, 14 and to the two-way household × day bootstrap (B = 5000): for
  M12 vs M03 the basic CI excludes 1 on 17/18 backbone-levels for L = 3, 7, 14 and 15/18 for the two-way scheme.
- RMSCE differences carry a bootstrap bias (RMSCE is recomputed in each resample and is not linear): the basic CI
  excludes the point estimate in many cells (e.g. M12 vs M03, L = 7: contains it in 2/18). Percentile and basic
  CIs then disagree in location; conclusions based on RMSCE use the frozen rule (basic CI), and the bias is reported.
  Realised RMSCE is a property of the realised coverage, not a measure of conditional-distribution accuracy.
- More households narrow household-level noise but not date-level uncertainty; CIs at full N are only modestly
  narrower than at N = 200.

## 14. Temperature (T17, Fig. 14, DATA_LEAKAGE_AUDIT.md)

- Config B (oracle temperature) improves conventional point accuracy slightly (lgbm:Global nMSE 0.888 vs 0.893;
  AdaptV(P0) 0.808 vs 0.812) and leaves FM forecasts unchanged (they use no temperature).
- Calibration conclusions are the same under A and B in 95 % of backbone × contrast × level cells; the F05
  reversal is present in both (1.167 A, 1.127 B).

## 15. Final assessment (the 13 questions)

1. **Does M12 improve interval score at full scale?** Yes on 6/7 primary Track I backbones (IS −1.6 to −10.8 % vs M03,
   −2.1 to −11.1 % vs M01), on TimesFM-2.5 and on the three N-HiTS backbones; not on Chronos-2 native intervals (≈ 0 %),
   and not on F05 (+17 %) because of one household-window.
2. **Does A keep its contribution with B included?** Yes: M12 vs M03 is met on 6/7 and mainly through SCE_max
   (−2 to −7 pp) and IS; A's IS contribution is somewhat smaller on the full population than at N = 200.
3. **Does B repair A's individual calibration?** Yes: M09 worsens household RMSCE on 6/7, M12 vs M09 improves it
   on 7/7 (−1.3 to −2.3 pp), and M12 ends with the lowest household RMSCE of the four arms (Fig. 2).
4. **Competitive with advanced baselines?** Yes against ACI, AgACI, PID, PID-SC and CQR (6–7/7). Conditional
   conformal + B is close (5/7 at 90 %, 4/7 at 80 %; IS median 0.983) and is the main competitor.
5. **Does disagreement add information?** For state calibration yes (SCE_max −1.5 pp, met 4/5); for IS hardly
   (≈ 0.2 %). Unchanged from N = 200.
6. **Is partial pooling more useful at large N?** No. M14 vs M12: 1/7 (90 %), 0/7 (80 %); IS 0.995; energy loss
   0.3 % lower — statistically detectable, practically negligible.
7. **Does it improve native FM intervals?** Coverage and state calibration yes (both FMs); efficiency yes for
   TimesFM-2.5 (−6 % vs native + B at 90 %, −2 % at 80 %), no for Chronos-2.
8. **Does AdaptV beat the strongest FM?** No. AdaptV(P6) is 0.35 % better than TimesFM-2.5 median (51 % household
   win rate) and 1.4 % worse than the Chronos-2 quantile-average point; its gain over conventional pools is the FMs.
9. **Were the 200-household results representative?** For calibration effects, yes: scored on the same 200, the
   full calibration reproduces them (≤ 0.01), and nested N does not move them. The 200 were not representative of
   the extreme forecast-error tail, which is where F05 breaks.
10. **Is ~4,000 households computationally manageable?** Yes: M12 deployment ≈ minutes per window on one node;
    the full research grid ≈ 28,000 CPU-h on a shared cluster; linear scaling, ≈ 24 GB per worker.
11. **Robust to the temperature and inference audits?** Yes for IS and SCE conclusions; RMSCE CIs carry a
    documented bootstrap bias.
12. **Strengthened / weakened / unchanged.** Strengthened: B's role, A's state-calibration role, M12 over online and
    adaptive conformal baselines, irrelevance of pooling, linear computational scaling, representativeness of the
    subset for calibration effects. Weakened: "on every backbone" (F05 outlier), margin over conditional conformal
    + B, PID-type baselines look much worse but for a reason (instability) that should be stated; cold start for AV-P6
    (H9 now met only for unseen households, again because of MAC002612). Unchanged: no IS
    gain on Chronos-2 native intervals; AdaptV does not beat the best FM point; disagreement mainly helps state
    calibration.
13. **Enough to strengthen the Applied Energy manuscript?** Yes, as a scale-up section with honest caveats: it turns
    "200 households" into "all ≈ 4,000 London households with the same conclusions on 6/7 backbones", adds a
    separation of evaluation vs calibration population effects and a measured cost curve, and exposes one failure
    mode that the paper should state. It does not replace SSEN as the independent validation and must not be
    described as external.

## 16. Correspondence with the 200-household report

| 200-household FINAL_REPORT section | Full-London section / table |
|---|---|
| §3 data | §3, T01–T03 |
| §6 main comparison (T04, T06) | §6, T08, T10 |
| §7 conditional calibration | §7, Fig. 5–7 |
| §8 native FM (T05) | §8, T13 |
| §9 ablations (T07–T10) | §9, T09, T11, T12, T14a |
| §11 cold start (T12) | §9 cold start, T14b, T14c |
| §12 SSEN external (T13) | not rerun; T22 / Fig. 15 cross-dataset |
| §13 decisions (T14) | §12, T15 |
| §14 robustness (T15) | §13–14, T16–T17 |
| §16 compute (T16) | §10, T18–T19 |

## 17. Limitations

- Not independent: same windows and (for 200) same households as the original London study; London is in the FM
  pretraining corpora; the eligibility mask uses test-period availability (inherited).
- CQR keeps an oracle-temperature quantile base; N-HiTS is Config B only and seed 0 only at full scale.
- Restricted (200-household) re-scoring cannot recompute SCE_max (stratum arrays are household-aggregated).
- Separation (b) used Config A nested runs instead of Config B (protocol §10) — a documented deviation; Config B
  restricted results (full B on 200) give the same conclusion.
- Five further random 200-household subsets were not run.
- Cumulative-RMSCE-over-days curves were not recomputed.
- Cold-start H9 at full scale is met only for unseen households; for AV-P6 one household breaks the IS guardrail
  (post-hoc diagnosis).

## 18. Deliverables

FULL_LONDON_VALIDATION_PROTOCOL.md, CACHE_REUSE_AUDIT.md, IMPLEMENTATION_EQUIVALENCE_AUDIT.md,
EXPERIMENT_COMPLETION_STATUS.md, EXECUTIVE_SUMMARY.md, STATISTICAL_INFERENCE_AUDIT.md, DATA_LEAKAGE_AUDIT.md,
COMPUTATIONAL_SCALABILITY_REPORT.md, METHOD_COMPONENT_DECISIONS.md, PUBLICATION_READINESS.md; `tables/` (T01–T22),
`figures/` (Fig. 1–15 + data), `scripts/`, `configs/`, `results/` (aggregates; large arrays stay on IBEX);
FULL_LONDON_MANUSCRIPT_PACKAGE.zip, FULL_LONDON_ALL_PDF_FIGURES.zip, APPLIED_ENERGY_OVERLEAF_FULL_LONDON_READY.zip.

## 19. Figures

Vector PDFs are in `figures/`; plotted data in `figures/data/`; PNG copies below are for this report only.

**Figure 1.** Point accuracy (mean household nMSE) of candidates, AdaptV pools and FM point forecasts.

![Figure 1](figures/png/Fig01_point_accuracy.png)

**Figure 2.** Four-arm ablation (M01, M09 = A, M03 = B, M12 = A + B): original 200 vs full London.

![Figure 2](figures/png/Fig02_four_arm_ablation.png)

**Figure 3.** Forest plots: IS ratio of M12 vs M03 and M01 at 90 % (95 % basic CIs).

![Figure 3](figures/png/Fig03_forest_m12.png)

**Figure 4.** M12 vs advanced baselines (ACI, AgACI, PID, PID-SC, CQR, CC, CC + B).

![Figure 4](figures/png/Fig04_m12_vs_advanced.png)

**Figure 5.** Coverage by disagreement decile, original 200 vs full London.

![Figure 5](figures/png/Fig05_coverage_by_disagreement.png)

**Figure 6.** Interval width across forecast-time states (AV-P6, 90 %).

![Figure 6](figures/png/Fig06_width_by_state.png)

**Figure 7.** Household coverage distributions.

![Figure 7](figures/png/Fig07_household_coverage.png)

**Figure 8.** Native FM intervals, raw vs calibrated.

![Figure 8](figures/png/Fig08_native_fm.png)

**Figure 9.** AdaptV family weights.

![Figure 9](figures/png/Fig09_family_weights.png)

**Figure 10.** State-feature ablations.

![Figure 10](figures/png/Fig10_feature_ablation.png)

**Figure 11.** Calibration vs N (nested subsets).

![Figure 11](figures/png/Fig11_calibration_vs_n.png)

**Figure 12.** Runtime and memory vs N (log axes).

![Figure 12](figures/png/Fig12_runtime_memory.png)

**Figure 13.** Energy provisioning loss and risk strata.

![Figure 13](figures/png/Fig13_energy_risk.png)

**Figure 14.** Temperature configuration (A vs B).

![Figure 14](figures/png/Fig14_temperature.png)

**Figure 15.** Cross-dataset comparison (London 200, full London, Ausgrid, SSEN).

![Figure 15](figures/png/Fig15_cross_dataset.png)
