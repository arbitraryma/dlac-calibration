# Heterogeneity-aware adaptive calibration of time series foundation models and forecast combinations

*Pilot study report, 10 December 2026.*
* Code, design and logs: `tsfm_heterogeneity_calibration_pilot/`.
* The preregistered design is commit 2080e93, made before any calibration result existed.
* Large arrays stay on IBEX.

## Summary
* **Data and protocol.**
  - 12 held-out cells: 6 rolling windows each of Low Carbon London (200 households) and Ausgrid (298–299
    households).
  - Day-ahead half-hourly forecasts, 84/28/28-day protocol, 90 % primary and 80 % secondary level.
* **Methods compared.** We calibrated:
  - frozen Chronos-2 and TimesFM-2.5 native quantile intervals;
  - residual intervals of Ridge, LightGBM, N-HiTS (development cells only), FM point forecasts and AdaptV
    combinations.
* **Inference.** Paired moving-block bootstrap, Holm correction, thresholds fixed in advance.
* **What works:**
  - **Online per-household correction (Layer B) on top of any base.** It repairs raw FM intervals: raw Chronos-2
    covers 86.4–86.5 % and raw TimesFM 81.4–81.5 %. It also gives the best household calibration
    (H1 met for Chronos-2 in London; TimesFM at 80 % in both datasets).
  - **Kernel localisation on forecast level and between-model disagreement (Layer A).**
    - It removes the strong under-coverage of the plain pooled method in high-disagreement hours (H2, H3 met for
      TimesFM in both datasets).
    - With Layer B it reduces the interval score by 3–13 % for all statistical, ML and FM point backbones and AdaptV
      pools (H7 supported in both datasets at both levels).
* **What does not work:**
  - **Partial pooling of the calibration distribution**, the main new component, adds no practically relevant
    improvement over global calibration with Layer B (H4, H5 and H6 not supported).
  - **The heterogeneity-aware shrinkage intensity** is worse than sample-size-based pooling (H8 not supported, with
    significant harm: +3–6 % interval score).
* **Recommendation.** A parsimonious framework: pooled conformal + Layer A (ŷ, d) + Layer B, with the global
  distribution. Partial pooling and HA shrinkage are not justified by this evidence.

## 1. Study design
See `EXPERIMENT_DESIGN.md` (preregistered), `METHODS.md` (as implemented) and `AUDIT.md` (Stage 0).

* **Cells.**
  - The four cells already inspected in the earlier FM pilot (London w2/w6, Ausgrid w3/w6) were used for
    development only.
  - All hypotheses were decided on the 12 unseen cells. Chronos-2 and TimesFM-2.5 inference for these was run for
    this project (jobs 57585822/57585824, 24 caches, no non-finite outputs, Chronos-2 crossing ≤ 0.3 %).
* **Alignment.** FM realised targets match the data within 2·10⁻⁶ in all 16 cells. The AdaptV rebuild matches
  rpool's stored losses within 3·10⁻⁷ relative.
* **Pretraining overlap.**
  - London Smart Meters is in both FMs' documented pretraining corpora, so London is not a clean zero-shot test.
  - Ausgrid has no documented overlap.
  - No post-cutoff dataset was evaluated; this remains a required future validation.
* **Deviations** (all in `RUN_STATUS.md`):
  1. The infinite-quantile fallback was wired in after the smoke test.
  2. Basic instead of percentile bootstrap CIs for decisions. The percentile intervals were biased for RMSCE; all
     classifications are identical under both CI types and under block lengths 3/7/14.
  3. A scope fix: H1 for TimesFM is tested at 80 % only.
  4. A cold-start masking bug was fixed and the cold start rerun.

**Table 1. Backbones and pools.** `table01_backbones`

| ID            | backbone                                                   | notes                                             | cells     |
|:--------------|:-----------------------------------------------------------|:--------------------------------------------------|:----------|
| F01           | Ridge Global (lin:Global)                                  | stage-1 cache; London uses realised temperature   | all       |
| F02           | Ridge Local                                                | stage-1 cache                                     | pool only |
| F03           | LightGBM Global                                            | stage-1 cache                                     | all       |
| F04           | LightGBM K4 (cluster)                                      | stage-1 cache                                     | pool only |
| F05           | LightGBM Local                                             | stage-1 cache                                     | all       |
| F06           | N-HiTS Global, seed 0                                      | N-HiTS cache                                      | dev only  |
| F07a / F07m   | Chronos-2 quantile-average / median point                  | zero-shot, 84-day context                         | all       |
| F08           | TimesFM-2.5 mean head                                      | zero-shot, 84-day context                         | all       |
| C2N           | Chronos-2 native quantiles (21 levels), Track II           | 90 %: 0.05/0.95; 80 %: 0.1/0.9                    | all       |
| TFN           | TimesFM-2.5 native deciles, Track II                       | 80 %: 0.1/0.9 (also used as non-native 90 % base) | all       |
| AV-P0         | AdaptV on P0 = {Ridge G, Ridge L, LGBM G, LGBM K4, LGBM L} | rpool two-way, V ∈ {3,7,14,28}                    | all       |
| AV-P3         | AdaptV on P3 = {Chronos-2 median, TimesFM-2.5}             |                                                   | all       |
| AV-P6         | AdaptV on P6 = P0 + both FMs                               |                                                   | all       |
| AV-P2 / AV-P7 | AdaptV on P0 + N-HiTS (G, L-ft) / + both FMs               |                                                   | dev only  |

**Table 2. Cells, cache availability and alignment.** `table02_cells`

| dataset   |   window | role         |   N |   N_full |   fm_Z_vs_data_maxabs |   chronos_val_mse |   timesfm_val_mse |   lgbmG_val_mse |   chronos_crossing |
|:----------|---------:|:-------------|----:|---------:|----------------------:|------------------:|------------------:|----------------:|-------------------:|
| london    |        0 | confirmatory | 200 |     3965 |                 0.000 |             0.630 |             0.601 |           0.646 |              0.003 |
| london    |        1 | confirmatory | 200 |     3963 |                 0.000 |             0.604 |             0.569 |           0.619 |              0.003 |
| london    |        2 | dev          | 200 |     3962 |                 0.000 |             0.585 |             0.556 |           0.609 |              0.002 |
| london    |        3 | confirmatory | 200 |     3959 |                 0.000 |             0.619 |             0.588 |           0.648 |              0.002 |
| london    |        4 | confirmatory | 200 |     3957 |                 0.000 |             0.742 |             0.701 |           0.756 |              0.002 |
| london    |        5 | confirmatory | 200 |     3963 |                 0.000 |             1.067 |             1.004 |           1.078 |              0.001 |
| london    |        6 | dev          | 200 |     3963 |                 0.000 |             1.322 |             1.254 |           1.425 |              0.002 |
| london    |        7 | confirmatory | 200 |     3961 |                 0.000 |             1.122 |             1.058 |           1.156 |              0.002 |
| ausgrid   |        0 | confirmatory | 299 |      299 |                 0.000 |             0.403 |             0.388 |           0.423 |              0.002 |
| ausgrid   |        1 | confirmatory | 299 |      299 |                 0.000 |             0.503 |             0.479 |           0.520 |              0.001 |
| ausgrid   |        2 | confirmatory | 299 |      299 |                 0.000 |             1.179 |             1.111 |           1.132 |              0.001 |
| ausgrid   |        3 | dev          | 298 |      298 |                 0.000 |             1.426 |             1.304 |           1.260 |              0.001 |
| ausgrid   |        4 | confirmatory | 298 |      298 |                 0.000 |             0.579 |             0.544 |           0.583 |              0.001 |
| ausgrid   |        5 | confirmatory | 299 |      299 |                 0.000 |             0.564 |             0.535 |           0.591 |              0.002 |
| ausgrid   |        6 | dev          | 299 |      299 |                 0.000 |             0.732 |             0.700 |           0.751 |              0.002 |
| ausgrid   |        7 | confirmatory | 299 |      299 |                 0.000 |             1.216 |             1.151 |           1.244 |              0.003 |

N = evaluation households (London: the FM pilot's 200 stratified households; Ausgrid: all live); N_full = live households in the stage-1 panel. Validation MSE on the standardised scale.

## 2. Main results: foundation models (Track II, native intervals)
![](results/figures/fig02_raw_vs_calibrated.png)

* **Raw intervals.** Chronos-2's native 90 % interval misses mostly below (lower-tail miss 8.1–8.5 % vs 5.0–5.5 %
  above). TimesFM-2.5 has no native 90 % pair; its 80 % pair covers 81.4 %.
* **Layer B on the native interval (M04):**
  - lowers RMSCE from 4.8–4.9 to 1.3–1.5 pp (Chronos-2) and from 9.1–9.2 to 0.7–0.9 pp (TimesFM);
  - puts 99.5–100 % of households within ±5 pp.
* **Cost of M04.** In Ausgrid the Chronos-2 interval score rises by 5.8 % (H1 guardrail failed there). TimesFM's
  interval score is 3.5–7 % worse than the pooled conformal base M01. The online correction buys household
  calibration with width.

**Table 3. Foundation models, native intervals (Track II).** `table03_fm_main`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |    sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|-------:|-------:|--------:|
| london    | C2N        | M00      |  86.470 |     8.500 |     5.020 |   4.890 |    74.750 |  4.580 |  3.015 |   1.890 |
| london    | C2N        | M04      |  89.790 |     5.170 |     5.040 |   1.300 |    99.920 |  1.560 |  3.014 |   1.933 |
| london    | C2N        | M01      |  90.090 |     4.880 |     5.030 |   2.220 |    97.250 |  0.540 |  3.010 |   1.942 |
| london    | C2N        | M03      |  89.950 |     5.030 |     5.030 |   1.580 |    99.080 |  0.410 |  3.010 |   1.942 |
| london    | C2N        | M02      |  89.740 |     5.090 |     5.170 |   1.600 |    98.830 |  0.650 |  3.339 |   2.385 |
| london    | C2N        | M05      |  90.080 |     4.880 |     5.040 |   1.840 |    99.170 |  0.560 |  3.010 |   1.942 |
| london    | C2N        | M06      |  89.850 |     5.060 |     5.090 |   1.410 |    99.670 |  1.650 |  3.014 |   1.934 |
| london    | C2N        | M16      |  90.080 |   nan     |   nan     |   1.840 |   nan     |  0.560 |  3.010 | nan     |
| london    | C2N        | M07      |  90.040 |     4.910 |     5.050 |   2.230 |    97.580 |  0.540 |  3.008 |   1.933 |
| london    | C2N        | M09      |  89.990 |     5.000 |     5.020 |   2.260 |    96.920 |  0.290 |  3.009 |   1.945 |
| london    | C2N        | M12      |  89.980 |     5.010 |     5.010 |   1.750 |    99.080 |  0.250 |  3.008 |   1.947 |
| london    | C2N        | M10      |  90.660 |     4.550 |     4.790 |   1.880 |    99.080 |  1.080 |  3.010 |   1.996 |
| london    | C2N        | M11      |  90.750 |     4.530 |     4.720 |   1.970 |    98.750 |  1.180 |  3.006 |   2.006 |
| london    | C2N        | M14      |  90.450 |     4.800 |     4.750 |   1.560 |    99.580 |  0.830 |  3.006 |   2.002 |
| london    | C2N        | M15      |  90.830 |     4.340 |     4.830 |   1.850 |    99.580 |  1.340 |  3.116 |   2.128 |
| london    | C2N        | EBq      |  90.690 |     4.460 |     4.850 |   1.820 |    99.250 |  1.030 |  3.107 |   2.112 |
| london    | TFN        | M00      |  81.390 |     7.950 |    10.660 |   9.160 |    10.080 | 14.010 |  3.743 |   1.245 |
| london    | TFN        | M04      |  89.900 |     5.020 |     5.070 |   0.720 |   100.000 |  3.170 |  3.398 |   2.078 |
| london    | TFN        | M01      |  90.060 |     4.950 |     4.990 |   2.510 |    94.750 |  3.080 |  3.284 |   1.979 |
| london    | TFN        | M03      |  89.910 |     5.100 |     5.000 |   1.360 |    99.500 |  3.230 |  3.273 |   1.995 |
| london    | TFN        | M02      |  89.720 |     5.170 |     5.120 |   1.520 |    99.420 |  1.970 |  3.644 |   2.587 |
| london    | TFN        | M05      |  90.070 |     4.880 |     5.050 |   1.760 |    98.670 |  2.920 |  3.281 |   1.987 |
| london    | TFN        | M06      |  90.410 |     4.860 |     4.740 |   1.790 |    98.830 |  2.770 |  3.295 |   1.966 |
| london    | TFN        | M16      |  90.070 |   nan     |   nan     |   1.760 |   nan     |  2.920 |  3.281 | nan     |
| london    | TFN        | M07      |  90.050 |     4.950 |     5.000 |   2.920 |    90.830 |  5.120 |  3.358 |   1.958 |
| london    | TFN        | M09      |  90.170 |     4.930 |     4.900 |   2.850 |    92.580 |  0.390 |  3.234 |   2.028 |
| london    | TFN        | M12      |  89.990 |     5.030 |     4.980 |   1.400 |    99.580 |  0.670 |  3.218 |   2.023 |
| london    | TFN        | M10      |  90.880 |     4.480 |     4.640 |   1.840 |    98.670 |  1.880 |  3.347 |   2.239 |
| london    | TFN        | M11      |  91.520 |     4.130 |     4.350 |   2.720 |    94.170 |  1.760 |  3.208 |   2.139 |
| london    | TFN        | M14      |  90.310 |     5.010 |     4.670 |   1.270 |    99.750 |  0.940 |  3.193 |   2.081 |
| london    | TFN        | M15      |  92.060 |     3.610 |     4.330 |   2.570 |    98.080 |  2.520 |  3.365 |   2.366 |
| london    | TFN        | EBq      |  91.420 |     4.010 |     4.570 |   2.170 |    99.330 |  1.950 |  3.306 |   2.236 |
| ausgrid   | C2N        | M00      |  86.400 |     8.120 |     5.480 |   4.830 |    74.180 |  4.330 |  3.178 |   1.850 |
| ausgrid   | C2N        | M04      |  89.510 |     5.320 |     5.170 |   1.480 |    99.500 |  1.010 |  3.363 |   2.173 |
| ausgrid   | C2N        | M01      |  89.800 |     5.020 |     5.180 |   2.210 |    97.430 |  0.770 |  3.193 |   2.004 |
| ausgrid   | C2N        | M03      |  89.760 |     5.080 |     5.170 |   1.710 |    98.880 |  0.710 |  3.193 |   2.006 |
| ausgrid   | C2N        | M02      |  88.920 |     5.570 |     5.510 |   2.020 |    97.550 |  1.370 |  3.914 |   2.878 |
| ausgrid   | C2N        | M05      |  89.830 |     5.000 |     5.170 |   1.930 |    98.270 |  0.730 |  3.193 |   2.006 |
| ausgrid   | C2N        | M06      |  89.620 |     5.000 |     5.370 |   1.580 |    99.270 |  1.040 |  3.247 |   2.033 |
| ausgrid   | C2N        | M16      |  89.830 |   nan     |   nan     |   1.930 |   nan     |  0.730 |  3.193 | nan     |
| ausgrid   | C2N        | M07      |  89.750 |     5.040 |     5.210 |   2.590 |    96.430 |  1.880 |  3.180 |   1.963 |
| ausgrid   | C2N        | M09      |  89.890 |     5.000 |     5.110 |   2.140 |    97.380 |  0.480 |  3.165 |   2.005 |
| ausgrid   | C2N        | M12      |  89.870 |     5.020 |     5.110 |   1.880 |    98.490 |  0.500 |  3.165 |   2.006 |
| ausgrid   | C2N        | M10      |  90.420 |     4.700 |     4.880 |   1.850 |    98.880 |  0.600 |  3.193 |   2.080 |
| ausgrid   | C2N        | M11      |  90.890 |     4.470 |     4.650 |   2.080 |    98.830 |  0.970 |  3.169 |   2.099 |
| ausgrid   | C2N        | M14      |  90.550 |     4.770 |     4.680 |   1.680 |    99.440 |  0.760 |  3.168 |   2.093 |
| ausgrid   | C2N        | M15      |  91.240 |     4.070 |     4.700 |   2.320 |    98.830 |  1.550 |  3.313 |   2.243 |
| ausgrid   | C2N        | EBq      |  90.470 |     4.560 |     4.970 |   2.110 |    98.770 |  0.720 |  3.236 |   2.100 |
| ausgrid   | TFN        | M00      |  81.480 |     7.060 |    11.460 |   9.110 |    11.320 | 17.290 |  4.077 |   1.213 |
| ausgrid   | TFN        | M04      |  89.820 |     5.030 |     5.160 |   0.860 |   100.000 |  4.740 |  3.738 |   2.403 |
| ausgrid   | TFN        | M01      |  89.820 |     5.010 |     5.170 |   2.280 |    96.930 |  5.400 |  3.490 |   2.054 |
| ausgrid   | TFN        | M03      |  89.790 |     5.090 |     5.120 |   1.520 |    99.720 |  5.390 |  3.479 |   2.082 |
| ausgrid   | TFN        | M02      |  89.240 |     5.410 |     5.360 |   1.770 |    98.610 |  3.350 |  4.027 |   2.891 |
| ausgrid   | TFN        | M05      |  89.910 |     4.940 |     5.150 |   1.740 |    99.000 |  5.040 |  3.486 |   2.077 |
| ausgrid   | TFN        | M06      |  89.620 |     5.060 |     5.320 |   1.750 |    98.440 |  5.770 |  3.496 |   2.046 |
| ausgrid   | TFN        | M16      |  89.910 |   nan     |   nan     |   1.740 |   nan     |  5.040 |  3.486 | nan     |
| ausgrid   | TFN        | M07      |  89.750 |     5.020 |     5.230 |   3.130 |    89.350 |  8.720 |  3.639 |   1.993 |
| ausgrid   | TFN        | M09      |  90.260 |     4.770 |     4.970 |   2.660 |    95.320 |  0.940 |  3.372 |   2.115 |
| ausgrid   | TFN        | M12      |  89.980 |     5.010 |     5.010 |   1.640 |    99.390 |  0.630 |  3.360 |   2.112 |
| ausgrid   | TFN        | M10      |  90.730 |     4.500 |     4.770 |   1.810 |    99.110 |  3.140 |  3.471 |   2.254 |
| ausgrid   | TFN        | M11      |  91.570 |     4.020 |     4.410 |   2.660 |    95.650 |  2.210 |  3.432 |   2.302 |
| ausgrid   | TFN        | M14      |  90.320 |     4.990 |     4.700 |   1.390 |    99.670 |  1.170 |  3.421 |   2.246 |
| ausgrid   | TFN        | M15      |  91.600 |     3.830 |     4.570 |   2.490 |    97.880 |  2.840 |  3.533 |   2.358 |
| ausgrid   | TFN        | EBq      |  90.800 |     4.320 |     4.890 |   2.180 |    98.440 |  2.160 |  3.439 |   2.184 |

Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units). TimesFM M00/M04 at 90 % use its 80 % pair (no native 90 % pair).

**Table 3. Foundation models, native intervals (Track II) (b).** `table03b_fm_main_80`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |   sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|------:|-------:|--------:|
| london    | C2N        | M00      |  75.040 |    14.690 |    10.260 |   6.620 |    58.920 | 7.790 |  2.307 |   1.291 |
| london    | C2N        | M04      |  79.790 |    10.030 |    10.180 |   1.410 |    99.670 | 3.550 |  2.311 |   1.346 |
| london    | C2N        | M01      |  80.160 |     9.840 |    10.010 |   3.050 |    91.580 | 1.360 |  2.304 |   1.341 |
| london    | C2N        | M03      |  80.010 |     9.970 |    10.020 |   2.310 |    97.580 | 1.340 |  2.304 |   1.341 |
| london    | C2N        | M02      |  80.590 |     9.600 |     9.810 |   1.880 |    98.580 | 1.450 |  2.474 |   1.604 |
| london    | C2N        | M05      |  80.090 |     9.870 |    10.040 |   2.530 |    94.920 | 1.370 |  2.304 |   1.340 |
| london    | C2N        | M06      |  79.840 |    10.030 |    10.130 |   1.740 |    98.920 | 3.570 |  2.310 |   1.347 |
| london    | C2N        | M16      |  80.090 |   nan     |   nan     |   2.530 |   nan     | 1.370 |  2.304 | nan     |
| london    | C2N        | M07      |  80.130 |     9.850 |    10.020 |   3.110 |    90.420 | 0.550 |  2.303 |   1.329 |
| london    | C2N        | M09      |  79.980 |    10.020 |    10.000 |   3.140 |    90.920 | 0.880 |  2.303 |   1.344 |
| london    | C2N        | M12      |  79.980 |    10.020 |    10.000 |   2.710 |    95.080 | 0.860 |  2.303 |   1.344 |
| london    | C2N        | M10      |  80.790 |     9.460 |     9.750 |   2.500 |    95.170 | 1.650 |  2.312 |   1.385 |
| london    | C2N        | M11      |  80.860 |     9.500 |     9.640 |   2.710 |    94.000 | 1.650 |  2.303 |   1.377 |
| london    | C2N        | M14      |  80.610 |     9.680 |     9.720 |   2.210 |    96.830 | 1.410 |  2.303 |   1.375 |
| london    | C2N        | M15      |  80.990 |     9.130 |     9.880 |   2.410 |    96.670 | 2.140 |  2.343 |   1.420 |
| london    | C2N        | EBq      |  80.920 |     9.230 |     9.850 |   2.430 |    96.580 | 1.890 |  2.343 |   1.421 |
| london    | TFN        | M00      |  81.390 |     7.950 |    10.660 |   3.410 |    87.080 | 4.010 |  2.494 |   1.245 |
| london    | TFN        | M04      |  79.800 |     9.880 |    10.330 |   1.680 |    99.080 | 5.530 |  2.483 |   1.262 |
| london    | TFN        | M01      |  80.080 |     9.850 |    10.060 |   4.850 |    85.250 | 5.380 |  2.467 |   1.327 |
| london    | TFN        | M03      |  80.120 |     9.830 |    10.040 |   2.110 |    97.500 | 4.820 |  2.464 |   1.326 |
| london    | TFN        | M02      |  80.510 |     9.680 |     9.810 |   2.230 |    96.500 | 1.670 |  2.630 |   1.685 |
| london    | TFN        | M05      |  80.220 |     9.640 |    10.140 |   2.890 |    94.080 | 4.680 |  2.466 |   1.325 |
| london    | TFN        | M06      |  80.250 |     9.870 |     9.880 |   1.840 |    98.420 | 4.920 |  2.490 |   1.312 |
| london    | TFN        | M16      |  80.220 |   nan     |   nan     |   2.890 |   nan     | 4.680 |  2.466 | nan     |
| london    | TFN        | M07      |  80.040 |     9.890 |    10.070 |   5.100 |    84.830 | 4.880 |  2.474 |   1.329 |
| london    | TFN        | M09      |  80.030 |    10.010 |     9.960 |   4.630 |    82.250 | 1.780 |  2.438 |   1.369 |
| london    | TFN        | M12      |  80.170 |     9.830 |     9.990 |   2.300 |    96.580 | 1.430 |  2.434 |   1.366 |
| london    | TFN        | M10      |  81.200 |     9.190 |     9.600 |   2.900 |    92.750 | 2.490 |  2.463 |   1.442 |
| london    | TFN        | M11      |  81.730 |     8.940 |     9.330 |   3.640 |    83.920 | 2.500 |  2.421 |   1.418 |
| london    | TFN        | M14      |  80.270 |     9.930 |     9.800 |   1.610 |    99.330 | 1.470 |  2.423 |   1.383 |
| london    | TFN        | M15      |  83.410 |     7.730 |     8.870 |   4.110 |    76.500 | 4.720 |  2.494 |   1.571 |
| london    | TFN        | EBq      |  82.760 |     8.180 |     9.060 |   3.660 |    84.580 | 4.100 |  2.476 |   1.531 |
| ausgrid   | C2N        | M00      |  75.360 |    13.880 |    10.750 |   6.010 |    60.350 | 5.980 |  2.401 |   1.243 |
| ausgrid   | C2N        | M04      |  79.510 |    10.240 |    10.250 |   1.610 |    99.270 | 1.600 |  2.487 |   1.430 |
| ausgrid   | C2N        | M01      |  79.850 |     9.980 |    10.160 |   2.790 |    93.810 | 1.190 |  2.404 |   1.346 |
| ausgrid   | C2N        | M03      |  79.750 |    10.090 |    10.160 |   2.270 |    96.370 | 1.080 |  2.404 |   1.346 |
| ausgrid   | C2N        | M02      |  79.850 |    10.030 |    10.120 |   1.790 |    98.940 | 0.740 |  2.854 |   1.935 |
| ausgrid   | C2N        | M05      |  79.800 |    10.020 |    10.190 |   2.450 |    96.100 | 1.220 |  2.404 |   1.346 |
| ausgrid   | C2N        | M06      |  79.560 |    10.010 |    10.420 |   1.720 |    98.880 | 1.510 |  2.445 |   1.379 |
| ausgrid   | C2N        | M16      |  79.800 |   nan     |   nan     |   2.450 |   nan     | 1.220 |  2.404 | nan     |
| ausgrid   | C2N        | M07      |  79.770 |    10.030 |    10.200 |   3.090 |    90.240 | 2.360 |  2.402 |   1.316 |
| ausgrid   | C2N        | M09      |  79.830 |    10.030 |    10.150 |   2.780 |    93.420 | 0.690 |  2.395 |   1.351 |
| ausgrid   | C2N        | M12      |  79.790 |    10.060 |    10.150 |   2.460 |    95.820 | 0.700 |  2.395 |   1.352 |
| ausgrid   | C2N        | M10      |  80.440 |     9.680 |     9.880 |   2.420 |    96.150 | 0.880 |  2.404 |   1.384 |
| ausgrid   | C2N        | M11      |  80.850 |     9.470 |     9.680 |   2.700 |    93.590 | 1.040 |  2.395 |   1.395 |
| ausgrid   | C2N        | M14      |  80.500 |     9.760 |     9.730 |   2.250 |    96.650 | 0.640 |  2.395 |   1.391 |
| ausgrid   | C2N        | M15      |  82.700 |     8.050 |     9.250 |   3.570 |    84.100 | 2.980 |  2.517 |   1.589 |
| ausgrid   | C2N        | EBq      |  81.840 |     8.630 |     9.520 |   3.010 |    92.020 | 2.280 |  2.476 |   1.507 |
| ausgrid   | TFN        | M00      |  81.480 |     7.060 |    11.460 |   3.540 |    86.170 | 7.290 |  2.645 |   1.213 |
| ausgrid   | TFN        | M04      |  79.180 |     9.910 |    10.910 |   2.080 |    97.710 | 9.050 |  2.614 |   1.238 |
| ausgrid   | TFN        | M01      |  79.770 |    10.090 |    10.130 |   5.150 |    82.380 | 8.280 |  2.592 |   1.335 |
| ausgrid   | TFN        | M03      |  79.980 |     9.980 |    10.040 |   2.820 |    95.370 | 7.650 |  2.589 |   1.347 |
| ausgrid   | TFN        | M02      |  80.000 |    10.140 |     9.860 |   2.200 |    97.100 | 3.140 |  2.760 |   1.770 |
| ausgrid   | TFN        | M05      |  80.190 |     9.690 |    10.120 |   2.900 |    93.640 | 7.180 |  2.591 |   1.353 |
| ausgrid   | TFN        | M06      |  79.790 |     9.910 |    10.290 |   2.020 |    97.490 | 8.040 |  2.657 |   1.379 |
| ausgrid   | TFN        | M16      |  80.190 |   nan     |   nan     |   2.900 |   nan     | 7.180 |  2.591 | nan     |
| ausgrid   | TFN        | M07      |  79.760 |    10.070 |    10.180 |   6.270 |    83.660 | 7.370 |  2.617 |   1.323 |
| ausgrid   | TFN        | M09      |  80.110 |     9.890 |    10.000 |   4.630 |    81.150 | 1.710 |  2.528 |   1.410 |
| ausgrid   | TFN        | M12      |  80.090 |     9.910 |    10.010 |   2.400 |    96.260 | 1.620 |  2.526 |   1.408 |
| ausgrid   | TFN        | M10      |  80.940 |     9.430 |     9.630 |   3.040 |    91.300 | 5.120 |  2.571 |   1.450 |
| ausgrid   | TFN        | M11      |  81.550 |     9.050 |     9.400 |   3.880 |    82.880 | 3.190 |  2.511 |   1.463 |
| ausgrid   | TFN        | M14      |  80.250 |     9.970 |     9.780 |   1.820 |    98.440 | 1.910 |  2.513 |   1.436 |
| ausgrid   | TFN        | M15      |  83.170 |     7.810 |     9.020 |   4.120 |    76.020 | 5.160 |  2.608 |   1.615 |
| ausgrid   | TFN        | EBq      |  82.280 |     8.370 |     9.350 |   3.530 |    86.730 | 4.520 |  2.563 |   1.527 |

Pooled over the 12 held-out cells, 80 % (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

![](results/figures/fig03_household_coverage.png)

## 3. State-dependent calibration: Layer A
![](results/figures/fig04_coverage_by_disagreement.png)

* **TimesFM under pooled conformal (M01).** Coverage falls to 84.6–86.9 % in the top disagreement decile, and the
  raw interval to 72.8–76.0 %.
* **Layer A fixes this for TimesFM.** Localising on (ν, d, ŷ) with the fitted scale (M09) reduces the worst-decile
  error from 5.4 to 0.9 pp (Ausgrid) and from 3.1 to 0.4 pp (London), and the interval score by 1.6–3.4 %.
* **Chronos-2 needs no localisation.** It is already state-calibrated under M01 (worst decile ≤ 0.8 pp).
* **Ablation (Table 6):**
  - Localising on (d, ŷ) alone (A3) achieves almost the whole state-calibration gain.
  - Native width ν alone (A6) achieves less: SCE 3.0/1.7 vs 0.6/0.4 pp for A3 on TimesFM.
  - Error-scale modelling without localisation (A2, S-fit) does not fix state calibration.
  - So kernel localisation, not the scale model, is the active ingredient.
* **Feature CQR** on (ν, d) is a weaker alternative: SCE 1.7–2.0 pp for TimesFM.

![](results/figures/fig05_coverage_by_native_uncertainty.png)
![](results/figures/fig07_nu_d_heatmaps.png)

**Table 6. Layer A ablation.** `table06_layerA_ablation`

| dataset   | backbone   | method   |   cover |   rmsce |   sce |   wink |
|:----------|:-----------|:---------|--------:|--------:|------:|-------:|
| london    | C2N        | M01      |  90.090 |   2.220 | 0.540 |  3.010 |
| london    | C2N        | M01+B    |  89.950 |   1.580 | 0.410 |  3.010 |
| london    | C2N        | A1       |  90.070 |   2.200 | 0.530 |  3.010 |
| london    | C2N        | A1+B     |  89.960 |   1.560 | 0.380 |  3.010 |
| london    | C2N        | A2       |  90.090 |   2.180 | 0.910 |  3.010 |
| london    | C2N        | A2+B     |  89.970 |   1.580 | 0.690 |  3.009 |
| london    | C2N        | A3       |  90.080 |   2.200 | 0.410 |  3.010 |
| london    | C2N        | A3+B     |  89.950 |   1.650 | 0.190 |  3.010 |
| london    | C2N        | A4       |  90.090 |   2.170 | 0.690 |  3.010 |
| london    | C2N        | A4+B     |  89.980 |   1.610 | 0.430 |  3.009 |
| london    | C2N        | A6       |  90.040 |   2.150 | 0.340 |  3.009 |
| london    | C2N        | A6+B     |  89.920 |   1.570 | 0.290 |  3.009 |
| london    | C2N        | A7       |  90.060 |   2.150 | 0.310 |  3.009 |
| london    | C2N        | A7+B     |  89.960 |   1.680 | 0.170 |  3.009 |
| london    | C2N        | A8       |  89.990 |   2.260 | 0.290 |  3.009 |
| london    | C2N        | A8+B     |  89.980 |   1.750 | 0.250 |  3.008 |
| london    | C2N        | Q-d      |  90.050 |   2.190 | 1.050 |  3.011 |
| london    | C2N        | Q-d+B    |  89.980 |   1.750 | 1.150 |  3.010 |
| london    | C2N        | Q-nu     |  90.060 |   2.240 | 0.590 |  3.012 |
| london    | C2N        | Q-nu+B   |  89.990 |   1.760 | 0.610 |  3.011 |
| london    | C2N        | Q-nud    |  90.060 |   2.220 | 0.750 |  3.010 |
| london    | C2N        | Q-nud+B  |  90.000 |   1.710 | 0.770 |  3.009 |
| london    | C2N        | S-nat    |  90.060 |   2.440 | 0.800 |  3.014 |
| london    | C2N        | S-nat+B  |  89.950 |   1.710 | 0.750 |  3.015 |
| london    | C2N        | S-iqr    |  90.070 |   2.620 | 0.740 |  3.016 |
| london    | C2N        | S-iqr+B  |  89.980 |   1.930 | 0.680 |  3.016 |
| london    | C2N        | S-fit    |  90.070 |   2.410 | 0.800 |  3.013 |
| london    | C2N        | S-fit+B  |  89.990 |   1.730 | 0.730 |  3.012 |
| london    | C2N        | M07      |  90.040 |   2.230 | 0.540 |  3.008 |
| london    | C2N        | M07+B    |  89.870 |   1.410 | 0.260 |  3.006 |
| london    | TFN        | M01      |  90.060 |   2.510 | 3.080 |  3.284 |
| london    | TFN        | M01+B    |  89.910 |   1.360 | 3.230 |  3.273 |
| london    | TFN        | A1       |  89.990 |   3.180 | 1.800 |  3.252 |
| london    | TFN        | A1+B     |  89.990 |   1.390 | 1.570 |  3.240 |
| london    | TFN        | A2       |  90.070 |   2.550 | 1.990 |  3.271 |
| london    | TFN        | A2+B     |  89.910 |   1.330 | 2.330 |  3.260 |
| london    | TFN        | A3       |  90.100 |   2.870 | 0.430 |  3.239 |
| london    | TFN        | A3+B     |  90.010 |   1.380 | 0.600 |  3.229 |
| london    | TFN        | A4       |  90.110 |   2.880 | 0.290 |  3.231 |
| london    | TFN        | A4+B     |  90.020 |   1.380 | 0.420 |  3.221 |
| london    | TFN        | A6       |  90.160 |   2.870 | 1.720 |  3.244 |
| london    | TFN        | A6+B     |  90.020 |   1.450 | 1.770 |  3.229 |
| london    | TFN        | A7       |  90.180 |   2.710 | 0.750 |  3.239 |
| london    | TFN        | A7+B     |  90.020 |   1.400 | 0.910 |  3.227 |
| london    | TFN        | A8       |  90.170 |   2.850 | 0.390 |  3.234 |
| london    | TFN        | A8+B     |  89.990 |   1.400 | 0.670 |  3.218 |
| london    | TFN        | Q-d      |  90.040 |   4.190 | 2.650 |  3.266 |
| london    | TFN        | Q-d+B    |  90.030 |   1.480 | 1.800 |  3.251 |
| london    | TFN        | Q-nu     |  89.980 |   4.540 | 4.060 |  3.281 |
| london    | TFN        | Q-nu+B   |  90.050 |   1.510 | 2.660 |  3.247 |
| london    | TFN        | Q-nud    |  90.010 |   3.830 | 2.020 |  3.264 |
| london    | TFN        | Q-nud+B  |  90.010 |   1.440 | 1.710 |  3.234 |
| london    | TFN        | S-nat    |  90.050 |   2.700 | 3.280 |  3.295 |
| london    | TFN        | S-nat+B  |  89.890 |   1.400 | 3.480 |  3.277 |
| london    | TFN        | S-fit    |  90.060 |   2.670 | 2.060 |  3.278 |
| london    | TFN        | S-fit+B  |  89.900 |   1.360 | 2.480 |  3.264 |
| london    | TFN        | M07      |  90.050 |   2.920 | 5.120 |  3.358 |
| london    | TFN        | M07+B    |  89.740 |   1.260 | 4.740 |  3.339 |
| london    | AV-P6      | M01      |  90.140 |   2.790 | 3.780 |  3.477 |
| london    | AV-P6      | M01+B    |  89.830 |   1.680 | 4.080 |  3.465 |
| london    | AV-P6      | A1       |  90.140 |   3.120 | 1.930 |  3.441 |
| london    | AV-P6      | A1+B     |  89.840 |   1.690 | 2.160 |  3.424 |
| london    | AV-P6      | A2       |  90.180 |   2.770 | 1.590 |  3.431 |
| london    | AV-P6      | A2+B     |  89.890 |   1.590 | 1.160 |  3.411 |
| london    | AV-P6      | A3       |  90.190 |   2.950 | 1.310 |  3.442 |
| london    | AV-P6      | A3+B     |  89.860 |   1.650 | 1.550 |  3.426 |
| london    | AV-P6      | A4       |  90.530 |   3.180 | 1.940 |  3.375 |
| london    | AV-P6      | A4+B     |  89.960 |   1.450 | 1.010 |  3.351 |
| london    | AV-P6      | Q-d      |  90.140 |   3.230 | 1.790 |  3.447 |
| london    | AV-P6      | Q-d+B    |  89.810 |   1.660 | 2.140 |  3.430 |
| london    | AV-P6      | M07      |  90.000 |   5.460 | 5.080 |  3.526 |
| london    | AV-P6      | M07+B    |  90.070 |   1.450 | 4.380 |  3.462 |
| ausgrid   | C2N        | M01      |  89.800 |   2.210 | 0.770 |  3.193 |
| ausgrid   | C2N        | M01+B    |  89.760 |   1.710 | 0.710 |  3.193 |
| ausgrid   | C2N        | A1       |  89.850 |   2.200 | 0.680 |  3.193 |
| ausgrid   | C2N        | A1+B     |  89.800 |   1.690 | 0.900 |  3.193 |
| ausgrid   | C2N        | A2       |  89.810 |   2.190 | 1.110 |  3.186 |
| ausgrid   | C2N        | A2+B     |  89.780 |   1.650 | 0.900 |  3.186 |
| ausgrid   | C2N        | A3       |  89.860 |   2.180 | 0.480 |  3.193 |
| ausgrid   | C2N        | A3+B     |  89.820 |   1.750 | 0.660 |  3.193 |
| ausgrid   | C2N        | A4       |  89.870 |   2.190 | 0.450 |  3.182 |
| ausgrid   | C2N        | A4+B     |  89.830 |   1.800 | 0.370 |  3.182 |
| ausgrid   | C2N        | A6       |  89.860 |   2.090 | 1.000 |  3.183 |
| ausgrid   | C2N        | A6+B     |  89.820 |   1.690 | 1.140 |  3.183 |
| ausgrid   | C2N        | A7       |  89.880 |   2.070 | 0.490 |  3.175 |
| ausgrid   | C2N        | A7+B     |  89.820 |   1.730 | 0.650 |  3.174 |
| ausgrid   | C2N        | A8       |  89.890 |   2.140 | 0.480 |  3.165 |
| ausgrid   | C2N        | A8+B     |  89.870 |   1.880 | 0.500 |  3.165 |
| ausgrid   | C2N        | Q-d      |  89.800 |   2.370 | 1.230 |  3.187 |
| ausgrid   | C2N        | Q-d+B    |  89.790 |   1.960 | 1.290 |  3.186 |
| ausgrid   | C2N        | Q-nu     |  89.790 |   2.210 | 1.860 |  3.195 |
| ausgrid   | C2N        | Q-nu+B   |  89.800 |   1.880 | 1.770 |  3.195 |
| ausgrid   | C2N        | Q-nud    |  89.820 |   2.140 | 1.270 |  3.176 |
| ausgrid   | C2N        | Q-nud+B  |  89.820 |   1.890 | 1.220 |  3.176 |
| ausgrid   | C2N        | S-nat    |  89.790 |   2.350 | 1.210 |  3.203 |
| ausgrid   | C2N        | S-nat+B  |  89.760 |   1.930 | 1.080 |  3.203 |
| ausgrid   | C2N        | S-iqr    |  89.780 |   2.470 | 1.120 |  3.217 |
| ausgrid   | C2N        | S-iqr+B  |  89.770 |   2.060 | 1.020 |  3.217 |
| ausgrid   | C2N        | S-fit    |  89.790 |   2.330 | 1.220 |  3.200 |
| ausgrid   | C2N        | S-fit+B  |  89.770 |   1.870 | 1.050 |  3.200 |
| ausgrid   | C2N        | M07      |  89.750 |   2.590 | 1.880 |  3.180 |
| ausgrid   | C2N        | M07+B    |  89.760 |   1.870 | 1.790 |  3.179 |
| ausgrid   | TFN        | M01      |  89.820 |   2.280 | 5.400 |  3.490 |
| ausgrid   | TFN        | M01+B    |  89.790 |   1.520 | 5.390 |  3.479 |
| ausgrid   | TFN        | A1       |  89.810 |   3.120 | 2.580 |  3.439 |
| ausgrid   | TFN        | A1+B     |  89.860 |   1.490 | 2.670 |  3.427 |
| ausgrid   | TFN        | A2       |  89.850 |   2.270 | 3.710 |  3.437 |
| ausgrid   | TFN        | A2+B     |  89.820 |   1.510 | 3.840 |  3.426 |
| ausgrid   | TFN        | A3       |  89.970 |   2.910 | 0.580 |  3.408 |
| ausgrid   | TFN        | A3+B     |  89.930 |   1.540 | 0.760 |  3.401 |
| ausgrid   | TFN        | A4       |  90.020 |   2.880 | 0.490 |  3.372 |
| ausgrid   | TFN        | A4+B     |  89.960 |   1.520 | 0.550 |  3.365 |
| ausgrid   | TFN        | A6       |  90.060 |   2.760 | 2.990 |  3.423 |
| ausgrid   | TFN        | A6+B     |  89.870 |   1.530 | 2.960 |  3.413 |
| ausgrid   | TFN        | A7       |  90.270 |   2.630 | 1.090 |  3.390 |
| ausgrid   | TFN        | A7+B     |  89.970 |   1.530 | 0.670 |  3.382 |
| ausgrid   | TFN        | A8       |  90.260 |   2.660 | 0.940 |  3.372 |
| ausgrid   | TFN        | A8+B     |  89.980 |   1.640 | 0.630 |  3.360 |
| ausgrid   | TFN        | Q-d      |  89.890 |   3.420 | 1.410 |  3.449 |
| ausgrid   | TFN        | Q-d+B    |  89.910 |   1.500 | 1.360 |  3.435 |
| ausgrid   | TFN        | Q-nu     |  89.750 |   4.740 | 5.340 |  3.485 |
| ausgrid   | TFN        | Q-nu+B   |  89.930 |   1.700 | 4.180 |  3.460 |
| ausgrid   | TFN        | Q-nud    |  89.880 |   3.900 | 1.710 |  3.436 |
| ausgrid   | TFN        | Q-nud+B  |  89.950 |   1.580 | 2.050 |  3.416 |
| ausgrid   | TFN        | S-nat    |  89.790 |   2.500 | 5.600 |  3.528 |
| ausgrid   | TFN        | S-nat+B  |  89.780 |   1.540 | 5.490 |  3.510 |
| ausgrid   | TFN        | S-fit    |  89.840 |   2.400 | 3.740 |  3.479 |
| ausgrid   | TFN        | S-fit+B  |  89.800 |   1.460 | 3.930 |  3.466 |
| ausgrid   | TFN        | M07      |  89.750 |   3.130 | 8.720 |  3.639 |
| ausgrid   | TFN        | M07+B    |  89.670 |   1.500 | 7.590 |  3.586 |
| ausgrid   | AV-P6      | M01      |  89.820 |   2.410 | 6.680 |  3.687 |
| ausgrid   | AV-P6      | M01+B    |  89.670 |   1.910 | 6.880 |  3.678 |
| ausgrid   | AV-P6      | A1       |  89.940 |   2.840 | 2.950 |  3.640 |
| ausgrid   | AV-P6      | A1+B     |  89.750 |   1.760 | 3.450 |  3.624 |
| ausgrid   | AV-P6      | A2       |  90.060 |   2.560 | 1.930 |  3.590 |
| ausgrid   | AV-P6      | A2+B     |  89.850 |   1.660 | 1.420 |  3.570 |
| ausgrid   | AV-P6      | A3       |  90.040 |   2.820 | 1.340 |  3.646 |
| ausgrid   | AV-P6      | A3+B     |  89.740 |   1.700 | 1.910 |  3.626 |
| ausgrid   | AV-P6      | A4       |  90.460 |   2.830 | 1.980 |  3.512 |
| ausgrid   | AV-P6      | A4+B     |  89.930 |   1.520 | 1.040 |  3.488 |
| ausgrid   | AV-P6      | Q-d      |  89.970 |   2.950 | 1.610 |  3.661 |
| ausgrid   | AV-P6      | Q-d+B    |  89.760 |   1.740 | 2.240 |  3.641 |
| ausgrid   | AV-P6      | M07      |  89.770 |   6.140 | 5.740 |  3.664 |
| ausgrid   | AV-P6      | M07+B    |  90.060 |   1.610 | 4.130 |  3.536 |

A0 = M01 (hist scale, unlocalised, global LOO). A1 loc ŷ; A2 fit(hist, d); A3 loc (d, ŷ); A4 fit + loc (d, ŷ); A6 loc (ν, ŷ); A7 loc (ν, d, ŷ); A8 fit(hist, ν, d) + loc (ν, d, ŷ) = M09 for FM backbones; Q-* = feature CQR; S-* = Track II scale ablation; "+B" = with Layer B. Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

## 4. Partial pooling and heterogeneity-aware shrinkage
* **Pooling helps when Layer B is absent.**
  - PP-n (M10) lowers RMSCE vs global (M01) by 0.34–0.67 pp; only London TimesFM (0.67) reaches the preregistered
    0.5 pp.
  - It is not better than individual-only (M02) on RMSCE, but has a 9–18 % lower interval score than M02. Pure
    individual calibration is inefficient.
* **Pooling adds little after Layer B.**
  - Adding Layer B to the global method already gives most of the household-calibration gain (M03 vs M01: −0.50 to
    −1.15 pp).
  - Pooling then adds at most 0.17 pp (M13 vs M03), and for AdaptV-P6 and LightGBM in London it raises the interval
    score by 5–8 %.
* **Pooling after Layer A** (M11 vs M09, H5) lowers RMSCE by ≤ 0.29 pp. The full stack M14 is 0.13–0.24 pp better
  than M12 on RMSCE, which is below threshold, with no consistent interval-score gain.
* **HA shrinkage.** The bootstrap-based ρ (M15) detects between-household heterogeneity (median ρ 0.19–0.74 across
  the FM tasks at 90 %). But the own window holds a median kernel ESS of only 42–126 dependent scores, so the
  individual components are noisy. M15 and its variants over-cover (90.8–92.1 %) and have a 3–5 % higher interval
  score than M14.
* **Direct quantile shrinkage (EBq)** is also worse than M14 (+0.5 to +3.6 % interval score).

**Table 7. Partial-pooling ablation.** `table07_pooling_ablation`

| dataset   | backbone   | method    |   cover |   rmsce |   sce |   wink |
|:----------|:-----------|:----------|--------:|--------:|------:|-------:|
| london    | C2N        | M01       |  90.090 |   2.220 | 0.540 |  3.010 |
| london    | C2N        | M01+B     |  89.950 |   1.580 | 0.410 |  3.010 |
| london    | C2N        | M02       |  89.740 |   1.600 | 0.650 |  3.339 |
| london    | C2N        | M02+B     |  89.810 |   1.420 | 0.570 |  3.342 |
| london    | C2N        | PPfix0.25 |  91.140 |   1.790 | 1.600 |  3.269 |
| london    | C2N        | PPfix0.5  |  91.230 |   1.920 | 1.630 |  3.105 |
| london    | C2N        | PPfix0.75 |  90.870 |   1.910 | 1.300 |  3.023 |
| london    | C2N        | PPval     |  90.400 |   2.020 | 0.810 |  3.009 |
| london    | C2N        | PPval+B   |  90.130 |   1.520 | 0.470 |  3.008 |
| london    | C2N        | M10       |  90.660 |   1.880 | 1.080 |  3.010 |
| london    | C2N        | M10+B     |  90.320 |   1.460 | 0.710 |  3.010 |
| london    | C2N        | M15u      |  89.990 |   1.570 | 0.320 |  3.087 |
| london    | C2N        | M15u+B    |  89.990 |   1.570 | 0.320 |  3.087 |
| london    | C2N        | M09       |  89.990 |   2.260 | 0.290 |  3.009 |
| london    | C2N        | M09+B     |  89.980 |   1.750 | 0.250 |  3.008 |
| london    | C2N        | M11       |  90.750 |   1.970 | 1.180 |  3.006 |
| london    | C2N        | M11+B     |  90.450 |   1.560 | 0.830 |  3.006 |
| london    | C2N        | M15       |  90.830 |   1.850 | 1.340 |  3.116 |
| london    | C2N        | M15+B     |  90.290 |   1.430 | 0.770 |  3.116 |
| london    | C2N        | M15i      |  90.900 |   1.790 | 1.510 |  3.172 |
| london    | C2N        | M15i+B    |  90.350 |   1.350 | 0.920 |  3.172 |
| london    | C2N        | EBq       |  90.690 |   1.820 | 1.030 |  3.107 |
| london    | C2N        | EBq+B     |  90.340 |   1.500 | 0.680 |  3.107 |
| london    | TFN        | M01       |  90.060 |   2.510 | 3.080 |  3.284 |
| london    | TFN        | M01+B     |  89.910 |   1.360 | 3.230 |  3.273 |
| london    | TFN        | M02       |  89.720 |   1.520 | 1.970 |  3.644 |
| london    | TFN        | M02+B     |  89.820 |   1.310 | 1.860 |  3.650 |
| london    | TFN        | PPfix0.25 |  91.630 |   2.070 | 2.820 |  3.555 |
| london    | TFN        | PPfix0.5  |  91.810 |   2.310 | 2.990 |  3.356 |
| london    | TFN        | PPfix0.75 |  91.290 |   2.210 | 2.480 |  3.266 |
| london    | TFN        | PPval     |  90.540 |   2.330 | 2.430 |  3.267 |
| london    | TFN        | PPval+B   |  90.110 |   1.430 | 2.890 |  3.259 |
| london    | TFN        | M10       |  90.880 |   1.840 | 1.880 |  3.347 |
| london    | TFN        | M10+B     |  90.490 |   1.380 | 1.940 |  3.344 |
| london    | TFN        | M15u      |  90.000 |   1.460 | 2.660 |  3.344 |
| london    | TFN        | M15u+B    |  89.970 |   1.440 | 2.670 |  3.344 |
| london    | TFN        | M09       |  90.170 |   2.850 | 0.390 |  3.234 |
| london    | TFN        | M09+B     |  89.990 |   1.400 | 0.670 |  3.218 |
| london    | TFN        | M11       |  91.520 |   2.720 | 1.760 |  3.208 |
| london    | TFN        | M11+B     |  90.310 |   1.270 | 0.940 |  3.193 |
| london    | TFN        | M15       |  92.060 |   2.570 | 2.520 |  3.365 |
| london    | TFN        | M15+B     |  90.290 |   1.080 | 1.410 |  3.363 |
| london    | TFN        | M15i      |  92.160 |   2.620 | 2.580 |  3.412 |
| london    | TFN        | M15i+B    |  90.340 |   1.050 | 1.270 |  3.409 |
| london    | TFN        | EBq       |  91.420 |   2.170 | 1.950 |  3.306 |
| london    | TFN        | EBq+B     |  90.390 |   1.300 | 1.520 |  3.304 |
| london    | AV-P6      | M01       |  90.140 |   2.790 | 3.780 |  3.477 |
| london    | AV-P6      | M01+B     |  89.830 |   1.680 | 4.080 |  3.465 |
| london    | AV-P6      | M02       |  89.210 |   2.250 | 4.560 |  3.923 |
| london    | AV-P6      | M02+B     |  89.320 |   1.820 | 4.270 |  3.931 |
| london    | AV-P6      | PPfix0.25 |  90.820 |   1.900 | 2.950 |  3.799 |
| london    | AV-P6      | PPfix0.5  |  91.150 |   2.190 | 3.460 |  3.594 |
| london    | AV-P6      | PPfix0.75 |  90.900 |   2.390 | 3.340 |  3.489 |
| london    | AV-P6      | PPval     |  90.360 |   2.680 | 3.430 |  3.474 |
| london    | AV-P6      | PPval+B   |  89.890 |   1.670 | 4.000 |  3.463 |
| london    | AV-P6      | M10       |  90.470 |   2.040 | 3.150 |  3.739 |
| london    | AV-P6      | M10+B     |  89.970 |   1.670 | 3.730 |  3.736 |
| london    | AV-P6      | M15u      |  89.190 |   2.460 | 5.220 |  3.574 |
| london    | AV-P6      | M15u+B    |  89.190 |   2.300 | 5.170 |  3.575 |
| london    | AV-P6      | M09       |  90.530 |   3.180 | 1.940 |  3.375 |
| london    | AV-P6      | M09+B     |  89.960 |   1.450 | 1.010 |  3.351 |
| london    | AV-P6      | M11       |  91.890 |   3.090 | 3.250 |  3.375 |
| london    | AV-P6      | M11+B     |  90.080 |   1.170 | 1.360 |  3.347 |
| london    | AV-P6      | M15       |  91.770 |   2.570 | 2.590 |  3.552 |
| london    | AV-P6      | M15+B     |  90.190 |   1.370 | 1.280 |  3.542 |
| london    | AV-P6      | M15i      |  91.800 |   2.660 | 2.560 |  3.662 |
| london    | AV-P6      | M15i+B    |  90.170 |   1.440 | 1.250 |  3.651 |
| london    | AV-P6      | EBq       |  90.960 |   2.410 | 1.710 |  3.441 |
| london    | AV-P6      | EBq+B     |  90.070 |   1.610 | 1.070 |  3.437 |
| london    | F03        | M01       |  90.160 |   2.260 | 6.140 |  3.694 |
| london    | F03        | M01+B     |  89.930 |   1.530 | 6.540 |  3.684 |
| london    | F03        | M02       |  89.490 |   2.040 | 6.880 |  4.012 |
| london    | F03        | M02+B     |  89.420 |   1.980 | 6.960 |  4.011 |
| london    | F03        | PPfix0.25 |  91.140 |   1.970 | 4.660 |  3.911 |
| london    | F03        | PPfix0.5  |  91.390 |   2.140 | 5.070 |  3.760 |
| london    | F03        | PPfix0.75 |  91.050 |   2.120 | 5.070 |  3.684 |
| london    | F03        | PPval     |  90.590 |   2.110 | 5.480 |  3.680 |
| london    | F03        | PPval+B   |  90.000 |   1.500 | 6.380 |  3.673 |
| london    | F03        | M10       |  90.620 |   1.890 | 5.320 |  3.884 |
| london    | F03        | M10+B     |  90.070 |   1.550 | 6.130 |  3.884 |
| london    | F03        | M15u      |  89.800 |   2.000 | 6.760 |  3.734 |
| london    | F03        | M15u+B    |  89.700 |   1.910 | 6.860 |  3.735 |
| london    | F03        | M09       |  90.650 |   3.140 | 3.300 |  3.554 |
| london    | F03        | M09+B     |  90.000 |   1.270 | 2.000 |  3.517 |
| london    | F03        | M11       |  92.070 |   3.170 | 4.560 |  3.534 |
| london    | F03        | M11+B     |  90.160 |   1.130 | 2.340 |  3.494 |
| london    | F03        | M15       |  92.150 |   2.730 | 3.890 |  3.677 |
| london    | F03        | M15+B     |  90.240 |   1.250 | 2.150 |  3.663 |
| london    | F03        | M15i      |  92.100 |   2.720 | 3.720 |  3.760 |
| london    | F03        | M15i+B    |  90.190 |   1.280 | 2.010 |  3.746 |
| london    | F03        | EBq       |  91.500 |   2.380 | 3.190 |  3.601 |
| london    | F03        | EBq+B     |  90.100 |   1.280 | 1.870 |  3.594 |
| ausgrid   | C2N        | M01       |  89.800 |   2.210 | 0.770 |  3.193 |
| ausgrid   | C2N        | M01+B     |  89.760 |   1.710 | 0.710 |  3.193 |
| ausgrid   | C2N        | M02       |  88.920 |   2.020 | 1.370 |  3.914 |
| ausgrid   | C2N        | M02+B     |  89.450 |   1.490 | 0.840 |  3.994 |
| ausgrid   | C2N        | PPfix0.25 |  91.160 |   1.780 | 1.280 |  3.833 |
| ausgrid   | C2N        | PPfix0.5  |  91.310 |   1.910 | 1.410 |  3.508 |
| ausgrid   | C2N        | PPfix0.75 |  90.860 |   1.820 | 1.020 |  3.252 |
| ausgrid   | C2N        | PPval     |  90.290 |   1.910 | 0.510 |  3.195 |
| ausgrid   | C2N        | PPval+B   |  90.170 |   1.630 | 0.370 |  3.195 |
| ausgrid   | C2N        | M10       |  90.420 |   1.850 | 0.600 |  3.193 |
| ausgrid   | C2N        | M10+B     |  90.260 |   1.590 | 0.450 |  3.193 |
| ausgrid   | C2N        | M15u      |  89.460 |   1.730 | 0.790 |  3.458 |
| ausgrid   | C2N        | M15u+B    |  89.620 |   1.560 | 0.660 |  3.539 |
| ausgrid   | C2N        | M09       |  89.890 |   2.140 | 0.480 |  3.165 |
| ausgrid   | C2N        | M09+B     |  89.870 |   1.880 | 0.500 |  3.165 |
| ausgrid   | C2N        | M11       |  90.890 |   2.080 | 0.970 |  3.169 |
| ausgrid   | C2N        | M11+B     |  90.550 |   1.680 | 0.760 |  3.168 |
| ausgrid   | C2N        | M15       |  91.240 |   2.320 | 1.550 |  3.313 |
| ausgrid   | C2N        | M15+B     |  90.270 |   1.440 | 0.580 |  3.314 |
| ausgrid   | C2N        | M15i      |  91.310 |   2.380 | 1.610 |  3.362 |
| ausgrid   | C2N        | M15i+B    |  90.260 |   1.390 | 0.620 |  3.364 |
| ausgrid   | C2N        | EBq       |  90.470 |   2.110 | 0.720 |  3.236 |
| ausgrid   | C2N        | EBq+B     |  90.180 |   1.640 | 0.420 |  3.235 |
| ausgrid   | TFN        | M01       |  89.820 |   2.280 | 5.400 |  3.490 |
| ausgrid   | TFN        | M01+B     |  89.790 |   1.520 | 5.390 |  3.479 |
| ausgrid   | TFN        | M02       |  89.240 |   1.770 | 3.350 |  4.027 |
| ausgrid   | TFN        | M02+B     |  89.500 |   1.470 | 2.980 |  4.055 |
| ausgrid   | TFN        | PPfix0.25 |  91.360 |   1.990 | 3.340 |  3.945 |
| ausgrid   | TFN        | PPfix0.5  |  91.540 |   2.130 | 3.630 |  3.691 |
| ausgrid   | TFN        | PPfix0.75 |  91.040 |   1.980 | 3.370 |  3.496 |
| ausgrid   | TFN        | PPval     |  90.510 |   1.970 | 3.950 |  3.460 |
| ausgrid   | TFN        | PPval+B   |  90.180 |   1.510 | 4.330 |  3.456 |
| ausgrid   | TFN        | M10       |  90.730 |   1.810 | 3.140 |  3.471 |
| ausgrid   | TFN        | M10+B     |  90.360 |   1.500 | 3.530 |  3.470 |
| ausgrid   | TFN        | M15u      |  89.610 |   1.650 | 4.400 |  3.657 |
| ausgrid   | TFN        | M15u+B    |  89.720 |   1.460 | 4.230 |  3.686 |
| ausgrid   | TFN        | M09       |  90.260 |   2.660 | 0.940 |  3.372 |
| ausgrid   | TFN        | M09+B     |  89.980 |   1.640 | 0.630 |  3.360 |
| ausgrid   | TFN        | M11       |  91.570 |   2.660 | 2.210 |  3.432 |
| ausgrid   | TFN        | M11+B     |  90.320 |   1.390 | 1.170 |  3.421 |
| ausgrid   | TFN        | M15       |  91.600 |   2.490 | 2.840 |  3.533 |
| ausgrid   | TFN        | M15+B     |  90.180 |   1.300 | 3.200 |  3.532 |
| ausgrid   | TFN        | M15i      |  91.600 |   2.520 | 2.830 |  3.564 |
| ausgrid   | TFN        | M15i+B    |  90.160 |   1.290 | 3.250 |  3.562 |
| ausgrid   | TFN        | EBq       |  90.800 |   2.180 | 2.160 |  3.439 |
| ausgrid   | TFN        | EBq+B     |  90.070 |   1.420 | 2.720 |  3.436 |
| ausgrid   | AV-P6      | M01       |  89.820 |   2.410 | 6.680 |  3.687 |
| ausgrid   | AV-P6      | M01+B     |  89.670 |   1.910 | 6.880 |  3.678 |
| ausgrid   | AV-P6      | M02       |  88.480 |   2.560 | 6.950 |  4.492 |
| ausgrid   | AV-P6      | M02+B     |  89.350 |   1.800 | 5.770 |  4.557 |
| ausgrid   | AV-P6      | PPfix0.25 |  90.430 |   1.710 | 4.830 |  4.334 |
| ausgrid   | AV-P6      | PPfix0.5  |  90.850 |   1.930 | 4.620 |  4.008 |
| ausgrid   | AV-P6      | PPfix0.75 |  90.620 |   2.060 | 5.250 |  3.762 |
| ausgrid   | AV-P6      | PPval     |  90.130 |   2.190 | 6.060 |  3.685 |
| ausgrid   | AV-P6      | PPval+B   |  89.720 |   1.800 | 6.690 |  3.681 |
| ausgrid   | AV-P6      | M10       |  90.310 |   2.020 | 5.410 |  3.831 |
| ausgrid   | AV-P6      | M10+B     |  89.890 |   1.740 | 6.080 |  3.826 |
| ausgrid   | AV-P6      | M15u      |  88.520 |   2.630 | 7.790 |  3.954 |
| ausgrid   | AV-P6      | M15u+B    |  89.390 |   1.790 | 6.230 |  4.060 |
| ausgrid   | AV-P6      | M09       |  90.460 |   2.830 | 1.980 |  3.512 |
| ausgrid   | AV-P6      | M09+B     |  89.930 |   1.520 | 1.040 |  3.488 |
| ausgrid   | AV-P6      | M11       |  91.650 |   2.850 | 3.170 |  3.524 |
| ausgrid   | AV-P6      | M11+B     |  90.140 |   1.310 | 1.310 |  3.491 |
| ausgrid   | AV-P6      | M15       |  91.760 |   2.550 | 2.670 |  3.769 |
| ausgrid   | AV-P6      | M15+B     |  90.210 |   1.400 | 1.200 |  3.756 |
| ausgrid   | AV-P6      | M15i      |  91.820 |   2.640 | 2.680 |  3.841 |
| ausgrid   | AV-P6      | M15i+B    |  90.170 |   1.360 | 1.140 |  3.826 |
| ausgrid   | AV-P6      | EBq       |  90.790 |   2.250 | 1.880 |  3.606 |
| ausgrid   | AV-P6      | EBq+B     |  90.020 |   1.620 | 1.120 |  3.600 |
| ausgrid   | F03        | M01       |  89.770 |   2.120 | 8.710 |  3.933 |
| ausgrid   | F03        | M01+B     |  89.850 |   1.600 | 8.760 |  3.909 |
| ausgrid   | F03        | M02       |  88.610 |   2.380 | 9.080 |  4.570 |
| ausgrid   | F03        | M02+B     |  89.640 |   1.360 | 7.290 |  4.672 |
| ausgrid   | F03        | PPfix0.25 |  90.970 |   1.770 | 5.840 |  4.500 |
| ausgrid   | F03        | PPfix0.5  |  91.270 |   1.940 | 5.770 |  4.208 |
| ausgrid   | F03        | PPfix0.75 |  90.870 |   1.880 | 6.620 |  3.973 |
| ausgrid   | F03        | PPval     |  90.260 |   1.920 | 7.770 |  3.923 |
| ausgrid   | F03        | PPval+B   |  90.010 |   1.510 | 8.260 |  3.909 |
| ausgrid   | F03        | M10       |  90.460 |   1.690 | 7.020 |  3.938 |
| ausgrid   | F03        | M10+B     |  90.090 |   1.480 | 7.700 |  3.929 |
| ausgrid   | F03        | M15u      |  89.050 |   2.250 | 9.000 |  4.147 |
| ausgrid   | F03        | M15u+B    |  89.530 |   1.580 | 8.050 |  4.220 |
| ausgrid   | F03        | M09       |  90.740 |   3.140 | 2.880 |  3.628 |
| ausgrid   | F03        | M09+B     |  90.100 |   1.360 | 1.580 |  3.582 |
| ausgrid   | F03        | M11       |  91.930 |   3.170 | 3.900 |  3.654 |
| ausgrid   | F03        | M11+B     |  90.190 |   1.120 | 1.550 |  3.609 |
| ausgrid   | F03        | M15       |  91.780 |   2.610 | 3.260 |  3.856 |
| ausgrid   | F03        | M15+B     |  90.210 |   1.210 | 1.760 |  3.835 |
| ausgrid   | F03        | M15i      |  91.840 |   2.680 | 3.270 |  3.888 |
| ausgrid   | F03        | M15i+B    |  90.230 |   1.240 | 1.730 |  3.867 |
| ausgrid   | F03        | EBq       |  90.750 |   2.400 | 2.710 |  3.689 |
| ausgrid   | F03        | EBq+B     |  89.950 |   1.280 | 1.860 |  3.674 |

Unlocalised: M01 (ρ = 1), M02 (ρ = 0), PPfix, PPval, M10 (PP-n), M15u (HA). With Layer A (M09 states/scale): M09 (ρ = 1), M11 (PP-n), M15 (HA), M15i (HA-i), EBq (direct quantile shrinkage). Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

![](results/figures/fig09_pooling_vs_sample_size.png)
![](results/figures/fig10_pooling_vs_heterogeneity.png)

## 5. Layer B
* Layer B lowers household RMSCE for every base, with negligible interval-score cost on the calibrated bases and
  large cost only on raw native intervals.
* The Layer B identity holds numerically in all 376 tasks: max error 2·10⁻¹⁶.
* η is selected on validation days; η = 0 is chosen for already-online methods (PID, HA).

**Table 8. Incremental effect of Layer B.** `table08_layerB`

| dataset   | backbone   | base   |   cover |   cover_B |   rmsce |   rmsce_B |    sce |   sce_B |   IS_ratio_B |
|:----------|:-----------|:-------|--------:|----------:|--------:|----------:|-------:|--------:|-------------:|
| london    | C2N        | M00    |  86.470 |    89.790 |   4.890 |     1.300 |  4.580 |   1.560 |        1.000 |
| london    | C2N        | M01    |  90.090 |    89.950 |   2.220 |     1.580 |  0.540 |   0.410 |        1.000 |
| london    | C2N        | M02    |  89.740 |    89.810 |   1.600 |     1.420 |  0.650 |   0.570 |        1.001 |
| london    | C2N        | M05    |  90.080 |    89.940 |   1.840 |     1.520 |  0.560 |   0.450 |        1.000 |
| london    | C2N        | M06    |  89.850 |    89.850 |   1.410 |     1.410 |  1.650 |   1.650 |        1.000 |
| london    | C2N        | M07    |  90.040 |    89.870 |   2.230 |     1.410 |  0.540 |   0.260 |        1.000 |
| london    | C2N        | M09    |  89.990 |    89.980 |   2.260 |     1.750 |  0.290 |   0.250 |        1.000 |
| london    | C2N        | M10    |  90.660 |    90.320 |   1.880 |     1.460 |  1.080 |   0.710 |        1.000 |
| london    | C2N        | M11    |  90.750 |    90.450 |   1.970 |     1.560 |  1.180 |   0.830 |        1.000 |
| london    | C2N        | M15    |  90.830 |    90.290 |   1.850 |     1.430 |  1.340 |   0.770 |        1.000 |
| london    | C2N        | EBq    |  90.690 |    90.340 |   1.820 |     1.500 |  1.030 |   0.680 |        1.000 |
| london    | TFN        | M00    |  81.390 |    89.900 |   9.160 |     0.720 | 14.010 |   3.170 |        0.908 |
| london    | TFN        | M01    |  90.060 |    89.910 |   2.510 |     1.360 |  3.080 |   3.230 |        0.997 |
| london    | TFN        | M02    |  89.720 |    89.820 |   1.520 |     1.310 |  1.970 |   1.860 |        1.002 |
| london    | TFN        | M05    |  90.070 |    89.870 |   1.760 |     1.330 |  2.920 |   3.120 |        0.998 |
| london    | TFN        | M06    |  90.410 |    90.160 |   1.790 |     1.530 |  2.770 |   3.060 |        1.000 |
| london    | TFN        | M07    |  90.050 |    89.740 |   2.920 |     1.260 |  5.120 |   4.740 |        0.994 |
| london    | TFN        | M09    |  90.170 |    89.990 |   2.850 |     1.400 |  0.390 |   0.670 |        0.995 |
| london    | TFN        | M10    |  90.880 |    90.490 |   1.840 |     1.380 |  1.880 |   1.940 |        0.999 |
| london    | TFN        | M11    |  91.520 |    90.310 |   2.720 |     1.270 |  1.760 |   0.940 |        0.995 |
| london    | TFN        | M15    |  92.060 |    90.290 |   2.570 |     1.080 |  2.520 |   1.410 |        0.999 |
| london    | TFN        | EBq    |  91.420 |    90.390 |   2.170 |     1.300 |  1.950 |   1.520 |        0.999 |
| london    | F03        | M01    |  90.160 |    89.930 |   2.260 |     1.530 |  6.140 |   6.540 |        0.997 |
| london    | F03        | M02    |  89.490 |    89.420 |   2.040 |     1.980 |  6.880 |   6.960 |        1.000 |
| london    | F03        | M05    |  90.050 |    89.880 |   1.900 |     1.530 |  6.110 |   6.490 |        0.998 |
| london    | F03        | M06    |  90.340 |    90.200 |   1.590 |     1.540 |  5.390 |   5.610 |        1.000 |
| london    | F03        | M07    |  89.990 |    90.040 |   5.440 |     1.250 |  5.060 |   4.110 |        0.980 |
| london    | F03        | M09    |  90.650 |    90.000 |   3.140 |     1.270 |  3.300 |   2.000 |        0.990 |
| london    | F03        | M10    |  90.620 |    90.070 |   1.890 |     1.550 |  5.320 |   6.130 |        1.000 |
| london    | F03        | M11    |  92.070 |    90.160 |   3.170 |     1.130 |  4.560 |   2.340 |        0.989 |
| london    | F03        | M15    |  92.150 |    90.240 |   2.730 |     1.250 |  3.890 |   2.150 |        0.996 |
| london    | F03        | EBq    |  91.500 |    90.100 |   2.380 |     1.280 |  3.190 |   1.870 |        0.998 |
| london    | F07a       | M01    |  90.150 |    89.680 |   3.060 |     1.920 |  4.230 |   4.250 |        0.995 |
| london    | F07a       | M02    |  89.590 |    89.310 |   2.320 |     2.190 |  3.610 |   3.870 |        1.000 |
| london    | F07a       | M05    |  90.020 |    89.600 |   2.540 |     1.940 |  4.030 |   4.180 |        0.997 |
| london    | F07a       | M06    |  90.310 |    90.310 |   1.780 |     1.780 |  3.370 |   3.370 |        1.000 |
| london    | F07a       | M07    |  90.000 |    90.060 |   5.460 |     1.470 |  5.070 |   4.410 |        0.982 |
| london    | F07a       | M09    |  90.070 |    89.980 |   2.760 |     1.370 |  0.540 |   0.540 |        0.994 |
| london    | F07a       | M10    |  90.260 |    89.630 |   2.310 |     2.020 |  3.180 |   3.760 |        1.000 |
| london    | F07a       | M11    |  91.520 |    90.250 |   2.620 |     1.160 |  2.100 |   0.970 |        0.995 |
| london    | F07a       | M15    |  91.590 |    90.160 |   2.280 |     1.230 |  2.070 |   0.970 |        0.999 |
| london    | F07a       | EBq    |  91.190 |    90.140 |   2.110 |     1.280 |  1.540 |   0.710 |        0.998 |
| london    | AV-P6      | M01    |  90.140 |    89.830 |   2.790 |     1.680 |  3.780 |   4.080 |        0.996 |
| london    | AV-P6      | M02    |  89.210 |    89.320 |   2.250 |     1.820 |  4.560 |   4.270 |        1.002 |
| london    | AV-P6      | M05    |  90.010 |    89.770 |   2.290 |     1.670 |  3.700 |   4.050 |        0.998 |
| london    | AV-P6      | M06    |  90.480 |    90.480 |   1.600 |     1.600 |  2.910 |   2.910 |        1.000 |
| london    | AV-P6      | M07    |  90.000 |    90.070 |   5.460 |     1.450 |  5.080 |   4.380 |        0.982 |
| london    | AV-P6      | M09    |  90.530 |    89.960 |   3.180 |     1.450 |  1.940 |   1.010 |        0.993 |
| london    | AV-P6      | M10    |  90.470 |    89.970 |   2.040 |     1.670 |  3.150 |   3.730 |        0.999 |
| london    | AV-P6      | M11    |  91.890 |    90.080 |   3.090 |     1.170 |  3.250 |   1.360 |        0.992 |
| london    | AV-P6      | M15    |  91.770 |    90.190 |   2.570 |     1.370 |  2.590 |   1.280 |        0.997 |
| london    | AV-P6      | EBq    |  90.960 |    90.070 |   2.410 |     1.610 |  1.710 |   1.070 |        0.999 |
| ausgrid   | C2N        | M00    |  86.400 |    89.510 |   4.830 |     1.480 |  4.330 |   1.010 |        1.058 |
| ausgrid   | C2N        | M01    |  89.800 |    89.760 |   2.210 |     1.710 |  0.770 |   0.710 |        1.000 |
| ausgrid   | C2N        | M02    |  88.920 |    89.450 |   2.020 |     1.490 |  1.370 |   0.840 |        1.020 |
| ausgrid   | C2N        | M05    |  89.830 |    89.770 |   1.930 |     1.580 |  0.730 |   0.650 |        1.000 |
| ausgrid   | C2N        | M06    |  89.620 |    89.560 |   1.580 |     1.580 |  1.040 |   1.100 |        1.000 |
| ausgrid   | C2N        | M07    |  89.750 |    89.760 |   2.590 |     1.870 |  1.880 |   1.790 |        1.000 |
| ausgrid   | C2N        | M09    |  89.890 |    89.870 |   2.140 |     1.880 |  0.480 |   0.500 |        1.000 |
| ausgrid   | C2N        | M10    |  90.420 |    90.260 |   1.850 |     1.590 |  0.600 |   0.450 |        1.000 |
| ausgrid   | C2N        | M11    |  90.890 |    90.550 |   2.080 |     1.680 |  0.970 |   0.760 |        1.000 |
| ausgrid   | C2N        | M15    |  91.240 |    90.270 |   2.320 |     1.440 |  1.550 |   0.580 |        1.000 |
| ausgrid   | C2N        | EBq    |  90.470 |    90.180 |   2.110 |     1.640 |  0.720 |   0.420 |        1.000 |
| ausgrid   | TFN        | M00    |  81.480 |    89.820 |   9.110 |     0.860 | 17.290 |   4.740 |        0.917 |
| ausgrid   | TFN        | M01    |  89.820 |    89.790 |   2.280 |     1.520 |  5.400 |   5.390 |        0.997 |
| ausgrid   | TFN        | M02    |  89.240 |    89.500 |   1.770 |     1.470 |  3.350 |   2.980 |        1.007 |
| ausgrid   | TFN        | M05    |  89.910 |    89.790 |   1.740 |     1.450 |  5.040 |   5.210 |        0.998 |
| ausgrid   | TFN        | M06    |  89.620 |    89.650 |   1.750 |     1.600 |  5.770 |   5.680 |        0.999 |
| ausgrid   | TFN        | M07    |  89.750 |    89.670 |   3.130 |     1.500 |  8.720 |   7.590 |        0.985 |
| ausgrid   | TFN        | M09    |  90.260 |    89.980 |   2.660 |     1.640 |  0.940 |   0.630 |        0.997 |
| ausgrid   | TFN        | M10    |  90.730 |    90.360 |   1.810 |     1.500 |  3.140 |   3.530 |        1.000 |
| ausgrid   | TFN        | M11    |  91.570 |    90.320 |   2.660 |     1.390 |  2.210 |   1.170 |        0.997 |
| ausgrid   | TFN        | M15    |  91.600 |    90.180 |   2.490 |     1.300 |  2.840 |   3.200 |        1.000 |
| ausgrid   | TFN        | EBq    |  90.800 |    90.070 |   2.180 |     1.420 |  2.160 |   2.720 |        0.999 |
| ausgrid   | F03        | M01    |  89.770 |    89.850 |   2.120 |     1.600 |  8.710 |   8.760 |        0.994 |
| ausgrid   | F03        | M02    |  88.610 |    89.640 |   2.380 |     1.360 |  9.080 |   7.290 |        1.022 |
| ausgrid   | F03        | M05    |  89.780 |    89.860 |   1.970 |     1.580 |  8.610 |   8.660 |        0.995 |
| ausgrid   | F03        | M06    |  90.280 |    90.210 |   1.530 |     1.500 |  7.760 |   7.840 |        1.000 |
| ausgrid   | F03        | M07    |  89.770 |    90.030 |   6.140 |     1.530 |  5.700 |   4.070 |        0.966 |
| ausgrid   | F03        | M09    |  90.740 |    90.100 |   3.140 |     1.360 |  2.880 |   1.580 |        0.987 |
| ausgrid   | F03        | M10    |  90.460 |    90.090 |   1.690 |     1.480 |  7.020 |   7.700 |        0.998 |
| ausgrid   | F03        | M11    |  91.930 |    90.190 |   3.170 |     1.120 |  3.900 |   1.550 |        0.988 |
| ausgrid   | F03        | M15    |  91.780 |    90.210 |   2.610 |     1.210 |  3.260 |   1.760 |        0.995 |
| ausgrid   | F03        | EBq    |  90.750 |    89.950 |   2.400 |     1.280 |  2.710 |   1.860 |        0.996 |
| ausgrid   | F07a       | M01    |  89.770 |    89.600 |   2.490 |     1.940 |  5.830 |   5.740 |        0.999 |
| ausgrid   | F07a       | M02    |  88.400 |    89.330 |   2.690 |     1.810 |  5.500 |   4.310 |        1.018 |
| ausgrid   | F07a       | M05    |  89.710 |    89.550 |   2.250 |     2.020 |  5.720 |   5.800 |        0.999 |
| ausgrid   | F07a       | M06    |  90.190 |    90.190 |   1.630 |     1.630 |  4.570 |   4.570 |        1.000 |
| ausgrid   | F07a       | M07    |  89.770 |    90.080 |   6.140 |     1.700 |  5.740 |   4.110 |        0.965 |
| ausgrid   | F07a       | M09    |  89.990 |    89.890 |   2.650 |     1.370 |  0.110 |   0.380 |        0.995 |
| ausgrid   | F07a       | M10    |  90.350 |    89.860 |   2.150 |     1.820 |  4.690 |   5.210 |        1.000 |
| ausgrid   | F07a       | M11    |  91.280 |    90.250 |   2.620 |     1.270 |  1.540 |   0.430 |        0.995 |
| ausgrid   | F07a       | M15    |  91.720 |    90.200 |   2.480 |     1.180 |  2.120 |   0.970 |        0.999 |
| ausgrid   | F07a       | EBq    |  90.830 |    90.090 |   2.220 |     1.340 |  1.140 |   0.920 |        0.998 |
| ausgrid   | AV-P6      | M01    |  89.820 |    89.670 |   2.410 |     1.910 |  6.680 |   6.880 |        0.997 |
| ausgrid   | AV-P6      | M02    |  88.480 |    89.350 |   2.560 |     1.800 |  6.950 |   5.770 |        1.015 |
| ausgrid   | AV-P6      | M05    |  89.730 |    89.610 |   2.110 |     1.900 |  6.610 |   6.820 |        0.998 |
| ausgrid   | AV-P6      | M06    |  90.190 |    90.150 |   1.510 |     1.510 |  5.680 |   5.720 |        1.000 |
| ausgrid   | AV-P6      | M07    |  89.770 |    90.060 |   6.140 |     1.610 |  5.740 |   4.130 |        0.965 |
| ausgrid   | AV-P6      | M09    |  90.460 |    89.930 |   2.830 |     1.520 |  1.980 |   1.040 |        0.993 |
| ausgrid   | AV-P6      | M10    |  90.310 |    89.890 |   2.020 |     1.740 |  5.410 |   6.080 |        0.999 |
| ausgrid   | AV-P6      | M11    |  91.650 |    90.140 |   2.850 |     1.310 |  3.170 |   1.310 |        0.991 |
| ausgrid   | AV-P6      | M15    |  91.760 |    90.210 |   2.550 |     1.400 |  2.670 |   1.200 |        0.997 |
| ausgrid   | AV-P6      | EBq    |  90.790 |    90.020 |   2.250 |     1.620 |  1.880 |   1.120 |        0.998 |

Each base without and with Layer B (η selected on validation; η = 0 allowed). Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

![](results/figures/fig11_daily_coverage.png)

## 6. Model-agnostic results (H7)
* **M14 vs M01** for every backbone (Table 4–5, Fig. 12):
  - RMSCE −0.5 to −1.9 pp;
  - worst disagreement-decile error −2.4 to −7.5 pp;
  - interval score −2.8 to −12.9 %.
* **M12 vs M03:** the same direction, of the same size.
* **H7 is supported** for Ridge, LightGBM Global/Local, Chronos-2 and TimesFM point forecasts and AdaptV P0/P6, in
  both datasets and at both levels.
* **On the development cells**, N-HiTS and AdaptV-P2/P7 behave the same way (Table 4b, 5b, exploratory).
* **Comparison with standard online baselines.** M14 beats:
  - ACI (M05) and TQA-E (identical to ACI here) on all three metrics for all backbones except Chronos-2 native;
  - Conformal PID (M06) on SCE and interval score (0.3–12 %), with similar RMSCE (−0.5 to +0.1 pp).

![](results/figures/fig12_model_agnostic_heatmap.png)

**Table 4. Statistical / ML / DL / FM-point backbones (Track I).** `table04_point_backbones`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |    sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|-------:|-------:|--------:|
| london    | F01        | M01      |  90.170 |     4.820 |     5.010 |   2.170 |    96.580 |  7.850 |  3.736 |   2.413 |
| london    | F01        | M03      |  90.020 |     4.960 |     5.020 |   1.480 |    99.330 |  8.270 |  3.722 |   2.415 |
| london    | F01        | M02      |  89.260 |     5.210 |     5.530 |   2.100 |    97.080 |  8.480 |  4.158 |   2.935 |
| london    | F01        | M05      |  90.140 |     4.820 |     5.040 |   1.850 |    97.830 |  7.780 |  3.735 |   2.417 |
| london    | F01        | M06      |  90.400 |     4.630 |     4.980 |   1.500 |    99.170 |  6.980 |  3.739 |   2.418 |
| london    | F01        | M07      |  90.000 |     4.970 |     5.040 |   5.460 |    69.750 |  5.030 |  3.528 |   2.169 |
| london    | F01        | M09      |  90.670 |     4.510 |     4.820 |   3.400 |    86.580 |  3.190 |  3.544 |   2.348 |
| london    | F01        | M12      |  90.080 |     4.950 |     4.980 |   1.160 |    99.830 |  1.540 |  3.506 |   2.320 |
| london    | F01        | M10      |  90.780 |     4.490 |     4.730 |   1.900 |    97.580 |  6.580 |  3.783 |   2.596 |
| london    | F01        | M14      |  90.250 |     4.950 |     4.800 |   1.030 |    99.920 |  1.720 |  3.492 |   2.372 |
| london    | F01        | M15      |  92.170 |     3.560 |     4.270 |   2.890 |    94.670 |  3.820 |  3.726 |   2.711 |
| london    | F03        | M01      |  90.160 |     4.820 |     5.010 |   2.260 |    95.750 |  6.140 |  3.694 |   2.348 |
| london    | F03        | M03      |  89.930 |     5.020 |     5.060 |   1.530 |    98.750 |  6.540 |  3.684 |   2.367 |
| london    | F03        | M02      |  89.490 |     5.200 |     5.310 |   2.040 |    96.580 |  6.880 |  4.012 |   2.822 |
| london    | F03        | M05      |  90.050 |     4.870 |     5.080 |   1.900 |    96.830 |  6.110 |  3.697 |   2.349 |
| london    | F03        | M06      |  90.340 |     4.660 |     5.000 |   1.590 |    98.580 |  5.390 |  3.706 |   2.373 |
| london    | F03        | M07      |  89.990 |     4.960 |     5.050 |   5.440 |    69.330 |  5.060 |  3.527 |   2.167 |
| london    | F03        | M09      |  90.650 |     4.450 |     4.910 |   3.140 |    89.420 |  3.300 |  3.554 |   2.332 |
| london    | F03        | M12      |  90.000 |     4.980 |     5.020 |   1.270 |    99.420 |  2.000 |  3.517 |   2.314 |
| london    | F03        | M10      |  90.620 |     4.610 |     4.770 |   1.890 |    97.670 |  5.320 |  3.884 |   2.732 |
| london    | F03        | M14      |  90.160 |     4.980 |     4.860 |   1.130 |    99.670 |  2.340 |  3.494 |   2.360 |
| london    | F03        | M15      |  92.150 |     3.520 |     4.320 |   2.730 |    96.670 |  3.890 |  3.677 |   2.677 |
| london    | F05        | M01      |  90.240 |     4.790 |     4.970 |   2.600 |    94.170 | 10.690 |  3.892 |   2.519 |
| london    | F05        | M03      |  89.860 |     5.100 |     5.040 |   1.490 |    98.920 |  9.500 |  3.843 |   2.511 |
| london    | F05        | M02      |  89.650 |     5.130 |     5.220 |   1.960 |    97.420 |  8.010 |  4.028 |   2.818 |
| london    | F05        | M05      |  89.980 |     4.900 |     5.130 |   1.960 |    97.920 | 10.510 |  3.891 |   2.505 |
| london    | F05        | M06      |  90.570 |     4.580 |     4.850 |   1.670 |    98.750 |  8.300 |  3.860 |   2.531 |
| london    | F05        | M07      |  90.010 |     4.940 |     5.050 |   5.460 |    69.330 |  5.030 |  3.528 |   2.164 |
| london    | F05        | M09      |  90.630 |     4.510 |     4.860 |   2.930 |    91.250 |  4.370 |  3.738 |   2.548 |
| london    | F05        | M12      |  89.940 |     5.050 |     5.010 |   1.280 |    99.580 |  3.240 |  3.667 |   2.479 |
| london    | F05        | M10      |  90.330 |     4.770 |     4.900 |   1.760 |    98.580 |  7.240 |  4.015 |   2.855 |
| london    | F05        | M14      |  90.070 |     5.050 |     4.880 |   1.120 |    99.580 |  3.510 |  3.638 |   2.515 |
| london    | F05        | M15      |  91.420 |     3.900 |     4.690 |   2.090 |    98.330 |  4.330 |  3.658 |   2.589 |
| london    | F07a       | M01      |  90.150 |     4.850 |     5.010 |   3.060 |    91.750 |  4.230 |  3.482 |   2.135 |
| london    | F07a       | M03      |  89.680 |     5.250 |     5.060 |   1.920 |    97.170 |  4.250 |  3.463 |   2.144 |
| london    | F07a       | M02      |  89.590 |     5.200 |     5.220 |   2.320 |    95.920 |  3.610 |  3.740 |   2.568 |
| london    | F07a       | M05      |  90.020 |     4.890 |     5.080 |   2.540 |    94.420 |  4.030 |  3.484 |   2.137 |
| london    | F07a       | M06      |  90.310 |     4.700 |     4.980 |   1.780 |    97.420 |  3.370 |  3.474 |   2.146 |
| london    | F07a       | M07      |  90.000 |     4.940 |     5.060 |   5.460 |    69.670 |  5.070 |  3.528 |   2.161 |
| london    | F07a       | M09      |  90.070 |     5.010 |     4.920 |   2.760 |    92.830 |  0.540 |  3.109 |   1.926 |
| london    | F07a       | M12      |  89.980 |     5.020 |     4.990 |   1.370 |    99.830 |  0.540 |  3.089 |   1.931 |
| london    | F07a       | M10      |  90.260 |     4.820 |     4.920 |   2.310 |    96.080 |  3.180 |  3.584 |   2.404 |
| london    | F07a       | M14      |  90.250 |     4.990 |     4.760 |   1.160 |    99.830 |  0.970 |  3.077 |   2.002 |
| london    | F07a       | M15      |  91.590 |     3.780 |     4.630 |   2.280 |    98.830 |  2.070 |  3.174 |   2.128 |
| london    | F07m       | M01      |  89.990 |     4.980 |     5.030 |   2.640 |    94.420 |  2.940 |  3.559 |   2.206 |
| london    | F07m       | M03      |  89.820 |     5.110 |     5.070 |   1.520 |    98.830 |  2.840 |  3.526 |   2.217 |
| london    | F07m       | M02      |  88.970 |     5.530 |     5.490 |   2.080 |    96.670 |  3.200 |  4.064 |   2.873 |
| london    | F07m       | M05      |  89.890 |     5.010 |     5.100 |   2.270 |    95.500 |  2.940 |  3.560 |   2.199 |
| london    | F07m       | M06      |  90.430 |     4.750 |     4.820 |   1.430 |    99.330 |  1.970 |  3.551 |   2.251 |
| london    | F07m       | M07      |  89.970 |     4.980 |     5.050 |   5.480 |    69.000 |  5.110 |  3.526 |   2.165 |
| london    | F07m       | M09      |  90.200 |     4.930 |     4.870 |   3.100 |    91.000 |  0.330 |  3.179 |   1.980 |
| london    | F07m       | M12      |  89.970 |     5.010 |     5.020 |   1.180 |    99.670 |  0.840 |  3.141 |   1.973 |
| london    | F07m       | M10      |  90.260 |     4.790 |     4.950 |   1.600 |    98.920 |  1.870 |  4.023 |   2.902 |
| london    | F07m       | M14      |  90.190 |     5.000 |     4.810 |   1.070 |    99.830 |  0.710 |  3.187 |   2.074 |
| london    | F07m       | M15      |  91.910 |     3.700 |     4.390 |   2.630 |    98.500 |  2.400 |  3.333 |   2.290 |
| london    | F08        | M01      |  90.190 |     4.850 |     4.960 |   2.980 |    92.330 |  3.660 |  3.488 |   2.163 |
| london    | F08        | M03      |  89.790 |     5.200 |     5.010 |   1.740 |    97.750 |  3.630 |  3.468 |   2.180 |
| london    | F08        | M02      |  89.550 |     5.260 |     5.190 |   2.180 |    96.580 |  3.380 |  3.748 |   2.608 |
| london    | F08        | M05      |  90.080 |     4.870 |     5.040 |   2.370 |    95.670 |  3.490 |  3.496 |   2.170 |
| london    | F08        | M06      |  90.380 |     4.760 |     4.860 |   1.620 |    98.580 |  2.560 |  3.491 |   2.185 |
| london    | F08        | M07      |  90.020 |     4.930 |     5.050 |   5.450 |    69.500 |  5.030 |  3.528 |   2.164 |
| london    | F08        | M09      |  90.340 |     4.800 |     4.860 |   2.910 |    92.170 |  1.430 |  3.244 |   2.053 |
| london    | F08        | M12      |  89.960 |     5.080 |     4.960 |   1.270 |    99.830 |  0.610 |  3.215 |   2.030 |
| london    | F08        | M10      |  90.390 |     4.770 |     4.840 |   2.170 |    96.830 |  2.910 |  3.612 |   2.469 |
| london    | F08        | M14      |  90.330 |     5.030 |     4.640 |   1.130 |    99.830 |  1.240 |  3.190 |   2.111 |
| london    | F08        | M15      |  92.120 |     3.550 |     4.320 |   2.660 |    97.830 |  2.640 |  3.328 |   2.315 |
| ausgrid   | F01        | M01      |  89.850 |     5.000 |     5.150 |   1.980 |    98.050 |  9.890 |  3.966 |   2.564 |
| ausgrid   | F01        | M03      |  89.830 |     5.020 |     5.140 |   1.500 |    99.270 | 10.020 |  3.958 |   2.579 |
| ausgrid   | F01        | M02      |  88.680 |     5.330 |     5.980 |   2.330 |    96.600 |  9.590 |  4.813 |   3.469 |
| ausgrid   | F01        | M05      |  89.810 |     5.020 |     5.170 |   1.740 |    98.660 |  9.780 |  3.968 |   2.570 |
| ausgrid   | F01        | M06      |  90.530 |     4.570 |     4.900 |   1.410 |    99.330 |  8.070 |  4.130 |   2.849 |
| ausgrid   | F01        | M07      |  89.840 |     5.010 |     5.150 |   6.100 |    67.480 |  5.510 |  3.660 |   2.153 |
| ausgrid   | F01        | M09      |  90.590 |     4.500 |     4.910 |   3.480 |    87.730 |  4.140 |  3.701 |   2.446 |
| ausgrid   | F01        | M12      |  90.070 |     4.960 |     4.970 |   1.330 |    99.830 |  2.410 |  3.664 |   2.433 |
| ausgrid   | F01        | M10      |  90.420 |     4.730 |     4.850 |   1.770 |    98.880 |  8.420 |  3.996 |   2.706 |
| ausgrid   | F01        | M14      |  90.290 |     4.960 |     4.750 |   1.270 |    99.890 |  2.580 |  3.704 |   2.533 |
| ausgrid   | F01        | M15      |  91.360 |     3.960 |     4.680 |   2.520 |    95.930 |  4.730 |  3.995 |   2.894 |
| ausgrid   | F03        | M01      |  89.770 |     5.080 |     5.140 |   2.120 |    96.710 |  8.710 |  3.933 |   2.445 |
| ausgrid   | F03        | M03      |  89.850 |     5.050 |     5.090 |   1.600 |    98.720 |  8.760 |  3.909 |   2.464 |
| ausgrid   | F03        | M02      |  88.610 |     5.700 |     5.690 |   2.380 |    95.650 |  9.080 |  4.570 |   3.248 |
| ausgrid   | F03        | M05      |  89.780 |     5.080 |     5.140 |   1.970 |    97.320 |  8.610 |  3.935 |   2.455 |
| ausgrid   | F03        | M06      |  90.280 |     4.760 |     4.970 |   1.530 |    98.660 |  7.760 |  4.094 |   2.728 |
| ausgrid   | F03        | M07      |  89.770 |     5.040 |     5.200 |   6.140 |    67.320 |  5.700 |  3.661 |   2.134 |
| ausgrid   | F03        | M09      |  90.740 |     4.330 |     4.930 |   3.140 |    90.570 |  2.880 |  3.628 |   2.361 |
| ausgrid   | F03        | M12      |  90.100 |     4.930 |     4.970 |   1.360 |    99.720 |  1.580 |  3.582 |   2.338 |
| ausgrid   | F03        | M10      |  90.460 |     4.750 |     4.790 |   1.690 |    98.880 |  7.020 |  3.938 |   2.617 |
| ausgrid   | F03        | M14      |  90.190 |     4.980 |     4.830 |   1.120 |    99.940 |  1.550 |  3.609 |   2.428 |
| ausgrid   | F03        | M15      |  91.780 |     3.730 |     4.490 |   2.610 |    96.990 |  3.260 |  3.856 |   2.741 |
| ausgrid   | F05        | M01      |  90.100 |     4.750 |     5.150 |   2.530 |    95.260 | 10.360 |  4.061 |   2.579 |
| ausgrid   | F05        | M03      |  89.880 |     5.010 |     5.100 |   1.710 |    98.660 |  9.720 |  4.009 |   2.585 |
| ausgrid   | F05        | M02      |  89.100 |     5.360 |     5.540 |   2.370 |    96.100 |  7.660 |  4.431 |   3.137 |
| ausgrid   | F05        | M05      |  89.960 |     4.810 |     5.230 |   2.120 |    97.100 | 10.290 |  4.059 |   2.571 |
| ausgrid   | F05        | M06      |  90.420 |     4.520 |     5.060 |   1.600 |    98.830 |  8.480 |  4.032 |   2.651 |
| ausgrid   | F05        | M07      |  89.760 |     5.030 |     5.210 |   6.150 |    66.760 |  5.720 |  3.659 |   2.129 |
| ausgrid   | F05        | M09      |  90.810 |     4.280 |     4.910 |   2.890 |    92.920 |  3.850 |  3.831 |   2.615 |
| ausgrid   | F05        | M12      |  90.010 |     4.980 |     5.010 |   1.320 |    99.610 |  2.690 |  3.759 |   2.545 |
| ausgrid   | F05        | M10      |  90.670 |     4.470 |     4.860 |   2.070 |    97.710 |  7.080 |  4.106 |   2.832 |
| ausgrid   | F05        | M14      |  90.170 |     4.990 |     4.830 |   1.170 |    99.830 |  2.910 |  3.844 |   2.693 |
| ausgrid   | F05        | M15      |  91.800 |     3.690 |     4.520 |   2.440 |    97.770 |  4.010 |  3.873 |   2.810 |
| ausgrid   | F07a       | M01      |  89.770 |     5.060 |     5.180 |   2.490 |    95.090 |  5.830 |  3.733 |   2.290 |
| ausgrid   | F07a       | M03      |  89.600 |     5.220 |     5.170 |   1.940 |    97.550 |  5.740 |  3.730 |   2.312 |
| ausgrid   | F07a       | M02      |  88.400 |     5.840 |     5.760 |   2.690 |    92.810 |  5.500 |  4.540 |   3.242 |
| ausgrid   | F07a       | M05      |  89.710 |     5.080 |     5.220 |   2.250 |    96.260 |  5.720 |  3.737 |   2.295 |
| ausgrid   | F07a       | M06      |  90.190 |     4.720 |     5.090 |   1.630 |    98.490 |  4.570 |  4.111 |   2.757 |
| ausgrid   | F07a       | M07      |  89.770 |     5.020 |     5.210 |   6.140 |    67.710 |  5.740 |  3.665 |   2.134 |
| ausgrid   | F07a       | M09      |  89.990 |     4.960 |     5.050 |   2.650 |    94.870 |  0.110 |  3.273 |   1.976 |
| ausgrid   | F07a       | M12      |  89.890 |     5.050 |     5.060 |   1.370 |    99.780 |  0.380 |  3.255 |   1.994 |
| ausgrid   | F07a       | M10      |  90.350 |     4.730 |     4.920 |   2.150 |    97.320 |  4.690 |  3.755 |   2.419 |
| ausgrid   | F07a       | M14      |  90.250 |     5.030 |     4.720 |   1.270 |    99.890 |  0.430 |  3.253 |   2.077 |
| ausgrid   | F07a       | M15      |  91.720 |     3.740 |     4.540 |   2.480 |    98.330 |  2.120 |  3.446 |   2.311 |
| ausgrid   | F07m       | M01      |  89.800 |     5.020 |     5.180 |   2.440 |    95.200 |  4.990 |  3.811 |   2.332 |
| ausgrid   | F07m       | M03      |  89.690 |     5.140 |     5.180 |   1.590 |    99.000 |  4.900 |  3.787 |   2.355 |
| ausgrid   | F07m       | M02      |  88.420 |     5.770 |     5.810 |   2.590 |    94.030 |  4.640 |  4.670 |   3.372 |
| ausgrid   | F07m       | M05      |  89.730 |     5.030 |     5.240 |   2.150 |    96.600 |  4.940 |  3.816 |   2.330 |
| ausgrid   | F07m       | M06      |  90.170 |     4.750 |     5.080 |   1.370 |    99.720 |  4.110 |  3.776 |   2.377 |
| ausgrid   | F07m       | M07      |  89.770 |     5.020 |     5.210 |   6.130 |    67.880 |  5.690 |  3.668 |   2.137 |
| ausgrid   | F07m       | M09      |  90.170 |     4.790 |     5.040 |   3.050 |    91.690 |  0.380 |  3.325 |   2.012 |
| ausgrid   | F07m       | M12      |  89.920 |     5.010 |     5.070 |   1.260 |   100.000 |  0.770 |  3.292 |   2.025 |
| ausgrid   | F07m       | M10      |  90.290 |     4.720 |     5.000 |   1.960 |    98.490 |  3.470 |  4.007 |   2.700 |
| ausgrid   | F07m       | M14      |  90.210 |     4.990 |     4.790 |   1.240 |    99.940 |  0.570 |  3.381 |   2.163 |
| ausgrid   | F07m       | M15      |  91.710 |     3.720 |     4.580 |   2.600 |    98.050 |  2.260 |  3.512 |   2.320 |
| ausgrid   | F08        | M01      |  89.800 |     5.020 |     5.180 |   2.530 |    95.090 |  5.480 |  3.727 |   2.302 |
| ausgrid   | F08        | M03      |  89.670 |     5.190 |     5.150 |   1.780 |    98.220 |  5.370 |  3.715 |   2.329 |
| ausgrid   | F08        | M02      |  88.490 |     5.830 |     5.680 |   2.490 |    94.420 |  5.150 |  4.412 |   3.160 |
| ausgrid   | F08        | M05      |  89.730 |     5.030 |     5.240 |   2.230 |    96.490 |  5.350 |  3.733 |   2.306 |
| ausgrid   | F08        | M06      |  90.130 |     4.770 |     5.100 |   1.520 |    98.940 |  4.400 |  3.960 |   2.628 |
| ausgrid   | F08        | M07      |  89.770 |     5.020 |     5.210 |   6.150 |    67.650 |  5.740 |  3.665 |   2.133 |
| ausgrid   | F08        | M09      |  90.430 |     4.610 |     4.950 |   2.710 |    94.370 |  1.520 |  3.397 |   2.149 |
| ausgrid   | F08        | M12      |  89.890 |     5.070 |     5.040 |   1.180 |    99.940 |  0.410 |  3.373 |   2.135 |
| ausgrid   | F08        | M10      |  90.280 |     4.760 |     4.950 |   2.040 |    98.440 |  3.870 |  3.880 |   2.626 |
| ausgrid   | F08        | M14      |  90.270 |     5.030 |     4.700 |   1.130 |   100.000 |  0.730 |  3.474 |   2.303 |
| ausgrid   | F08        | M15      |  92.020 |     3.560 |     4.420 |   2.710 |    96.770 |  2.190 |  3.584 |   2.495 |

Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

**Table 4. Statistical / ML / DL / FM-point backbones (Track I) (b).** `table04b_dev_nhits`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |    sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|-------:|-------:|--------:|
| london    | F06        | M01      |  89.860 |     5.150 |     4.990 |   2.430 |    94.250 |  1.990 |  3.718 |   2.405 |
| london    | F06        | M03      |  89.860 |     5.130 |     5.010 |   1.710 |    98.500 |  1.830 |  3.695 |   2.403 |
| london    | F06        | M02      |  87.600 |     6.270 |     6.130 |   3.000 |    90.250 |  4.150 |  4.578 |   3.312 |
| london    | F06        | M05      |  89.820 |     5.160 |     5.030 |   2.200 |    96.250 |  1.890 |  3.717 |   2.401 |
| london    | F06        | M06      |  90.340 |     4.870 |     4.790 |   1.330 |    99.750 |  1.520 |  3.723 |   2.441 |
| london    | F06        | M07      |  90.060 |     4.920 |     5.020 |   4.950 |    68.250 |  4.160 |  3.641 |   2.259 |
| london    | F06        | M09      |  90.290 |     4.870 |     4.840 |   3.360 |    88.000 |  1.930 |  3.593 |   2.343 |
| london    | F06        | M12      |  89.980 |     5.080 |     4.940 |   1.510 |    99.500 |  1.230 |  3.556 |   2.327 |
| london    | F06        | M10      |  90.350 |     4.840 |     4.810 |   1.790 |    99.500 |  2.080 |  4.220 |   3.058 |
| london    | F06        | M14      |  90.210 |     5.050 |     4.740 |   1.270 |   100.000 |  1.460 |  3.565 |   2.403 |
| london    | F06        | M15      |  91.340 |     4.130 |     4.540 |   2.250 |    99.250 |  2.350 |  3.874 |   2.795 |
| london    | F01        | M01      |  90.020 |     4.880 |     5.110 |   2.120 |    97.250 |  6.250 |  3.828 |   2.438 |
| london    | F01        | M03      |  89.820 |     5.090 |     5.090 |   1.830 |    97.500 |  6.450 |  3.819 |   2.443 |
| london    | F01        | M02      |  89.070 |     5.210 |     5.710 |   1.990 |    97.750 |  6.840 |  4.282 |   3.009 |
| london    | F01        | M05      |  89.900 |     4.920 |     5.180 |   1.940 |    97.500 |  6.370 |  3.825 |   2.430 |
| london    | F01        | M06      |  90.370 |     4.500 |     5.130 |   1.370 |    99.250 |  5.200 |  3.828 |   2.464 |
| london    | F01        | M07      |  90.160 |     4.840 |     5.000 |   4.880 |    69.250 |  4.030 |  3.638 |   2.266 |
| london    | F01        | M09      |  90.660 |     4.480 |     4.860 |   3.280 |    88.250 |  3.230 |  3.671 |   2.408 |
| london    | F01        | M12      |  90.100 |     4.990 |     4.920 |   1.730 |    98.750 |  1.790 |  3.631 |   2.375 |
| london    | F01        | M10      |  90.570 |     4.520 |     4.910 |   1.760 |    98.500 |  5.030 |  3.906 |   2.685 |
| london    | F01        | M14      |  90.330 |     5.010 |     4.660 |   1.390 |    99.750 |  1.880 |  3.609 |   2.435 |
| london    | F01        | M15      |  91.830 |     3.600 |     4.570 |   2.670 |    96.000 |  4.030 |  3.826 |   2.733 |
| london    | F03        | M01      |  89.910 |     5.080 |     5.010 |   2.140 |    96.000 |  5.040 |  3.801 |   2.405 |
| london    | F03        | M03      |  89.820 |     5.160 |     5.020 |   1.780 |    97.500 |  5.340 |  3.789 |   2.406 |
| london    | F03        | M02      |  88.820 |     5.650 |     5.530 |   2.130 |    97.000 |  6.510 |  4.278 |   3.009 |
| london    | F03        | M05      |  89.850 |     5.100 |     5.050 |   2.010 |    96.000 |  5.100 |  3.799 |   2.400 |
| london    | F03        | M06      |  90.180 |     4.930 |     4.890 |   1.440 |    99.000 |  4.290 |  3.797 |   2.452 |
| london    | F03        | M07      |  90.150 |     4.850 |     5.000 |   4.880 |    69.500 |  4.020 |  3.637 |   2.263 |
| london    | F03        | M09      |  90.740 |     4.450 |     4.810 |   3.110 |    89.750 |  2.900 |  3.650 |   2.403 |
| london    | F03        | M12      |  90.030 |     5.000 |     4.970 |   1.380 |    99.250 |  1.220 |  3.610 |   2.364 |
| london    | F03        | M10      |  90.320 |     4.890 |     4.790 |   1.610 |    99.500 |  4.530 |  4.232 |   3.088 |
| london    | F03        | M14      |  90.260 |     5.000 |     4.740 |   1.290 |   100.000 |  1.890 |  3.824 |   2.626 |
| london    | F03        | M15      |  92.140 |     3.720 |     4.130 |   3.000 |    93.750 |  3.620 |  3.917 |   2.846 |
| london    | F05        | M01      |  90.040 |     4.890 |     5.070 |   2.520 |    94.750 |  7.840 |  4.036 |   2.639 |
| london    | F05        | M03      |  89.990 |     4.950 |     5.060 |   1.630 |    98.750 |  6.820 |  3.983 |   2.618 |
| london    | F05        | M02      |  88.870 |     5.500 |     5.630 |   2.300 |    94.750 |  6.330 |  4.377 |   3.089 |
| london    | F05        | M05      |  89.930 |     4.920 |     5.150 |   2.240 |    96.000 |  7.840 |  4.032 |   2.629 |
| london    | F05        | M06      |  90.780 |     4.420 |     4.810 |   1.580 |    99.250 |  5.140 |  4.003 |   2.695 |
| london    | F05        | M07      |  90.130 |     4.860 |     5.010 |   4.910 |    69.750 |  4.130 |  3.636 |   2.264 |
| london    | F05        | M09      |  90.730 |     4.450 |     4.820 |   2.960 |    90.250 |  4.120 |  3.893 |   2.661 |
| london    | F05        | M12      |  90.120 |     4.920 |     4.960 |   1.360 |    99.500 |  2.840 |  3.811 |   2.583 |
| london    | F05        | M10      |  90.550 |     4.600 |     4.850 |   1.740 |    99.000 |  4.520 |  4.339 |   3.197 |
| london    | F05        | M14      |  90.250 |     4.910 |     4.840 |   1.220 |    99.750 |  3.040 |  3.790 |   2.615 |
| london    | F05        | M15      |  91.410 |     3.890 |     4.700 |   2.250 |    97.750 |  3.790 |  3.908 |   2.825 |
| ausgrid   | F06        | M01      |  89.800 |     5.040 |     5.160 |   2.700 |    94.140 |  3.980 |  3.601 |   2.315 |
| ausgrid   | F06        | M03      |  89.940 |     4.920 |     5.140 |   1.830 |    99.160 |  4.160 |  3.574 |   2.315 |
| ausgrid   | F06        | M02      |  88.150 |     5.890 |     5.960 |   2.910 |    90.620 |  4.020 |  4.230 |   3.055 |
| ausgrid   | F06        | M05      |  89.790 |     4.990 |     5.210 |   2.320 |    96.150 |  3.990 |  3.603 |   2.311 |
| ausgrid   | F06        | M06      |  90.580 |     4.630 |     4.790 |   1.550 |    98.830 |  3.270 |  3.588 |   2.414 |
| ausgrid   | F06        | M07      |  89.800 |     4.950 |     5.240 |   5.950 |    65.160 |  6.460 |  3.481 |   2.068 |
| ausgrid   | F06        | M09      |  90.410 |     4.640 |     4.960 |   3.790 |    86.430 |  2.470 |  3.378 |   2.226 |
| ausgrid   | F06        | M12      |  90.070 |     4.900 |     5.040 |   1.370 |   100.000 |  1.330 |  3.328 |   2.205 |
| ausgrid   | F06        | M10      |  90.640 |     4.500 |     4.860 |   2.160 |    97.490 |  3.310 |  3.594 |   2.422 |
| ausgrid   | F06        | M14      |  90.260 |     4.880 |     4.860 |   1.190 |   100.000 |  1.610 |  3.313 |   2.252 |
| ausgrid   | F06        | M15      |  91.780 |     3.820 |     4.390 |   2.680 |    97.150 |  2.830 |  3.600 |   2.603 |
| ausgrid   | F01        | M01      |  89.450 |     5.250 |     5.300 |   2.600 |    92.800 | 12.240 |  3.764 |   2.370 |
| ausgrid   | F01        | M03      |  89.700 |     5.080 |     5.220 |   1.940 |    97.490 | 10.850 |  3.730 |   2.387 |
| ausgrid   | F01        | M02      |  88.880 |     5.490 |     5.630 |   2.560 |    95.140 |  9.140 |  4.103 |   2.852 |
| ausgrid   | F01        | M05      |  89.700 |     5.130 |     5.180 |   1.810 |    98.160 | 10.580 |  3.742 |   2.410 |
| ausgrid   | F01        | M06      |  90.220 |     4.690 |     5.080 |   1.950 |    97.320 | 10.080 |  3.739 |   2.442 |
| ausgrid   | F01        | M07      |  89.690 |     4.920 |     5.390 |   6.170 |    64.990 |  7.120 |  3.515 |   2.049 |
| ausgrid   | F01        | M09      |  90.510 |     4.520 |     4.970 |   4.160 |    78.890 |  3.520 |  3.472 |   2.284 |
| ausgrid   | F01        | M12      |  89.990 |     4.940 |     5.070 |   1.400 |    99.660 |  1.550 |  3.409 |   2.248 |
| ausgrid   | F01        | M10      |  90.480 |     4.720 |     4.810 |   2.040 |    97.650 |  8.880 |  4.035 |   2.839 |
| ausgrid   | F01        | M14      |  90.180 |     4.930 |     4.890 |   1.280 |    99.830 |  1.580 |  3.356 |   2.259 |
| ausgrid   | F01        | M15      |  92.290 |     3.420 |     4.280 |   3.210 |    90.620 |  4.760 |  3.561 |   2.609 |
| ausgrid   | F03        | M01      |  89.830 |     4.990 |     5.180 |   1.970 |    97.650 |  7.190 |  3.709 |   2.336 |
| ausgrid   | F03        | M03      |  89.960 |     4.900 |     5.130 |   1.530 |    98.990 |  7.030 |  3.678 |   2.356 |
| ausgrid   | F03        | M02      |  88.650 |     5.600 |     5.750 |   2.420 |    94.300 |  6.300 |  4.198 |   2.981 |
| ausgrid   | F03        | M05      |  89.850 |     4.980 |     5.180 |   1.820 |    98.160 |  7.010 |  3.709 |   2.341 |
| ausgrid   | F03        | M06      |  90.240 |     4.690 |     5.070 |   1.650 |    99.160 |  7.290 |  3.714 |   2.409 |
| ausgrid   | F03        | M07      |  89.800 |     4.960 |     5.240 |   5.950 |    64.490 |  6.400 |  3.481 |   2.070 |
| ausgrid   | F03        | M09      |  90.640 |     4.360 |     5.000 |   3.570 |    86.930 |  3.090 |  3.441 |   2.261 |
| ausgrid   | F03        | M12      |  90.060 |     4.880 |     5.060 |   1.350 |    99.660 |  1.780 |  3.383 |   2.233 |
| ausgrid   | F03        | M10      |  90.610 |     4.590 |     4.800 |   1.720 |    98.830 |  5.790 |  3.689 |   2.454 |
| ausgrid   | F03        | M14      |  90.300 |     4.870 |     4.830 |   1.270 |    99.830 |  2.140 |  3.349 |   2.264 |
| ausgrid   | F03        | M15      |  92.120 |     3.580 |     4.300 |   2.820 |    95.810 |  3.210 |  3.622 |   2.653 |
| ausgrid   | F05        | M01      |  89.960 |     4.840 |     5.200 |   2.110 |    97.820 |  8.360 |  3.818 |   2.473 |
| ausgrid   | F05        | M03      |  89.950 |     4.940 |     5.110 |   1.620 |    98.990 |  7.680 |  3.775 |   2.476 |
| ausgrid   | F05        | M02      |  88.520 |     5.770 |     5.710 |   2.680 |    91.960 |  5.100 |  4.205 |   2.982 |
| ausgrid   | F05        | M05      |  89.910 |     4.870 |     5.230 |   1.890 |    97.990 |  8.270 |  3.817 |   2.470 |
| ausgrid   | F05        | M06      |  90.590 |     4.510 |     4.910 |   1.790 |    97.820 |  6.970 |  3.811 |   2.562 |
| ausgrid   | F05        | M07      |  89.810 |     4.950 |     5.240 |   5.950 |    64.990 |  6.370 |  3.480 |   2.071 |
| ausgrid   | F05        | M09      |  90.700 |     4.360 |     4.930 |   3.030 |    91.120 |  4.050 |  3.639 |   2.500 |
| ausgrid   | F05        | M12      |  90.120 |     4.890 |     4.990 |   1.480 |    99.160 |  3.200 |  3.555 |   2.427 |
| ausgrid   | F05        | M10      |  90.800 |     4.400 |     4.800 |   1.930 |    98.660 |  5.650 |  3.777 |   2.576 |
| ausgrid   | F05        | M14      |  90.350 |     4.870 |     4.790 |   1.350 |    99.160 |  3.590 |  3.515 |   2.452 |
| ausgrid   | F05        | M15      |  91.710 |     3.780 |     4.510 |   2.230 |    99.330 |  4.030 |  3.673 |   2.723 |

Pooled over the 4 development cells (EXPLORATORY). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

**Table 5. AdaptV pools.** `table05_adaptv`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |   sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|------:|-------:|--------:|
| london    | AV-P0      | M01      |  90.150 |     4.840 |     5.010 |   2.470 |    95.420 | 6.030 |  3.583 |   2.281 |
| london    | AV-P0      | M03      |  89.900 |     5.050 |     5.060 |   1.530 |    98.500 | 6.340 |  3.570 |   2.296 |
| london    | AV-P0      | M02      |  89.370 |     5.260 |     5.360 |   2.060 |    96.580 | 6.970 |  3.966 |   2.786 |
| london    | AV-P0      | M05      |  90.020 |     4.890 |     5.090 |   2.060 |    96.670 | 5.990 |  3.588 |   2.278 |
| london    | AV-P0      | M06      |  90.340 |     4.650 |     5.010 |   1.550 |    98.670 | 5.210 |  3.587 |   2.289 |
| london    | AV-P0      | M07      |  89.990 |     4.960 |     5.050 |   5.450 |    69.250 | 5.070 |  3.527 |   2.166 |
| london    | AV-P0      | M09      |  90.620 |     4.540 |     4.840 |   2.980 |    91.080 | 2.940 |  3.464 |   2.286 |
| london    | AV-P0      | M12      |  90.010 |     5.010 |     4.980 |   1.290 |    99.580 | 1.660 |  3.433 |   2.263 |
| london    | AV-P0      | M10      |  90.650 |     4.580 |     4.780 |   1.940 |    98.080 | 5.170 |  3.759 |   2.611 |
| london    | AV-P0      | M14      |  90.130 |     4.990 |     4.880 |   1.080 |    99.670 | 1.930 |  3.422 |   2.316 |
| london    | AV-P0      | M15      |  92.200 |     3.540 |     4.260 |   2.730 |    96.500 | 4.040 |  3.641 |   2.669 |
| london    | AV-P3      | M01      |  90.030 |     4.960 |     5.000 |   2.590 |    94.330 | 3.040 |  3.494 |   2.182 |
| london    | AV-P3      | M03      |  89.800 |     5.160 |     5.040 |   1.670 |    98.420 | 3.060 |  3.484 |   2.195 |
| london    | AV-P3      | M02      |  88.750 |     5.720 |     5.530 |   2.280 |    95.500 | 3.760 |  4.070 |   2.885 |
| london    | AV-P3      | M05      |  89.930 |     5.000 |     5.070 |   2.220 |    96.080 | 2.980 |  3.496 |   2.179 |
| london    | AV-P3      | M06      |  90.460 |     4.730 |     4.810 |   1.510 |    99.080 | 2.000 |  3.510 |   2.237 |
| london    | AV-P3      | M07      |  89.970 |     4.990 |     5.050 |   5.480 |    69.080 | 5.120 |  3.526 |   2.166 |
| london    | AV-P3      | M09      |  90.430 |     4.690 |     4.890 |   2.870 |    93.250 | 1.840 |  3.394 |   2.180 |
| london    | AV-P3      | M12      |  89.940 |     5.060 |     5.000 |   1.410 |    98.920 | 1.360 |  3.376 |   2.174 |
| london    | AV-P3      | M10      |  90.410 |     4.770 |     4.830 |   1.740 |    99.000 | 2.450 |  3.869 |   2.737 |
| london    | AV-P3      | M14      |  90.140 |     5.050 |     4.810 |   1.250 |    99.330 | 1.840 |  3.372 |   2.240 |
| london    | AV-P3      | M15      |  91.460 |     4.070 |     4.470 |   2.310 |    98.750 | 2.020 |  3.615 |   2.590 |
| london    | AV-P6      | M01      |  90.140 |     4.880 |     4.970 |   2.790 |    93.670 | 3.780 |  3.477 |   2.175 |
| london    | AV-P6      | M03      |  89.830 |     5.120 |     5.050 |   1.680 |    98.330 | 4.080 |  3.465 |   2.182 |
| london    | AV-P6      | M02      |  89.210 |     5.410 |     5.380 |   2.250 |    95.580 | 4.560 |  3.923 |   2.757 |
| london    | AV-P6      | M05      |  90.010 |     4.920 |     5.070 |   2.290 |    95.920 | 3.700 |  3.483 |   2.176 |
| london    | AV-P6      | M06      |  90.480 |     4.700 |     4.820 |   1.600 |    98.750 | 2.910 |  3.480 |   2.215 |
| london    | AV-P6      | M07      |  90.000 |     4.960 |     5.050 |   5.460 |    69.330 | 5.080 |  3.526 |   2.166 |
| london    | AV-P6      | M09      |  90.530 |     4.640 |     4.830 |   3.180 |    90.830 | 1.940 |  3.375 |   2.189 |
| london    | AV-P6      | M12      |  89.960 |     5.050 |     4.990 |   1.450 |    99.000 | 1.010 |  3.351 |   2.170 |
| london    | AV-P6      | M10      |  90.470 |     4.720 |     4.820 |   2.040 |    97.330 | 3.150 |  3.739 |   2.606 |
| london    | AV-P6      | M14      |  90.080 |     5.030 |     4.880 |   1.170 |    99.420 | 1.360 |  3.347 |   2.229 |
| london    | AV-P6      | M15      |  91.770 |     3.830 |     4.400 |   2.570 |    97.500 | 2.590 |  3.552 |   2.529 |
| ausgrid   | AV-P0      | M01      |  89.920 |     4.920 |     5.150 |   2.230 |    96.540 | 8.540 |  3.784 |   2.374 |
| ausgrid   | AV-P0      | M03      |  89.820 |     5.050 |     5.130 |   1.710 |    98.440 | 8.750 |  3.770 |   2.382 |
| ausgrid   | AV-P0      | M02      |  88.660 |     5.620 |     5.730 |   2.440 |    95.150 | 9.090 |  4.471 |   3.170 |
| ausgrid   | AV-P0      | M05      |  89.870 |     4.940 |     5.180 |   2.050 |    97.430 | 8.490 |  3.785 |   2.373 |
| ausgrid   | AV-P0      | M06      |  90.370 |     4.650 |     4.980 |   1.530 |    99.220 | 7.280 |  3.984 |   2.679 |
| ausgrid   | AV-P0      | M07      |  89.760 |     5.020 |     5.220 |   6.140 |    67.260 | 5.720 |  3.658 |   2.129 |
| ausgrid   | AV-P0      | M09      |  90.620 |     4.480 |     4.900 |   2.820 |    93.870 | 3.030 |  3.580 |   2.361 |
| ausgrid   | AV-P0      | M12      |  89.990 |     5.030 |     4.970 |   1.390 |    99.550 | 1.680 |  3.549 |   2.333 |
| ausgrid   | AV-P0      | M10      |  90.480 |     4.660 |     4.870 |   1.850 |    98.610 | 7.080 |  3.821 |   2.547 |
| ausgrid   | AV-P0      | M14      |  90.210 |     5.020 |     4.770 |   1.220 |    99.890 | 1.940 |  3.593 |   2.443 |
| ausgrid   | AV-P0      | M15      |  91.870 |     3.710 |     4.420 |   2.580 |    97.160 | 4.130 |  3.822 |   2.763 |
| ausgrid   | AV-P3      | M01      |  89.780 |     5.040 |     5.170 |   2.460 |    94.700 | 5.430 |  3.723 |   2.302 |
| ausgrid   | AV-P3      | M03      |  89.590 |     5.240 |     5.170 |   1.950 |    97.320 | 5.450 |  3.713 |   2.314 |
| ausgrid   | AV-P3      | M02      |  88.350 |     5.890 |     5.760 |   2.660 |    93.640 | 5.300 |  4.514 |   3.246 |
| ausgrid   | AV-P3      | M05      |  89.690 |     5.070 |     5.230 |   2.160 |    96.370 | 5.320 |  3.730 |   2.306 |
| ausgrid   | AV-P3      | M06      |  90.250 |     4.790 |     4.960 |   1.640 |    98.550 | 4.130 |  4.014 |   2.706 |
| ausgrid   | AV-P3      | M07      |  89.770 |     5.020 |     5.210 |   6.140 |    67.600 | 5.720 |  3.665 |   2.134 |
| ausgrid   | AV-P3      | M09      |  90.440 |     4.590 |     4.960 |   2.820 |    93.640 | 1.590 |  3.531 |   2.296 |
| ausgrid   | AV-P3      | M12      |  89.880 |     5.080 |     5.050 |   1.570 |    99.220 | 0.900 |  3.508 |   2.273 |
| ausgrid   | AV-P3      | M10      |  90.150 |     4.860 |     4.990 |   2.060 |    97.880 | 4.070 |  3.910 |   2.645 |
| ausgrid   | AV-P3      | M14      |  90.050 |     5.100 |     4.850 |   1.300 |    99.610 | 1.220 |  3.515 |   2.348 |
| ausgrid   | AV-P3      | M15      |  91.640 |     3.880 |     4.480 |   2.500 |    98.380 | 1.820 |  3.793 |   2.710 |
| ausgrid   | AV-P6      | M01      |  89.820 |     5.030 |     5.150 |   2.410 |    95.150 | 6.680 |  3.687 |   2.287 |
| ausgrid   | AV-P6      | M03      |  89.670 |     5.180 |     5.160 |   1.910 |    97.490 | 6.880 |  3.678 |   2.293 |
| ausgrid   | AV-P6      | M02      |  88.480 |     5.790 |     5.730 |   2.560 |    94.260 | 6.950 |  4.492 |   3.226 |
| ausgrid   | AV-P6      | M05      |  89.730 |     5.060 |     5.210 |   2.110 |    96.600 | 6.610 |  3.693 |   2.288 |
| ausgrid   | AV-P6      | M06      |  90.190 |     4.810 |     5.000 |   1.510 |    99.110 | 5.680 |  3.700 |   2.386 |
| ausgrid   | AV-P6      | M07      |  89.770 |     5.020 |     5.210 |   6.140 |    67.430 | 5.740 |  3.664 |   2.134 |
| ausgrid   | AV-P6      | M09      |  90.460 |     4.620 |     4.910 |   2.830 |    93.310 | 1.980 |  3.512 |   2.293 |
| ausgrid   | AV-P6      | M12      |  89.930 |     5.060 |     5.010 |   1.520 |    99.610 | 1.040 |  3.488 |   2.266 |
| ausgrid   | AV-P6      | M10      |  90.310 |     4.760 |     4.930 |   2.020 |    97.990 | 5.410 |  3.831 |   2.559 |
| ausgrid   | AV-P6      | M14      |  90.140 |     5.060 |     4.800 |   1.310 |    99.780 | 1.310 |  3.491 |   2.337 |
| ausgrid   | AV-P6      | M15      |  91.760 |     3.840 |     4.400 |   2.550 |    98.550 | 2.670 |  3.769 |   2.724 |

Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

**Table 5. AdaptV pools (b).** `table05b_dev_adaptv`

| dataset   | backbone   | method   |   cover |   miss_lo |   miss_hi |   rmsce |   within5 |   sce |   wink |   width |
|:----------|:-----------|:---------|--------:|----------:|----------:|--------:|----------:|------:|-------:|--------:|
| london    | AV-P0      | M01      |  89.930 |     5.010 |     5.070 |   2.370 |    95.250 | 4.820 |  3.700 |   2.344 |
| london    | AV-P0      | M03      |  89.780 |     5.160 |     5.060 |   1.800 |    97.750 | 5.100 |  3.684 |   2.339 |
| london    | AV-P0      | M02      |  88.680 |     5.660 |     5.660 |   2.320 |    95.250 | 6.360 |  4.227 |   2.967 |
| london    | AV-P0      | M05      |  89.830 |     5.040 |     5.130 |   2.120 |    96.000 | 4.890 |  3.698 |   2.335 |
| london    | AV-P0      | M06      |  90.350 |     4.720 |     4.930 |   1.390 |    99.500 | 3.930 |  3.705 |   2.410 |
| london    | AV-P0      | M07      |  90.150 |     4.850 |     5.000 |   4.890 |    69.000 | 4.030 |  3.637 |   2.263 |
| london    | AV-P0      | M09      |  90.550 |     4.600 |     4.850 |   2.840 |    92.000 | 3.120 |  3.593 |   2.356 |
| london    | AV-P0      | M12      |  89.920 |     5.060 |     5.020 |   1.340 |    99.250 | 1.630 |  3.566 |   2.334 |
| london    | AV-P0      | M10      |  90.120 |     4.910 |     4.970 |   1.620 |    99.000 | 4.420 |  4.176 |   3.032 |
| london    | AV-P0      | M14      |  90.070 |     5.060 |     4.880 |   1.180 |    99.250 | 1.760 |  3.557 |   2.386 |
| london    | AV-P0      | M15      |  91.540 |     3.920 |     4.540 |   2.350 |    97.750 | 3.640 |  3.778 |   2.699 |
| london    | AV-P2      | M01      |  89.900 |     5.060 |     5.040 |   2.500 |    93.750 | 4.270 |  3.659 |   2.317 |
| london    | AV-P2      | M03      |  89.740 |     5.190 |     5.070 |   1.990 |    97.000 | 4.580 |  3.646 |   2.310 |
| london    | AV-P2      | M02      |  88.460 |     5.820 |     5.720 |   2.520 |    94.500 | 5.890 |  4.283 |   3.031 |
| london    | AV-P2      | M05      |  89.790 |     5.100 |     5.110 |   2.250 |    96.000 | 4.370 |  3.656 |   2.307 |
| london    | AV-P2      | M06      |  90.270 |     4.870 |     4.860 |   1.240 |    99.500 | 3.390 |  3.671 |   2.395 |
| london    | AV-P2      | M07      |  90.150 |     4.850 |     5.000 |   4.910 |    69.500 | 4.070 |  3.637 |   2.263 |
| london    | AV-P2      | M09      |  90.480 |     4.670 |     4.850 |   2.860 |    91.500 | 2.570 |  3.560 |   2.320 |
| london    | AV-P2      | M12      |  89.970 |     5.090 |     4.950 |   1.680 |    98.250 | 1.350 |  3.530 |   2.290 |
| london    | AV-P2      | M10      |  89.870 |     5.080 |     5.060 |   1.660 |    98.750 | 4.160 |  4.232 |   3.087 |
| london    | AV-P2      | M14      |  90.050 |     5.070 |     4.880 |   1.200 |    99.750 | 1.350 |  3.534 |   2.366 |
| london    | AV-P2      | M15      |  91.320 |     4.100 |     4.580 |   2.230 |    98.500 | 2.990 |  3.758 |   2.670 |
| london    | AV-P6      | M01      |  89.870 |     5.100 |     5.030 |   2.620 |    94.000 | 3.000 |  3.591 |   2.230 |
| london    | AV-P6      | M03      |  89.740 |     5.200 |     5.060 |   1.920 |    97.250 | 3.160 |  3.575 |   2.224 |
| london    | AV-P6      | M02      |  88.480 |     5.870 |     5.650 |   2.450 |    94.750 | 4.480 |  4.215 |   2.971 |
| london    | AV-P6      | M05      |  89.780 |     5.130 |     5.090 |   2.310 |    95.250 | 3.040 |  3.588 |   2.222 |
| london    | AV-P6      | M06      |  90.500 |     4.770 |     4.730 |   1.430 |    99.750 | 2.490 |  3.589 |   2.315 |
| london    | AV-P6      | M07      |  90.150 |     4.850 |     5.000 |   4.920 |    69.250 | 4.060 |  3.637 |   2.263 |
| london    | AV-P6      | M09      |  90.420 |     4.750 |     4.830 |   2.880 |    92.750 | 2.000 |  3.500 |   2.253 |
| london    | AV-P6      | M12      |  89.960 |     5.070 |     4.970 |   1.460 |    99.250 | 1.040 |  3.473 |   2.228 |
| london    | AV-P6      | M10      |  89.890 |     5.100 |     5.010 |   1.630 |    99.500 | 2.790 |  4.167 |   3.024 |
| london    | AV-P6      | M14      |  90.160 |     5.070 |     4.770 |   1.240 |    99.750 | 1.180 |  3.825 |   2.668 |
| london    | AV-P6      | M15      |  91.600 |     3.980 |     4.410 |   2.370 |    98.750 | 2.540 |  3.719 |   2.637 |
| london    | AV-P7      | M01      |  89.880 |     5.090 |     5.030 |   2.630 |    93.250 | 3.020 |  3.589 |   2.230 |
| london    | AV-P7      | M03      |  89.760 |     5.140 |     5.100 |   1.770 |    98.250 | 3.160 |  3.574 |   2.229 |
| london    | AV-P7      | M02      |  88.500 |     5.860 |     5.640 |   2.440 |    95.500 | 4.400 |  4.219 |   2.976 |
| london    | AV-P7      | M05      |  89.790 |     5.120 |     5.090 |   2.320 |    95.250 | 3.070 |  3.586 |   2.222 |
| london    | AV-P7      | M06      |  90.340 |     4.920 |     4.740 |   1.270 |   100.000 | 2.310 |  3.595 |   2.325 |
| london    | AV-P7      | M07      |  90.160 |     4.850 |     5.000 |   4.920 |    68.750 | 4.070 |  3.637 |   2.263 |
| london    | AV-P7      | M09      |  90.430 |     4.750 |     4.820 |   2.890 |    92.750 | 1.960 |  3.499 |   2.252 |
| london    | AV-P7      | M12      |  89.940 |     5.080 |     4.980 |   1.440 |    99.250 | 0.980 |  3.473 |   2.228 |
| london    | AV-P7      | M10      |  89.900 |     5.100 |     5.010 |   1.640 |    99.250 | 2.780 |  4.171 |   3.029 |
| london    | AV-P7      | M14      |  90.140 |     5.070 |     4.790 |   1.210 |   100.000 | 1.150 |  3.827 |   2.667 |
| london    | AV-P7      | M15      |  91.610 |     3.980 |     4.410 |   2.380 |    98.250 | 2.520 |  3.721 |   2.638 |
| ausgrid   | AV-P0      | M01      |  89.800 |     5.020 |     5.180 |   2.080 |    98.160 | 7.160 |  3.539 |   2.248 |
| ausgrid   | AV-P0      | M03      |  89.810 |     5.020 |     5.170 |   1.660 |    99.330 | 7.120 |  3.523 |   2.261 |
| ausgrid   | AV-P0      | M02      |  88.430 |     5.790 |     5.780 |   2.640 |    93.800 | 6.730 |  4.083 |   2.893 |
| ausgrid   | AV-P0      | M05      |  89.770 |     5.030 |     5.200 |   1.970 |    98.490 | 7.160 |  3.539 |   2.246 |
| ausgrid   | AV-P0      | M06      |  90.330 |     4.660 |     5.010 |   1.570 |    99.330 | 6.610 |  3.538 |   2.313 |
| ausgrid   | AV-P0      | M07      |  89.800 |     4.950 |     5.250 |   5.970 |    64.990 | 6.530 |  3.482 |   2.069 |
| ausgrid   | AV-P0      | M09      |  90.540 |     4.540 |     4.930 |   3.360 |    88.270 | 3.110 |  3.343 |   2.218 |
| ausgrid   | AV-P0      | M12      |  90.070 |     4.940 |     4.990 |   1.480 |    99.500 | 1.790 |  3.301 |   2.184 |
| ausgrid   | AV-P0      | M10      |  90.460 |     4.680 |     4.860 |   1.790 |    99.160 | 5.670 |  3.535 |   2.353 |
| ausgrid   | AV-P0      | M14      |  90.240 |     4.930 |     4.830 |   1.240 |   100.000 | 1.880 |  3.279 |   2.222 |
| ausgrid   | AV-P0      | M15      |  92.070 |     3.640 |     4.290 |   2.680 |    97.320 | 4.050 |  3.545 |   2.619 |
| ausgrid   | AV-P2      | M01      |  89.850 |     4.960 |     5.190 |   2.110 |    98.660 | 6.340 |  3.496 |   2.221 |
| ausgrid   | AV-P2      | M03      |  89.780 |     5.030 |     5.190 |   1.850 |    99.160 | 6.670 |  3.485 |   2.220 |
| ausgrid   | AV-P2      | M02      |  88.320 |     5.790 |     5.890 |   2.700 |    92.960 | 6.140 |  4.113 |   2.928 |
| ausgrid   | AV-P2      | M05      |  89.800 |     4.980 |     5.220 |   1.940 |    98.660 | 6.380 |  3.497 |   2.215 |
| ausgrid   | AV-P2      | M06      |  90.410 |     4.660 |     4.940 |   1.480 |    99.330 | 5.470 |  3.517 |   2.328 |
| ausgrid   | AV-P2      | M07      |  89.790 |     4.950 |     5.260 |   5.980 |    64.660 | 6.610 |  3.481 |   2.068 |
| ausgrid   | AV-P2      | M09      |  90.490 |     4.570 |     4.930 |   3.200 |    90.450 | 2.900 |  3.322 |   2.199 |
| ausgrid   | AV-P2      | M12      |  89.980 |     4.950 |     5.080 |   1.320 |    99.830 | 1.510 |  3.291 |   2.174 |
| ausgrid   | AV-P2      | M10      |  90.300 |     4.740 |     4.960 |   1.840 |    98.990 | 4.850 |  3.875 |   2.739 |
| ausgrid   | AV-P2      | M14      |  90.220 |     4.920 |     4.850 |   1.220 |   100.000 | 1.800 |  3.273 |   2.211 |
| ausgrid   | AV-P2      | M15      |  91.930 |     3.700 |     4.360 |   2.560 |    97.990 | 3.850 |  3.540 |   2.600 |
| ausgrid   | AV-P6      | M01      |  89.870 |     4.980 |     5.150 |   2.200 |    97.990 | 5.580 |  3.434 |   2.160 |
| ausgrid   | AV-P6      | M03      |  89.790 |     5.030 |     5.190 |   1.830 |    98.830 | 5.770 |  3.428 |   2.169 |
| ausgrid   | AV-P6      | M02      |  88.270 |     5.900 |     5.830 |   2.780 |    91.790 | 5.510 |  4.076 |   2.897 |
| ausgrid   | AV-P6      | M05      |  89.800 |     5.000 |     5.200 |   2.020 |    98.160 | 5.600 |  3.436 |   2.153 |
| ausgrid   | AV-P6      | M06      |  90.500 |     4.740 |     4.760 |   1.520 |    98.990 | 4.650 |  3.463 |   2.301 |
| ausgrid   | AV-P6      | M07      |  89.780 |     4.950 |     5.270 |   6.010 |    64.990 | 6.750 |  3.483 |   2.069 |
| ausgrid   | AV-P6      | M09      |  90.440 |     4.640 |     4.930 |   3.100 |    90.790 | 2.790 |  3.283 |   2.148 |
| ausgrid   | AV-P6      | M12      |  89.970 |     4.970 |     5.060 |   1.420 |    99.500 | 1.760 |  3.256 |   2.126 |
| ausgrid   | AV-P6      | M10      |  90.310 |     4.750 |     4.940 |   1.900 |    98.830 | 4.220 |  3.822 |   2.688 |
| ausgrid   | AV-P6      | M14      |  90.220 |     4.930 |     4.850 |   1.320 |    99.830 | 2.100 |  3.243 |   2.173 |
| ausgrid   | AV-P6      | M15      |  91.880 |     3.790 |     4.330 |   2.410 |    99.160 | 3.290 |  3.524 |   2.597 |
| ausgrid   | AV-P7      | M01      |  89.860 |     4.990 |     5.150 |   2.200 |    97.490 | 5.550 |  3.433 |   2.161 |
| ausgrid   | AV-P7      | M03      |  89.800 |     5.020 |     5.180 |   1.760 |    98.830 | 5.780 |  3.426 |   2.169 |
| ausgrid   | AV-P7      | M02      |  88.270 |     5.910 |     5.830 |   2.780 |    91.620 | 5.350 |  4.076 |   2.898 |
| ausgrid   | AV-P7      | M05      |  89.790 |     5.010 |     5.200 |   2.010 |    97.820 | 5.590 |  3.435 |   2.153 |
| ausgrid   | AV-P7      | M06      |  90.520 |     4.740 |     4.740 |   1.510 |    98.830 | 4.600 |  3.464 |   2.308 |
| ausgrid   | AV-P7      | M07      |  89.780 |     4.960 |     5.270 |   6.020 |    64.660 | 6.770 |  3.483 |   2.069 |
| ausgrid   | AV-P7      | M09      |  90.430 |     4.650 |     4.920 |   3.120 |    89.780 | 2.820 |  3.280 |   2.146 |
| ausgrid   | AV-P7      | M12      |  89.980 |     4.970 |     5.050 |   1.410 |    99.500 | 1.680 |  3.255 |   2.125 |
| ausgrid   | AV-P7      | M10      |  90.310 |     4.760 |     4.940 |   1.890 |    98.320 | 4.130 |  3.826 |   2.693 |
| ausgrid   | AV-P7      | M14      |  90.210 |     4.940 |     4.840 |   1.320 |    99.830 | 2.090 |  3.242 |   2.172 |
| ausgrid   | AV-P7      | M15      |  91.880 |     3.800 |     4.330 |   2.420 |    98.660 | 3.270 |  3.524 |   2.596 |

Pooled over the 4 development cells (EXPLORATORY). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

## 7. Native vs residual intervals
* **Chronos-2: prefer the native interval.** Calibrated by M14 it has interval score 3.168 / 3.006
  (Ausgrid / London), against 3.253 / 3.077 for residual intervals around the quantile-average point and
  3.381 / 3.187 around the median.
* **TimesFM-2.5: the two are comparable.** M14 gives 3.421 / 3.193 for the native-pair base vs 3.474 / 3.190 for the
  mean-head residual interval.
* **Residual intervals need Layer A more.** Without it they are badly state-miscalibrated (M01 SCE 2.9–5.8 pp);
  with Layer A they are as state-calibrated as native intervals.

**Table 9. Native vs residual intervals.** `table09_native_vs_residual`

| dataset   | backbone   | track      | method   |   cover |   rmsce |    sce |   wink |   width |
|:----------|:-----------|:-----------|:---------|--------:|--------:|-------:|-------:|--------:|
| london    | C2N        | II native  | M00      |  86.470 |   4.890 |  4.580 |  3.015 |   1.890 |
| london    | C2N        | II native  | M04      |  89.790 |   1.300 |  1.560 |  3.014 |   1.933 |
| london    | C2N        | II native  | M01      |  90.090 |   2.220 |  0.540 |  3.010 |   1.942 |
| london    | C2N        | II native  | M03      |  89.950 |   1.580 |  0.410 |  3.010 |   1.942 |
| london    | C2N        | II native  | M12      |  89.980 |   1.750 |  0.250 |  3.008 |   1.947 |
| london    | C2N        | II native  | M14      |  90.450 |   1.560 |  0.830 |  3.006 |   2.002 |
| london    | F07a       | I residual | M01      |  90.150 |   3.060 |  4.230 |  3.482 |   2.135 |
| london    | F07a       | I residual | M03      |  89.680 |   1.920 |  4.250 |  3.463 |   2.144 |
| london    | F07a       | I residual | M12      |  89.980 |   1.370 |  0.540 |  3.089 |   1.931 |
| london    | F07a       | I residual | M14      |  90.250 |   1.160 |  0.970 |  3.077 |   2.002 |
| london    | F07m       | I residual | M01      |  89.990 |   2.640 |  2.940 |  3.559 |   2.206 |
| london    | F07m       | I residual | M03      |  89.820 |   1.520 |  2.840 |  3.526 |   2.217 |
| london    | F07m       | I residual | M12      |  89.970 |   1.180 |  0.840 |  3.141 |   1.973 |
| london    | F07m       | I residual | M14      |  90.190 |   1.070 |  0.710 |  3.187 |   2.074 |
| london    | TFN        | II native  | M00      |  81.390 |   9.160 | 14.010 |  3.743 |   1.245 |
| london    | TFN        | II native  | M04      |  89.900 |   0.720 |  3.170 |  3.398 |   2.078 |
| london    | TFN        | II native  | M01      |  90.060 |   2.510 |  3.080 |  3.284 |   1.979 |
| london    | TFN        | II native  | M03      |  89.910 |   1.360 |  3.230 |  3.273 |   1.995 |
| london    | TFN        | II native  | M12      |  89.990 |   1.400 |  0.670 |  3.218 |   2.023 |
| london    | TFN        | II native  | M14      |  90.310 |   1.270 |  0.940 |  3.193 |   2.081 |
| london    | F08        | I residual | M01      |  90.190 |   2.980 |  3.660 |  3.488 |   2.163 |
| london    | F08        | I residual | M03      |  89.790 |   1.740 |  3.630 |  3.468 |   2.180 |
| london    | F08        | I residual | M12      |  89.960 |   1.270 |  0.610 |  3.215 |   2.030 |
| london    | F08        | I residual | M14      |  90.330 |   1.130 |  1.240 |  3.190 |   2.111 |
| ausgrid   | C2N        | II native  | M00      |  86.400 |   4.830 |  4.330 |  3.178 |   1.850 |
| ausgrid   | C2N        | II native  | M04      |  89.510 |   1.480 |  1.010 |  3.363 |   2.173 |
| ausgrid   | C2N        | II native  | M01      |  89.800 |   2.210 |  0.770 |  3.193 |   2.004 |
| ausgrid   | C2N        | II native  | M03      |  89.760 |   1.710 |  0.710 |  3.193 |   2.006 |
| ausgrid   | C2N        | II native  | M12      |  89.870 |   1.880 |  0.500 |  3.165 |   2.006 |
| ausgrid   | C2N        | II native  | M14      |  90.550 |   1.680 |  0.760 |  3.168 |   2.093 |
| ausgrid   | F07a       | I residual | M01      |  89.770 |   2.490 |  5.830 |  3.733 |   2.290 |
| ausgrid   | F07a       | I residual | M03      |  89.600 |   1.940 |  5.740 |  3.730 |   2.312 |
| ausgrid   | F07a       | I residual | M12      |  89.890 |   1.370 |  0.380 |  3.255 |   1.994 |
| ausgrid   | F07a       | I residual | M14      |  90.250 |   1.270 |  0.430 |  3.253 |   2.077 |
| ausgrid   | F07m       | I residual | M01      |  89.800 |   2.440 |  4.990 |  3.811 |   2.332 |
| ausgrid   | F07m       | I residual | M03      |  89.690 |   1.590 |  4.900 |  3.787 |   2.355 |
| ausgrid   | F07m       | I residual | M12      |  89.920 |   1.260 |  0.770 |  3.292 |   2.025 |
| ausgrid   | F07m       | I residual | M14      |  90.210 |   1.240 |  0.570 |  3.381 |   2.163 |
| ausgrid   | TFN        | II native  | M00      |  81.480 |   9.110 | 17.290 |  4.077 |   1.213 |
| ausgrid   | TFN        | II native  | M04      |  89.820 |   0.860 |  4.740 |  3.738 |   2.403 |
| ausgrid   | TFN        | II native  | M01      |  89.820 |   2.280 |  5.400 |  3.490 |   2.054 |
| ausgrid   | TFN        | II native  | M03      |  89.790 |   1.520 |  5.390 |  3.479 |   2.082 |
| ausgrid   | TFN        | II native  | M12      |  89.980 |   1.640 |  0.630 |  3.360 |   2.112 |
| ausgrid   | TFN        | II native  | M14      |  90.320 |   1.390 |  1.170 |  3.421 |   2.246 |
| ausgrid   | F08        | I residual | M01      |  89.800 |   2.530 |  5.480 |  3.727 |   2.302 |
| ausgrid   | F08        | I residual | M03      |  89.670 |   1.780 |  5.370 |  3.715 |   2.329 |
| ausgrid   | F08        | I residual | M12      |  89.890 |   1.180 |  0.410 |  3.373 |   2.135 |
| ausgrid   | F08        | I residual | M14      |  90.270 |   1.130 |  0.730 |  3.474 |   2.303 |

Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).

![](results/figures/fig13_calibration_vs_efficiency.png)
![](results/figures/fig06_interval_score_by_backbone.png)

## 8. Cold start
*[COLD pending]*

![](results/figures/fig08_cold_start.png)

**Table 10. Cold start.** `table10_cold_start`

| dataset   | bb    |   horizon | method   |       0 |       1 |     3 |     7 |    14 |     28 |
|:----------|:------|----------:|:---------|--------:|--------:|------:|------:|------:|-------:|
| ausgrid   | AV-P6 |         7 | M01      |   4.030 |   3.950 | 3.960 | 4.000 | 4.010 |  4.010 |
| ausgrid   | AV-P6 |         7 | M02      | nan     | nan     | 3.110 | 3.190 | 3.140 |  3.150 |
| ausgrid   | AV-P6 |         7 | M03      |   3.660 |   3.760 | 3.900 | 4.300 | 5.710 |  7.650 |
| ausgrid   | AV-P6 |         7 | M09      |   4.030 |   3.920 | 3.920 | 3.910 | 3.890 |  3.890 |
| ausgrid   | AV-P6 |         7 | M10      |   3.520 |   3.760 | 3.750 | 3.750 | 3.740 |  3.730 |
| ausgrid   | AV-P6 |         7 | M11      |   3.560 |   3.880 | 3.900 | 3.820 | 3.810 |  3.810 |
| ausgrid   | AV-P6 |         7 | M12      |   3.380 |   3.510 | 3.520 | 3.950 | 5.930 |  8.810 |
| ausgrid   | AV-P6 |         7 | M13      |   3.250 |   3.640 | 3.670 | 3.890 | 5.020 |  6.920 |
| ausgrid   | AV-P6 |         7 | M14      |   2.960 |   3.430 | 3.340 | 3.850 | 6.890 | 10.770 |
| ausgrid   | AV-P6 |         7 | M15      |   3.380 |   3.510 | 3.520 | 3.950 | 5.930 |  8.810 |
| ausgrid   | AV-P6 |        28 | M01      |   1.990 |   2.170 | 2.170 | 2.170 | 2.170 |  2.170 |
| ausgrid   | AV-P6 |        28 | M02      | nan     | nan     | 1.970 | 1.990 | 1.940 |  1.950 |
| ausgrid   | AV-P6 |        28 | M03      |   1.370 |   1.510 | 1.530 | 1.750 | 2.810 |  4.130 |
| ausgrid   | AV-P6 |        28 | M09      |   2.770 |   2.800 | 2.800 | 2.800 | 2.790 |  2.790 |
| ausgrid   | AV-P6 |        28 | M10      |   1.720 |   2.050 | 2.040 | 2.010 | 2.000 |  2.000 |
| ausgrid   | AV-P6 |        28 | M11      |   2.720 |   2.920 | 2.920 | 2.880 | 2.880 |  2.880 |
| ausgrid   | AV-P6 |        28 | M12      |   1.500 |   1.530 | 1.460 | 1.560 | 2.740 |  4.240 |
| ausgrid   | AV-P6 |        28 | M13      |   1.250 |   1.460 | 1.390 | 1.430 | 2.380 |  3.700 |
| ausgrid   | AV-P6 |        28 | M14      |   1.420 |   1.510 | 1.280 | 1.240 | 2.570 |  4.260 |
| ausgrid   | AV-P6 |        28 | M15      |   1.240 |   1.310 | 1.130 | 1.110 | 2.340 |  3.900 |
| ausgrid   | C2N   |         7 | M00      |   6.440 |   6.440 | 6.440 | 6.440 | 6.440 |  6.440 |
| ausgrid   | C2N   |         7 | M01      |   3.450 |   3.410 | 3.420 | 3.410 | 3.420 |  3.420 |
| ausgrid   | C2N   |         7 | M02      | nan     | nan     | 3.060 | 3.200 | 3.200 |  3.200 |
| ausgrid   | C2N   |         7 | M03      |   3.210 |   3.190 | 3.180 | 3.160 | 3.580 |  4.590 |
| ausgrid   | C2N   |         7 | M04      |   3.970 |   3.240 | 3.890 | 5.500 | 9.320 | 13.630 |
| ausgrid   | C2N   |         7 | M09      |   3.480 |   3.300 | 3.310 | 3.300 | 3.300 |  3.300 |
| ausgrid   | C2N   |         7 | M10      |   3.190 |   3.390 | 3.380 | 3.380 | 3.390 |  3.380 |
| ausgrid   | C2N   |         7 | M11      |   3.290 |   3.460 | 3.450 | 3.400 | 3.400 |  3.410 |
| ausgrid   | C2N   |         7 | M12      |   3.390 |   3.230 | 3.260 | 3.240 | 3.320 |  3.490 |
| ausgrid   | C2N   |         7 | M13      |   3.080 |   3.270 | 3.220 | 3.120 | 3.020 |  3.170 |
| ausgrid   | C2N   |         7 | M14      |   3.090 |   3.260 | 3.170 | 3.030 | 3.260 |  4.120 |
| ausgrid   | C2N   |         7 | M15      |   2.940 |   2.750 | 3.020 | 3.940 | 6.700 |  9.890 |
| ausgrid   | C2N   |        28 | M00      |   5.820 |   5.820 | 5.820 | 5.820 | 5.820 |  5.820 |
| ausgrid   | C2N   |        28 | M01      |   2.440 |   2.430 | 2.430 | 2.430 | 2.430 |  2.430 |
| ausgrid   | C2N   |        28 | M02      | nan     | nan     | 1.710 | 1.680 | 1.680 |  1.670 |
| ausgrid   | C2N   |        28 | M03      |   1.670 |   1.660 | 1.680 | 1.790 | 2.270 |  2.960 |
| ausgrid   | C2N   |        28 | M04      |   1.890 |   1.710 | 2.070 | 2.770 | 4.190 |  5.720 |
| ausgrid   | C2N   |        28 | M09      |   2.360 |   2.290 | 2.290 | 2.280 | 2.290 |  2.280 |
| ausgrid   | C2N   |        28 | M10      |   2.090 |   2.180 | 2.180 | 2.170 | 2.180 |  2.180 |
| ausgrid   | C2N   |        28 | M11      |   2.160 |   2.240 | 2.240 | 2.230 | 2.230 |  2.230 |
| ausgrid   | C2N   |        28 | M12      |   2.110 |   2.060 | 2.070 | 2.100 | 2.220 |  2.450 |
| ausgrid   | C2N   |        28 | M13      |   1.700 |   1.770 | 1.710 | 1.640 | 1.700 |  1.950 |
| ausgrid   | C2N   |        28 | M14      |   1.660 |   1.720 | 1.630 | 1.550 | 1.810 |  2.420 |
| ausgrid   | C2N   |        28 | M15      |   1.300 |   1.350 | 1.230 | 1.400 | 2.410 |  3.640 |
| london    | AV-P6 |         7 | M01      |   4.810 |   4.350 | 4.340 | 4.360 | 4.380 |  4.380 |
| london    | AV-P6 |         7 | M02      | nan     | nan     | 3.300 | 3.370 | 3.660 |  3.660 |
| london    | AV-P6 |         7 | M03      |   3.880 |   3.710 | 3.940 | 5.190 | 8.740 | 13.250 |
| london    | AV-P6 |         7 | M09      |   4.310 |   3.980 | 3.980 | 3.990 | 3.990 |  3.990 |
| london    | AV-P6 |         7 | M10      |   3.290 |   3.910 | 3.880 | 3.780 | 3.560 |  3.550 |
| london    | AV-P6 |         7 | M11      |   3.570 |   3.770 | 3.790 | 3.780 | 3.720 |  3.730 |
| london    | AV-P6 |         7 | M12      |   3.330 |   3.360 | 3.550 | 4.780 | 8.680 | 13.620 |
| london    | AV-P6 |         7 | M13      |   3.130 |   3.830 | 3.810 | 3.730 | 4.100 |  4.950 |
| london    | AV-P6 |         7 | M14      |   2.850 |   3.280 | 3.140 | 4.100 | 8.870 | 14.740 |
| london    | AV-P6 |         7 | M15      |   3.620 |   3.550 | 3.650 | 4.320 | 6.650 | 10.020 |
| london    | AV-P6 |        28 | M01      |   2.600 |   2.630 | 2.630 | 2.640 | 2.640 |  2.630 |
| london    | AV-P6 |        28 | M02      | nan     | nan     | 1.590 | 1.580 | 1.610 |  1.610 |
| london    | AV-P6 |        28 | M03      |   1.330 |   1.430 | 1.450 | 2.020 | 3.620 |  5.510 |
| london    | AV-P6 |        28 | M09      |   2.830 |   2.830 | 2.830 | 2.830 | 2.820 |  2.820 |
| london    | AV-P6 |        28 | M10      |   1.710 |   1.990 | 2.000 | 1.930 | 1.890 |  1.890 |
| london    | AV-P6 |        28 | M11      |   2.640 |   2.850 | 2.850 | 2.840 | 2.810 |  2.810 |
| london    | AV-P6 |        28 | M12      |   1.380 |   1.450 | 1.380 | 1.890 | 3.520 |  5.470 |
| london    | AV-P6 |        28 | M13      |   1.440 |   1.690 | 1.620 | 1.560 | 1.910 |  2.500 |
| london    | AV-P6 |        28 | M14      |   1.300 |   1.440 | 1.170 | 1.450 | 3.250 |  5.370 |
| london    | AV-P6 |        28 | M15      |   1.210 |   1.320 | 1.160 | 1.370 | 2.730 |  4.430 |
| london    | C2N   |         7 | M00      |   6.500 |   6.500 | 6.500 | 6.500 | 6.500 |  6.500 |
| london    | C2N   |         7 | M01      |   3.890 |   3.780 | 3.780 | 3.790 | 3.780 |  3.780 |
| london    | C2N   |         7 | M02      | nan     | nan     | 3.050 | 3.220 | 3.190 |  3.210 |
| london    | C2N   |         7 | M03      |   3.560 |   3.520 | 3.490 | 3.550 | 3.880 |  4.660 |
| london    | C2N   |         7 | M04      |   3.840 |   3.180 | 3.600 | 5.080 | 8.410 | 12.500 |
| london    | C2N   |         7 | M09      |   4.110 |   3.970 | 3.990 | 3.980 | 3.990 |  3.980 |
| london    | C2N   |         7 | M10      |   3.460 |   3.640 | 3.650 | 3.650 | 3.630 |  3.640 |
| london    | C2N   |         7 | M11      |   3.750 |   3.910 | 3.920 | 3.930 | 3.920 |  3.930 |
| london    | C2N   |         7 | M12      |   3.820 |   3.710 | 3.710 | 3.760 | 3.990 |  4.620 |
| london    | C2N   |         7 | M13      |   3.310 |   3.490 | 3.410 | 3.360 | 3.460 |  3.850 |
| london    | C2N   |         7 | M14      |   3.570 |   3.760 | 3.680 | 3.570 | 3.700 |  4.250 |
| london    | C2N   |         7 | M15      |   3.710 |   3.610 | 3.570 | 3.950 | 5.020 |  6.410 |
| london    | C2N   |        28 | M00      |   5.280 |   5.280 | 5.280 | 5.280 | 5.280 |  5.280 |
| london    | C2N   |        28 | M01      |   2.170 |   2.130 | 2.130 | 2.130 | 2.130 |  2.140 |
| london    | C2N   |        28 | M02      | nan     | nan     | 1.420 | 1.400 | 1.410 |  1.410 |
| london    | C2N   |        28 | M03      |   1.620 |   1.600 | 1.600 | 1.730 | 2.200 |  2.890 |
| london    | C2N   |        28 | M04      |   1.560 |   1.430 | 1.670 | 2.380 | 3.850 |  5.570 |
| london    | C2N   |        28 | M09      |   2.330 |   2.250 | 2.260 | 2.260 | 2.260 |  2.260 |
| london    | C2N   |        28 | M10      |   1.750 |   1.860 | 1.860 | 1.860 | 1.860 |  1.850 |
| london    | C2N   |        28 | M11      |   1.960 |   2.040 | 2.050 | 2.050 | 2.050 |  2.050 |
| london    | C2N   |        28 | M12      |   1.870 |   1.820 | 1.830 | 1.940 | 2.270 |  2.800 |
| london    | C2N   |        28 | M13      |   1.460 |   1.540 | 1.460 | 1.370 | 1.520 |  1.960 |
| london    | C2N   |        28 | M14      |   1.620 |   1.690 | 1.620 | 1.580 | 1.740 |  2.140 |
| london    | C2N   |        28 | M15      |   1.570 |   1.600 | 1.520 | 1.670 | 2.200 |  2.910 |

Target-household RMSCE (%) by own-feedback days D, over the first 7 / all 28 test days; 9 held-out cells, mean over cells; 30 % targets per cell.

## 9. Simulation
* **When households differ in a stable way** (S2–S4, S10), global calibration + Layer B matches or beats every
  pooling rule.
* **Individual calibration wins** when series change individually (S8: 2.5 vs 8.7 pp RMSCE).
* **No method handles a common volatility jump well** (S7).
* **Localisation recovers almost all of the oracle's efficiency** when spread depends on an observed state (S5:
  interval score 4.42 vs oracle 4.39, global 5.04).
* **HA ρ** tracks the oracle ρ in direction but is too high under moderate heterogeneity (S2) and too high under
  dependence (S9).
* **Caution.** Layer B methods reach RMSCE below the oracle's sampling floor (0.82 pp): they steer realised misses.
  RMSCE of realised coverage therefore partly rewards feedback control, and should be read together with interval
  score and state calibration.

**Table 11. Simulation.** `table11_simulation_rmsce`

| method       |      S1 |      S2 |      S3 |      S4 |    S5 |      S6 |      S7 |      S8 |      S9 |     S10 |
|:-------------|--------:|--------:|--------:|--------:|------:|--------:|--------:|--------:|--------:|--------:|
| EBq          |   0.740 |   1.850 |   1.830 |   1.790 | 0.740 |   0.740 |   3.880 |   4.580 |   1.850 |   3.310 |
| EBq+B        |   0.740 |   0.700 |   0.810 |   0.770 | 0.740 |   0.740 |   3.870 |   4.580 |   1.540 |   0.740 |
| HA           |   0.760 |   1.910 |   1.610 |   1.960 | 0.740 |   0.760 |   3.710 |   4.350 |   1.840 |   3.120 |
| HA+B         |   0.760 |   0.640 |   0.830 |   0.610 | 0.740 |   0.760 |   3.710 |   4.350 |   1.570 |   0.800 |
| PP-n         |   1.020 |   1.530 |   1.420 |   1.060 | 1.020 |   1.020 |   2.920 |   4.970 |   1.670 |   1.940 |
| PP-n+B       |   0.980 |   0.690 |   0.730 |   0.800 | 0.980 |   1.000 |   2.900 |   4.830 |   1.630 |   0.730 |
| PP-val       |   0.830 |   2.470 |   0.880 |   0.860 | 0.820 |   0.810 |   3.940 |   8.850 |   2.210 |   9.160 |
| PP-val+B     |   0.810 |   0.620 |   0.800 |   0.820 | 0.800 |   0.800 |   3.880 |   8.650 |   1.800 |   0.750 |
| global       |   0.830 |   3.420 |  11.090 |   7.650 | 0.820 |   0.810 |   3.940 |   8.850 |   2.370 |  11.100 |
| global+B     |   0.810 |   0.500 |   0.400 |   0.370 | 0.800 |   0.800 |   3.880 |   8.650 |   1.680 |   0.640 |
| individual   |   0.840 |   0.840 |   0.880 |   0.860 | 0.840 |   0.850 |   3.000 |   2.470 |   1.410 |   1.170 |
| individual+B |   0.800 |   0.790 |   0.800 |   0.820 | 0.810 |   0.820 |   2.980 |   2.410 |   1.330 |   0.690 |
| loc-PP       | nan     | nan     | nan     | nan     | 3.950 | nan     | nan     | nan     | nan     | nan     |
| loc-PP+B     | nan     | nan     | nan     | nan     | 0.350 | nan     | nan     | nan     | nan     | nan     |
| loc-global   | nan     | nan     | nan     | nan     | 1.010 | nan     | nan     | nan     | nan     | nan     |
| loc-global+B | nan     | nan     | nan     | nan     | 0.860 | nan     | nan     | nan     | nan     | nan     |
| oracle-q     |   0.830 |   0.810 |   0.820 |   0.820 | 0.810 |   0.820 |   0.820 |   0.810 |   0.820 |   0.820 |
| oracle-rho   |   0.800 |   0.840 |   0.880 |   0.860 | 0.790 |   0.790 |   2.470 |   2.470 |   1.400 |   1.170 |
| raw          |   0.830 |   3.470 |  13.310 |   8.470 | 3.070 |   3.040 |   9.930 |  10.550 |   3.290 |  13.350 |

Simulation, N = 200, 100 replications, 90 %: RMSCE (%). S1 homogeneous; S2/S3 moderate/strong scale heterogeneity; S4 clusters; S5 state-dependent variance; S6 skewed; S7 common jump; S8 individual jumps (20 %); S9 AR(1) + common day shocks; S10 = S3 with 30 % short histories.

**Table 11. Simulation (b).** `table11b_simulation_is`

| method       |      S1 |      S2 |      S3 |      S4 |    S5 |      S6 |      S7 |      S8 |      S9 |     S10 |
|:-------------|--------:|--------:|--------:|--------:|------:|--------:|--------:|--------:|--------:|--------:|
| EBq          |   4.134 |   4.192 |   4.588 |   4.328 | 5.046 |   4.029 |   5.519 |   5.032 |   4.732 |   4.677 |
| EBq+B        |   4.134 |   4.184 |   4.577 |   4.322 | 5.046 |   4.029 |   5.519 |   5.032 |   4.763 |   4.624 |
| HA           |   4.136 |   4.196 |   4.592 |   4.340 | 5.048 |   4.031 |   5.514 |   5.031 |   4.735 |   4.681 |
| HA+B         |   4.136 |   4.188 |   4.587 |   4.332 | 5.048 |   4.031 |   5.514 |   5.031 |   4.762 |   4.639 |
| PP-n         |   4.154 |   4.221 |   4.591 |   4.352 | 5.077 |   4.050 |   5.500 |   5.024 |   4.784 |   4.632 |
| PP-n+B       |   4.154 |   4.214 |   4.589 |   4.352 | 5.077 |   4.050 |   5.499 |   5.016 |   4.794 |   4.620 |
| PP-val       |   4.126 |   4.184 |   4.591 |   4.357 | 5.036 |   4.021 |   5.506 |   5.296 |   4.715 |   5.126 |
| PP-val+B     |   4.126 |   4.164 |   4.591 |   4.357 | 5.036 |   4.022 |   5.504 |   5.278 |   4.730 |   4.518 |
| global       |   4.126 |   4.200 |   5.318 |   4.579 | 5.036 |   4.021 |   5.506 |   5.296 |   4.714 |   5.323 |
| global+B     |   4.126 |   4.155 |   4.489 |   4.259 | 5.036 |   4.022 |   5.504 |   5.278 |   4.742 |   4.523 |
| individual   |   4.242 |   4.261 |   4.591 |   4.357 | 5.211 |   4.144 |   5.600 |   5.001 |   4.870 |   4.784 |
| individual+B |   4.242 |   4.261 |   4.591 |   4.357 | 5.211 |   4.145 |   5.600 |   5.000 |   4.888 |   4.792 |
| loc-PP       | nan     | nan     | nan     | nan     | 4.713 | nan     | nan     | nan     | nan     | nan     |
| loc-PP+B     | nan     | nan     | nan     | nan     | 4.640 | nan     | nan     | nan     | nan     | nan     |
| loc-global   | nan     | nan     | nan     | nan     | 4.422 | nan     | nan     | nan     | nan     | nan     |
| loc-global+B | nan     | nan     | nan     | nan     | 4.422 | nan     | nan     | nan     | nan     | nan     |
| oracle-q     |   4.125 |   4.144 |   4.463 |   4.236 | 4.386 |   4.021 |   5.304 |   4.758 |   4.290 |   4.467 |
| oracle-rho   |   4.152 |   4.261 |   4.591 |   4.357 | 5.059 |   4.035 |   5.551 |   5.001 |   4.864 |   4.784 |
| raw          |   4.125 |   4.200 |   5.390 |   4.590 | 5.085 |   4.471 |   6.016 |   5.412 |   4.725 |   5.396 |

Simulation, N = 200: mean interval score.

**Table 11. Simulation (c).** `table11c_simulation_rmsce_N50`

| method       |      S1 |      S2 |      S3 |      S4 |    S5 |      S6 |      S7 |      S8 |      S9 |     S10 |
|:-------------|--------:|--------:|--------:|--------:|------:|--------:|--------:|--------:|--------:|--------:|
| EBq          |   0.710 |   1.910 |   1.820 |   1.830 | 0.730 |   0.750 |   3.830 |   4.610 |   1.860 |   3.260 |
| EBq+B        |   0.710 |   0.760 |   0.860 |   0.800 | 0.730 |   0.740 |   3.830 |   4.600 |   1.610 |   1.220 |
| HA           |   0.740 |   1.960 |   1.620 |   2.000 | 0.730 |   0.780 |   3.670 |   4.390 |   1.850 |   3.100 |
| HA+B         |   0.730 |   0.700 |   0.820 |   0.660 | 0.730 |   0.770 |   3.660 |   4.370 |   1.590 |   1.200 |
| PP-n         |   0.990 |   1.440 |   1.420 |   1.080 | 1.000 |   1.020 |   2.910 |   4.620 |   1.660 |   2.400 |
| PP-n+B       |   0.910 |   0.710 |   0.750 |   0.830 | 0.930 |   0.940 |   2.890 |   4.500 |   1.530 |   0.750 |
| PP-val       |   0.810 |   2.490 |   1.260 |   1.120 | 0.820 |   0.830 |   3.860 |   8.700 |   2.210 |   8.010 |
| PP-val+B     |   0.790 |   0.590 |   0.790 |   0.800 | 0.800 |   0.810 |   3.770 |   8.490 |   1.750 |   1.270 |
| global       |   0.810 |   3.440 |  11.150 |   7.620 | 0.820 |   0.840 |   3.890 |   8.850 |   2.350 |  11.030 |
| global+B     |   0.790 |   0.510 |   0.380 |   0.370 | 0.800 |   0.810 |   3.780 |   8.580 |   1.730 |   1.460 |
| individual   |   0.830 |   0.840 |   0.870 |   0.860 | 0.830 |   0.840 |   2.990 |   2.450 |   1.430 |   1.160 |
| individual+B |   0.770 |   0.790 |   0.800 |   0.810 | 0.780 |   0.790 |   2.970 |   2.380 |   1.320 |   0.690 |
| loc-PP       | nan     | nan     | nan     | nan     | 4.000 | nan     | nan     | nan     | nan     | nan     |
| loc-PP+B     | nan     | nan     | nan     | nan     | 0.350 | nan     | nan     | nan     | nan     | nan     |
| loc-global   | nan     | nan     | nan     | nan     | 1.060 | nan     | nan     | nan     | nan     | nan     |
| loc-global+B | nan     | nan     | nan     | nan     | 0.860 | nan     | nan     | nan     | nan     | nan     |
| oracle-q     |   0.810 |   0.790 |   0.820 |   0.810 | 0.800 |   0.830 |   0.800 |   0.820 |   0.810 |   0.820 |
| oracle-rho   |   0.760 |   0.840 |   0.870 |   0.860 | 0.770 |   0.780 |   2.450 |   2.450 |   1.390 |   1.160 |
| raw          |   0.810 |   3.480 |  13.190 |   8.440 | 3.070 |   3.040 |   9.920 |  10.490 |   3.230 |  13.140 |

Simulation, N = 50: RMSCE (%).

## 10. Statistical evaluation of hypotheses
![](results/figures/fig14_matched_comparisons.png)

**Table 12. Hypothesis evaluation.** `table12_hypotheses`

|   level | hyp   | classification      | met                                                                                                                                                                        | harm                                          | missing   |
|--------:|:------|:--------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------|:----------|
|   0.900 | H1    | partially supported | london:C2N                                                                                                                                                                 |                                               |           |
|   0.900 | H2    | partially supported | london:TFN;ausgrid:TFN                                                                                                                                                     |                                               |           |
|   0.900 | H3    | partially supported | ausgrid:TFN                                                                                                                                                                |                                               |           |
|   0.900 | H4    | not supported       |                                                                                                                                                                            |                                               |           |
|   0.900 | H5    | not supported       |                                                                                                                                                                            |                                               |           |
|   0.900 | H6    | not supported       |                                                                                                                                                                            | london:TFN;ausgrid:TFN                        |           |
|   0.900 | H7    | supported           | london:F01;london:F03;london:F05;london:F07a;london:F08;london:AV-P0;london:AV-P6;ausgrid:F01;ausgrid:F03;ausgrid:F05;ausgrid:F07a;ausgrid:F08;ausgrid:AV-P0;ausgrid:AV-P6 |                                               |           |
|   0.900 | H8    | not supported       |                                                                                                                                                                            | london:C2N;london:TFN;ausgrid:C2N;ausgrid:TFN |           |
|   0.800 | H1    | partially supported | london:C2N;london:TFN;ausgrid:TFN                                                                                                                                          |                                               |           |
|   0.800 | H2    | partially supported | london:TFN;ausgrid:TFN                                                                                                                                                     |                                               |           |
|   0.800 | H3    | partially supported | london:TFN;ausgrid:TFN                                                                                                                                                     |                                               |           |
|   0.800 | H4    | not supported       |                                                                                                                                                                            | london:C2N;london:TFN;ausgrid:C2N;ausgrid:TFN |           |
|   0.800 | H5    | not supported       |                                                                                                                                                                            |                                               |           |
|   0.800 | H6    | not supported       | london:C2N;london:TFN;ausgrid:TFN                                                                                                                                          | london:C2N;ausgrid:C2N                        |           |
|   0.800 | H7    | supported           | london:F01;london:F03;london:F05;london:F07a;london:F08;london:AV-P0;london:AV-P6;ausgrid:F01;ausgrid:F03;ausgrid:F05;ausgrid:F07a;ausgrid:F08;ausgrid:AV-P0;ausgrid:AV-P6 |                                               |           |
|   0.800 | H8    | not supported       |                                                                                                                                                                            | london:C2N;london:TFN;ausgrid:C2N;ausgrid:TFN |           |

Basic block-bootstrap CIs (block 7, B = 1,000), Holm within dataset × backbone. Identical classifications with percentile CIs and with block lengths 3 and 14.

**Table 12. Hypothesis evaluation (b).** `table12b_primary_tests`

|   level | hyp   | dataset   | bb    | A   | B   | metric   |   effect |   ci_lo_basic |   ci_hi_basic |   holm_p_basic | met   | harm   |
|--------:|:------|:----------|:------|:----|:----|:---------|---------:|--------------:|--------------:|---------------:|:------|:-------|
|   0.900 | H1    | london    | C2N   | M04 | M00 | rmsce    |   -3.592 |        -4.044 |        -3.755 |          0.000 | True  | False  |
|   0.900 | H2    | london    | C2N   | M09 | M01 | rmsce    |    0.042 |         0.019 |         0.100 |          0.000 | False | False  |
|   0.900 | H2    | london    | C2N   | M09 | M01 | sce      |   -0.243 |        -0.446 |        -0.211 |          0.000 | False | False  |
|   0.900 | H2    | london    | C2N   | M09 | M01 | wink     |   -0.056 |        -0.090 |        -0.037 |          0.000 | False | False  |
|   0.900 | H3    | london    | C2N   | A7  | A6  | sce      |   -0.036 |        -0.083 |         0.122 |          1.000 | False | False  |
|   0.900 | H3    | london    | C2N   | A7  | A6  | wink     |    0.007 |        -0.016 |         0.021 |          1.000 | False | False  |
|   0.900 | H4    | london    | C2N   | M10 | M01 | rmsce    |   -0.344 |        -0.430 |        -0.318 |          0.000 | False | False  |
|   0.900 | H4    | london    | C2N   | M10 | M02 | rmsce    |    0.275 |         0.269 |         0.486 |          0.000 | False | False  |
|   0.900 | H5    | london    | C2N   | M11 | M09 | rmsce    |   -0.289 |        -0.354 |        -0.236 |          0.000 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M12 | rmsce    |   -0.195 |        -0.268 |        -0.155 |          0.000 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M12 | sce      |    0.578 |         0.549 |         0.910 |          0.000 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M12 | wink     |   -0.077 |        -0.131 |         0.043 |          0.978 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M04 | rmsce    |    0.258 |         0.245 |         0.384 |          0.000 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M04 | sce      |   -0.735 |        -1.102 |        -0.365 |          0.000 | False | False  |
|   0.900 | H6    | london    | C2N   | M14 | M04 | wink     |   -0.247 |        -0.360 |        -0.096 |          0.000 | False | False  |
|   0.900 | H8    | london    | C2N   | M15 | M14 | rmsce    |    0.298 |         0.321 |         0.477 |          0.000 | False | False  |
|   0.900 | H8    | london    | C2N   | M15 | M14 | wink     |    3.644 |         3.060 |         4.080 |          0.000 | False | True   |
|   0.900 | H7    | london    | AV-P0 | M14 | M01 | rmsce    |   -1.386 |        -1.662 |        -1.170 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P0 | M14 | M01 | sce      |   -4.101 |        -4.884 |        -2.907 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P0 | M14 | M01 | wink     |   -4.509 |        -5.183 |        -4.001 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P0 | M12 | M03 | rmsce    |   -0.236 |        -0.232 |         0.030 |          0.108 | False | False  |
|   0.900 | H7    | london    | AV-P0 | M12 | M03 | sce      |   -4.680 |        -5.656 |        -3.493 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P0 | M12 | M03 | wink     |   -3.840 |        -4.378 |        -3.503 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F05   | M14 | M01 | rmsce    |   -1.704 |        -1.987 |        -1.450 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F05   | M14 | M01 | sce      |  -10.662 |       -11.851 |        -9.164 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F05   | M14 | M01 | wink     |   -6.247 |        -6.876 |        -5.783 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F05   | M12 | M03 | rmsce    |    0.014 |         0.049 |         0.383 |          0.004 | False | False  |
|   0.800 | H7    | london    | F05   | M12 | M03 | sce      |   -8.487 |        -9.870 |        -6.997 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F05   | M12 | M03 | wink     |   -4.054 |        -4.628 |        -3.654 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F08   | M14 | M01 | rmsce    |   -1.952 |        -1.984 |        -1.392 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F08   | M14 | M01 | sce      |   -2.515 |        -2.994 |        -1.823 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F08   | M14 | M01 | wink     |   -6.481 |        -6.774 |        -6.274 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F08   | M12 | M03 | rmsce    |   -0.332 |        -0.032 |         0.626 |          0.102 | False | False  |
|   0.800 | H7    | london    | F08   | M12 | M03 | sce      |   -2.992 |        -3.869 |        -2.254 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F08   | M12 | M03 | wink     |   -5.974 |        -6.182 |        -5.849 |          0.000 | True  | False  |
|   0.900 | H2    | london    | TFN   | M09 | M01 | rmsce    |    0.340 |         0.303 |         0.432 |          0.000 | False | False  |
|   0.900 | H2    | london    | TFN   | M09 | M01 | sce      |   -2.684 |        -3.250 |        -2.480 |          0.000 | True  | False  |
|   0.900 | H2    | london    | TFN   | M09 | M01 | wink     |   -1.547 |        -1.762 |        -1.456 |          0.000 | True  | False  |
|   0.900 | H3    | london    | TFN   | A7  | A6  | sce      |   -0.969 |        -1.316 |        -0.870 |          0.000 | False | False  |
|   0.900 | H3    | london    | TFN   | A7  | A6  | wink     |   -0.148 |        -0.184 |        -0.063 |          0.000 | False | False  |
|   0.900 | H4    | london    | TFN   | M10 | M01 | rmsce    |   -0.668 |        -0.861 |        -0.651 |          0.000 | False | False  |
|   0.900 | H4    | london    | TFN   | M10 | M02 | rmsce    |    0.323 |         0.317 |         0.496 |          0.000 | False | False  |
|   0.900 | H5    | london    | TFN   | M11 | M09 | rmsce    |   -0.132 |        -0.164 |        -0.031 |          0.008 | False | False  |
|   0.900 | H6    | london    | TFN   | M14 | M12 | rmsce    |   -0.134 |        -0.195 |        -0.082 |          0.000 | False | False  |
|   0.900 | H6    | london    | TFN   | M14 | M12 | sce      |    0.263 |        -0.026 |         0.519 |          0.080 | False | False  |
|   0.900 | H6    | london    | TFN   | M14 | M12 | wink     |   -0.785 |        -0.916 |        -0.635 |          0.000 | False | False  |
|   0.900 | H6    | london    | TFN   | M14 | M04 | rmsce    |    0.552 |         0.595 |         0.763 |          0.000 | False | True   |
|   0.900 | H6    | london    | TFN   | M14 | M04 | sce      |   -2.231 |        -2.567 |        -1.896 |          0.000 | True  | False  |
|   0.900 | H6    | london    | TFN   | M14 | M04 | wink     |   -6.056 |        -6.343 |        -5.954 |          0.000 | True  | False  |
|   0.900 | H8    | london    | TFN   | M15 | M14 | rmsce    |    1.298 |         1.414 |         1.645 |          0.000 | False | True   |
|   0.900 | H8    | london    | TFN   | M15 | M14 | wink     |    5.399 |         4.915 |         5.930 |          0.000 | False | True   |
|   0.900 | H7    | london    | F03   | M14 | M01 | rmsce    |   -1.126 |        -1.324 |        -0.898 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F03   | M14 | M01 | sce      |   -3.806 |        -4.553 |        -2.745 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F03   | M14 | M01 | wink     |   -5.411 |        -6.167 |        -4.894 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F03   | M12 | M03 | rmsce    |   -0.256 |        -0.217 |         0.049 |          0.204 | False | False  |
|   0.900 | H7    | london    | F03   | M12 | M03 | sce      |   -4.541 |        -5.415 |        -3.480 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F03   | M12 | M03 | wink     |   -4.525 |        -5.039 |        -4.186 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F05   | M14 | M01 | rmsce    |   -1.478 |        -1.689 |        -1.203 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F05   | M14 | M01 | sce      |   -7.176 |        -7.891 |        -5.981 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F05   | M14 | M01 | wink     |   -6.532 |        -7.132 |        -5.787 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F05   | M12 | M03 | rmsce    |   -0.210 |        -0.221 |         0.134 |          0.480 | False | False  |
|   0.900 | H7    | london    | F05   | M12 | M03 | sce      |   -6.258 |        -7.157 |        -5.065 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F05   | M12 | M03 | wink     |   -4.581 |        -5.025 |        -4.196 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F01   | M14 | M01 | rmsce    |   -1.139 |        -1.360 |        -0.907 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F01   | M14 | M01 | sce      |   -6.129 |        -6.954 |        -5.114 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F01   | M14 | M01 | wink     |   -6.532 |        -7.297 |        -6.033 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F01   | M12 | M03 | rmsce    |   -0.323 |        -0.348 |         0.007 |          0.062 | False | False  |
|   0.900 | H7    | london    | F01   | M12 | M03 | sce      |   -6.738 |        -7.631 |        -5.727 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F01   | M12 | M03 | wink     |   -5.811 |        -6.426 |        -5.451 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P6 | M14 | M01 | rmsce    |   -1.626 |        -1.948 |        -1.500 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P6 | M14 | M01 | sce      |   -2.417 |        -3.040 |        -1.598 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P6 | M14 | M01 | wink     |   -3.733 |        -4.246 |        -3.320 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P6 | M12 | M03 | rmsce    |   -0.224 |        -0.208 |         0.045 |          0.150 | False | False  |
|   0.900 | H7    | london    | AV-P6 | M12 | M03 | sce      |   -3.069 |        -3.846 |        -2.374 |          0.000 | True  | False  |
|   0.900 | H7    | london    | AV-P6 | M12 | M03 | wink     |   -3.293 |        -3.597 |        -3.109 |          0.000 | True  | False  |
|   0.800 | H1    | london    | C2N   | M04 | M00 | rmsce    |   -5.218 |        -5.917 |        -5.485 |          0.000 | True  | False  |
|   0.800 | H2    | london    | C2N   | M09 | M01 | rmsce    |    0.093 |         0.072 |         0.177 |          0.000 | False | False  |
|   0.800 | H2    | london    | C2N   | M09 | M01 | sce      |   -0.475 |        -0.601 |        -0.374 |          0.000 | False | False  |
|   0.800 | H2    | london    | C2N   | M09 | M01 | wink     |   -0.065 |        -0.104 |        -0.021 |          0.006 | False | False  |
|   0.800 | H3    | london    | C2N   | A7  | A6  | sce      |   -0.352 |        -0.651 |        -0.190 |          0.000 | False | False  |
|   0.800 | H3    | london    | C2N   | A7  | A6  | wink     |   -0.058 |        -0.099 |         0.014 |          0.360 | False | False  |
|   0.800 | H4    | london    | C2N   | M10 | M01 | rmsce    |   -0.546 |        -0.744 |        -0.525 |          0.000 | True  | False  |
|   0.800 | H4    | london    | C2N   | M10 | M02 | rmsce    |    0.619 |         0.678 |         0.917 |          0.000 | False | True   |
|   0.800 | H5    | london    | C2N   | M11 | M09 | rmsce    |   -0.437 |        -0.544 |        -0.387 |          0.000 | False | False  |
|   0.800 | H6    | london    | C2N   | M14 | M12 | rmsce    |   -0.500 |        -0.651 |        -0.463 |          0.000 | True  | False  |
|   0.800 | H6    | london    | C2N   | M14 | M12 | sce      |    0.554 |         0.248 |         1.069 |          0.000 | False | False  |
|   0.800 | H6    | london    | C2N   | M14 | M12 | wink     |    0.020 |        -0.040 |         0.115 |          0.360 | False | False  |
|   0.800 | H6    | london    | C2N   | M14 | M04 | rmsce    |    0.807 |         0.825 |         1.105 |          0.000 | False | True   |
|   0.800 | H6    | london    | C2N   | M14 | M04 | sce      |   -2.138 |        -2.600 |        -1.604 |          0.000 | True  | False  |
|   0.800 | H6    | london    | C2N   | M14 | M04 | wink     |   -0.318 |        -0.424 |        -0.193 |          0.000 | False | False  |
|   0.800 | H8    | london    | C2N   | M15 | M14 | rmsce    |    0.195 |         0.157 |         0.350 |          0.000 | False | False  |
|   0.800 | H8    | london    | C2N   | M15 | M14 | wink     |    1.728 |         1.451 |         1.940 |          0.000 | False | True   |
|   0.800 | H7    | london    | F03   | M14 | M01 | rmsce    |   -1.485 |        -1.832 |        -1.333 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F03   | M14 | M01 | sce      |   -5.188 |        -6.167 |        -3.774 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F03   | M14 | M01 | wink     |   -4.176 |        -4.702 |        -3.790 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F03   | M12 | M03 | rmsce    |   -0.309 |        -0.313 |         0.049 |          0.140 | False | False  |
|   0.800 | H7    | london    | F03   | M12 | M03 | sce      |   -5.731 |        -6.810 |        -4.353 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F03   | M12 | M03 | wink     |   -3.120 |        -3.532 |        -2.838 |          0.000 | True  | False  |
|   0.800 | H1    | london    | TFN   | M04 | M00 | rmsce    |   -1.731 |        -2.155 |        -1.886 |          0.000 | True  | False  |
|   0.800 | H2    | london    | TFN   | M09 | M01 | rmsce    |   -0.225 |        -0.419 |         0.285 |          1.000 | False | False  |
|   0.800 | H2    | london    | TFN   | M09 | M01 | sce      |   -3.598 |        -3.819 |        -3.157 |          0.000 | True  | False  |
|   0.800 | H2    | london    | TFN   | M09 | M01 | wink     |   -1.206 |        -1.328 |        -1.116 |          0.000 | True  | False  |
|   0.800 | H3    | london    | TFN   | A7  | A6  | sce      |   -2.377 |        -2.514 |        -2.169 |          0.000 | True  | False  |
|   0.800 | H3    | london    | TFN   | A7  | A6  | wink     |   -0.153 |        -0.196 |        -0.092 |          0.000 | False | False  |
|   0.800 | H4    | london    | TFN   | M10 | M01 | rmsce    |   -1.948 |        -2.551 |        -1.479 |          0.000 | False | False  |
|   0.800 | H4    | london    | TFN   | M10 | M02 | rmsce    |    0.675 |         0.724 |         0.982 |          0.000 | False | True   |
|   0.800 | H5    | london    | TFN   | M11 | M09 | rmsce    |   -0.985 |        -1.134 |        -0.903 |          0.000 | False | False  |
|   0.800 | H6    | london    | TFN   | M14 | M12 | rmsce    |   -0.691 |        -0.823 |        -0.654 |          0.000 | True  | False  |
|   0.800 | H6    | london    | TFN   | M14 | M12 | sce      |    0.043 |        -0.281 |         0.216 |          1.000 | False | False  |
|   0.800 | H6    | london    | TFN   | M14 | M12 | wink     |   -0.441 |        -0.563 |        -0.346 |          0.000 | False | False  |
|   0.800 | H6    | london    | TFN   | M14 | M04 | rmsce    |   -0.074 |        -0.129 |         0.049 |          1.000 | False | False  |
|   0.800 | H6    | london    | TFN   | M14 | M04 | sce      |   -4.062 |        -4.365 |        -3.741 |          0.000 | True  | False  |
|   0.800 | H6    | london    | TFN   | M14 | M04 | wink     |   -2.390 |        -2.630 |        -2.171 |          0.000 | True  | False  |
|   0.800 | H8    | london    | TFN   | M15 | M14 | rmsce    |    2.506 |         2.649 |         3.010 |          0.000 | False | True   |
|   0.800 | H8    | london    | TFN   | M15 | M14 | wink     |    2.914 |         2.612 |         3.159 |          0.000 | False | True   |
|   0.900 | H7    | london    | F07a  | M14 | M01 | rmsce    |   -1.900 |        -1.987 |        -1.385 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F07a  | M14 | M01 | sce      |   -3.252 |        -3.694 |        -2.683 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F07a  | M14 | M01 | wink     |  -11.635 |       -11.804 |       -11.129 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F07a  | M12 | M03 | rmsce    |   -0.554 |        -0.416 |         0.221 |          0.418 | False | False  |
|   0.900 | H7    | london    | F07a  | M12 | M03 | sce      |   -3.712 |        -4.175 |        -3.278 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F07a  | M12 | M03 | wink     |  -10.809 |       -11.013 |       -10.436 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P6 | M14 | M01 | rmsce    |   -1.521 |        -1.852 |        -1.468 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P6 | M14 | M01 | sce      |   -2.636 |        -3.495 |        -1.501 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P6 | M14 | M01 | wink     |   -2.346 |        -2.694 |        -2.095 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P6 | M12 | M03 | rmsce    |   -0.204 |        -0.158 |         0.151 |          0.890 | False | False  |
|   0.800 | H7    | london    | AV-P6 | M12 | M03 | sce      |   -3.244 |        -4.215 |        -2.098 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P6 | M12 | M03 | wink     |   -1.994 |        -2.265 |        -1.824 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F01   | M14 | M01 | rmsce    |   -1.364 |        -1.694 |        -1.026 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F01   | M14 | M01 | sce      |   -8.299 |        -9.218 |        -6.942 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F01   | M14 | M01 | wink     |   -5.535 |        -5.849 |        -5.198 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F01   | M12 | M03 | rmsce    |   -0.194 |        -0.252 |         0.167 |          0.526 | False | False  |
|   0.800 | H7    | london    | F01   | M12 | M03 | sce      |   -8.391 |        -9.334 |        -6.969 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F01   | M12 | M03 | wink     |   -4.587 |        -4.821 |        -4.416 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F07a  | M14 | M01 | rmsce    |   -1.724 |        -1.673 |        -1.060 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F07a  | M14 | M01 | sce      |   -2.881 |        -3.629 |        -2.029 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F07a  | M14 | M01 | wink     |   -9.293 |        -9.384 |        -9.116 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F07a  | M12 | M03 | rmsce    |   -0.436 |        -0.141 |         0.624 |          0.306 | False | False  |
|   0.800 | H7    | london    | F07a  | M12 | M03 | sce      |   -3.359 |        -4.208 |        -2.557 |          0.000 | True  | False  |
|   0.800 | H7    | london    | F07a  | M12 | M03 | wink     |   -9.132 |        -9.286 |        -8.922 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F08   | M14 | M01 | rmsce    |   -1.846 |        -1.903 |        -1.266 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F08   | M14 | M01 | sce      |   -2.422 |        -2.901 |        -1.876 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F08   | M14 | M01 | wink     |   -8.527 |        -8.953 |        -8.045 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F08   | M12 | M03 | rmsce    |   -0.471 |        -0.334 |         0.299 |          0.758 | False | False  |
|   0.900 | H7    | london    | F08   | M12 | M03 | sce      |   -3.022 |        -3.586 |        -2.454 |          0.000 | True  | False  |
|   0.900 | H7    | london    | F08   | M12 | M03 | wink     |   -7.285 |        -7.618 |        -7.115 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P0 | M14 | M01 | rmsce    |   -1.474 |        -1.782 |        -1.254 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P0 | M14 | M01 | sce      |   -5.220 |        -6.075 |        -3.740 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P0 | M14 | M01 | wink     |   -3.151 |        -3.725 |        -2.761 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P0 | M12 | M03 | rmsce    |   -0.068 |        -0.001 |         0.353 |          0.054 | False | False  |
|   0.800 | H7    | london    | AV-P0 | M12 | M03 | sce      |   -5.509 |        -6.576 |        -3.957 |          0.000 | True  | False  |
|   0.800 | H7    | london    | AV-P0 | M12 | M03 | wink     |   -2.549 |        -3.043 |        -2.234 |          0.000 | True  | False  |
|   0.800 | H1    | ausgrid   | C2N   | M04 | M00 | rmsce    |   -4.396 |        -5.097 |        -4.495 |          0.000 | False | False  |
|   0.800 | H2    | ausgrid   | C2N   | M09 | M01 | rmsce    |   -0.007 |        -0.063 |         0.090 |          1.000 | False | False  |
|   0.800 | H2    | ausgrid   | C2N   | M09 | M01 | sce      |   -0.501 |        -1.014 |        -0.051 |          0.084 | False | False  |
|   0.800 | H2    | ausgrid   | C2N   | M09 | M01 | wink     |   -0.384 |        -0.606 |        -0.174 |          0.000 | False | False  |
|   0.800 | H3    | ausgrid   | C2N   | A7  | A6  | sce      |   -0.614 |        -1.150 |        -0.478 |          0.000 | False | False  |
|   0.800 | H3    | ausgrid   | C2N   | A7  | A6  | wink     |    0.001 |        -0.423 |         0.254 |          1.000 | False | False  |
|   0.800 | H4    | ausgrid   | C2N   | M10 | M01 | rmsce    |   -0.367 |        -0.459 |        -0.297 |          0.000 | False | False  |
|   0.800 | H4    | ausgrid   | C2N   | M10 | M02 | rmsce    |    0.627 |         0.717 |         1.202 |          0.000 | False | True   |
|   0.800 | H5    | ausgrid   | C2N   | M11 | M09 | rmsce    |   -0.075 |        -0.137 |         0.095 |          1.000 | False | False  |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M12 | rmsce    |   -0.208 |        -0.290 |        -0.113 |          0.000 | False | False  |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M12 | sce      |   -0.053 |        -0.767 |         0.681 |          1.000 | False | False  |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M12 | wink     |   -0.013 |        -0.120 |         0.075 |          1.000 | False | False  |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M04 | rmsce    |    0.639 |         0.539 |         0.922 |          0.000 | False | True   |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M04 | sce      |   -0.954 |        -1.628 |        -0.207 |          0.042 | False | False  |
|   0.800 | H6    | ausgrid   | C2N   | M14 | M04 | wink     |   -3.704 |        -4.336 |        -3.199 |          0.000 | True  | False  |
|   0.800 | H8    | ausgrid   | C2N   | M15 | M14 | rmsce    |    1.315 |         1.413 |         1.905 |          0.000 | False | True   |
|   0.800 | H8    | ausgrid   | C2N   | M15 | M14 | wink     |    5.115 |         4.820 |         5.677 |          0.000 | False | True   |
|   0.800 | H7    | ausgrid   | F07a  | M14 | M01 | rmsce    |   -1.431 |        -1.403 |        -0.665 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F07a  | M14 | M01 | sce      |   -6.934 |        -9.822 |        -5.585 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F07a  | M14 | M01 | wink     |  -10.657 |       -11.218 |        -9.872 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F07a  | M12 | M03 | rmsce    |   -0.485 |        -0.281 |         0.545 |          0.704 | False | False  |
|   0.800 | H7    | ausgrid   | F07a  | M12 | M03 | sce      |   -7.107 |        -9.526 |        -6.100 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F07a  | M12 | M03 | wink     |  -10.572 |       -11.249 |        -9.616 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F03   | M14 | M01 | rmsce    |   -1.004 |        -1.237 |        -0.655 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F03   | M14 | M01 | sce      |   -7.168 |        -9.445 |        -5.595 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F03   | M14 | M01 | wink     |   -8.218 |        -8.842 |        -7.782 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F03   | M12 | M03 | rmsce    |   -0.238 |        -0.227 |         0.219 |          0.592 | False | False  |
|   0.900 | H7    | ausgrid   | F03   | M12 | M03 | sce      |   -7.184 |        -9.416 |        -5.499 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F03   | M12 | M03 | wink     |   -8.358 |        -9.010 |        -7.735 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F01   | M14 | M01 | rmsce    |   -0.731 |        -0.804 |        -0.270 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F01   | M14 | M01 | sce      |  -12.442 |       -14.143 |       -10.048 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F01   | M14 | M01 | wink     |   -7.397 |        -7.793 |        -6.524 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F01   | M12 | M03 | rmsce    |   -0.123 |        -0.104 |         0.405 |          0.378 | False | False  |
|   0.800 | H7    | ausgrid   | F01   | M12 | M03 | sce      |  -12.184 |       -13.898 |        -9.635 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F01   | M12 | M03 | wink     |   -7.095 |        -7.661 |        -6.171 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F03   | M14 | M01 | rmsce    |   -1.080 |        -1.248 |        -0.735 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F03   | M14 | M01 | sce      |   -8.537 |       -10.829 |        -6.494 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F03   | M14 | M01 | wink     |   -6.598 |        -6.840 |        -6.101 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F03   | M12 | M03 | rmsce    |   -0.036 |         0.036 |         0.515 |          0.014 | False | False  |
|   0.800 | H7    | ausgrid   | F03   | M12 | M03 | sce      |   -8.656 |       -10.932 |        -6.533 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F03   | M12 | M03 | wink     |   -5.632 |        -6.020 |        -5.009 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M14 | M01 | rmsce    |   -1.015 |        -1.212 |        -0.711 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M14 | M01 | sce      |   -6.596 |        -8.872 |        -5.184 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M14 | M01 | wink     |   -5.039 |        -5.753 |        -4.584 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M12 | M03 | rmsce    |   -0.326 |        -0.337 |         0.037 |          0.078 | False | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M12 | M03 | sce      |   -7.070 |        -9.224 |        -5.562 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P0 | M12 | M03 | wink     |   -5.876 |        -6.527 |        -5.245 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F08   | M14 | M01 | rmsce    |   -1.916 |        -2.056 |        -1.422 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F08   | M14 | M01 | sce      |   -5.955 |        -8.379 |        -4.557 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F08   | M14 | M01 | wink     |   -7.224 |        -7.698 |        -6.637 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F08   | M12 | M03 | rmsce    |   -0.710 |        -0.625 |         0.068 |          0.100 | False | False  |
|   0.800 | H7    | ausgrid   | F08   | M12 | M03 | sce      |   -6.317 |        -8.730 |        -5.084 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F08   | M12 | M03 | wink     |   -6.854 |        -7.430 |        -6.089 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F07a  | M14 | M01 | rmsce    |   -1.210 |        -1.273 |        -0.564 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F07a  | M14 | M01 | sce      |   -5.394 |        -7.573 |        -4.488 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F07a  | M14 | M01 | wink     |  -12.869 |       -13.823 |       -11.509 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F07a  | M12 | M03 | rmsce    |   -0.571 |        -0.506 |         0.224 |          0.314 | False | False  |
|   0.900 | H7    | ausgrid   | F07a  | M12 | M03 | sce      |   -5.364 |        -7.023 |        -4.570 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F07a  | M12 | M03 | wink     |  -12.736 |       -13.912 |       -11.137 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M14 | M01 | rmsce    |   -1.904 |        -2.291 |        -1.740 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M14 | M01 | sce      |  -11.023 |       -13.063 |        -9.046 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M14 | M01 | wink     |   -7.442 |        -8.068 |        -7.101 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M12 | M03 | rmsce    |   -0.604 |        -0.674 |        -0.241 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M12 | M03 | sce      |   -9.986 |       -12.288 |        -8.004 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | F05   | M12 | M03 | wink     |   -5.630 |        -6.219 |        -5.287 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M14 | M01 | rmsce    |   -1.061 |        -1.332 |        -0.918 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M14 | M01 | sce      |   -4.987 |        -7.341 |        -3.046 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M14 | M01 | wink     |   -3.325 |        -3.620 |        -2.953 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M12 | M03 | rmsce    |   -0.125 |        -0.160 |         0.253 |          0.842 | False | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M12 | M03 | sce      |   -5.558 |        -7.877 |        -3.551 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P6 | M12 | M03 | wink     |   -3.223 |        -3.549 |        -2.839 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M14 | M01 | rmsce    |   -1.111 |        -1.357 |        -0.871 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M14 | M01 | sce      |   -7.821 |       -10.327 |        -5.668 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M14 | M01 | wink     |   -4.307 |        -4.652 |        -3.781 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M12 | M03 | rmsce    |   -0.027 |        -0.001 |         0.485 |          0.056 | False | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M12 | M03 | sce      |   -8.010 |       -10.532 |        -5.761 |          0.000 | True  | False  |
|   0.800 | H7    | ausgrid   | AV-P0 | M12 | M03 | wink     |   -4.010 |        -4.354 |        -3.481 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F05   | M14 | M01 | rmsce    |   -1.356 |        -1.605 |        -1.117 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F05   | M14 | M01 | sce      |   -7.452 |        -9.197 |        -6.263 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F05   | M14 | M01 | wink     |   -5.348 |        -6.266 |        -4.908 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F05   | M12 | M03 | rmsce    |   -0.381 |        -0.391 |        -0.053 |          0.024 | False | False  |
|   0.900 | H7    | ausgrid   | F05   | M12 | M03 | sce      |   -7.026 |        -8.616 |        -5.770 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F05   | M12 | M03 | wink     |   -6.252 |        -6.963 |        -5.673 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M14 | M01 | rmsce    |   -1.396 |        -1.541 |        -0.870 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M14 | M01 | sce      |   -4.753 |        -6.541 |        -3.842 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M14 | M01 | wink     |   -6.786 |        -7.578 |        -6.043 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M12 | M03 | rmsce    |   -0.601 |        -0.565 |        -0.032 |          0.038 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M12 | M03 | sce      |   -4.961 |        -6.550 |        -4.305 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F08   | M12 | M03 | wink     |   -9.218 |       -10.212 |        -7.929 |          0.000 | True  | False  |
|   0.800 | H1    | ausgrid   | TFN   | M04 | M00 | rmsce    |   -1.455 |        -1.880 |        -1.421 |          0.000 | True  | False  |
|   0.800 | H2    | ausgrid   | TFN   | M09 | M01 | rmsce    |   -0.513 |        -0.802 |        -0.303 |          0.000 | True  | False  |
|   0.800 | H2    | ausgrid   | TFN   | M09 | M01 | sce      |   -6.563 |        -7.149 |        -5.978 |          0.000 | True  | False  |
|   0.800 | H2    | ausgrid   | TFN   | M09 | M01 | wink     |   -2.452 |        -2.956 |        -2.155 |          0.000 | True  | False  |
|   0.800 | H3    | ausgrid   | TFN   | A7  | A6  | sce      |   -4.344 |        -4.743 |        -4.025 |          0.000 | True  | False  |
|   0.800 | H3    | ausgrid   | TFN   | A7  | A6  | wink     |   -1.020 |        -1.392 |        -0.816 |          0.000 | True  | False  |
|   0.800 | H4    | ausgrid   | TFN   | M10 | M01 | rmsce    |   -2.107 |        -2.538 |        -1.993 |          0.000 | True  | False  |
|   0.800 | H4    | ausgrid   | TFN   | M10 | M02 | rmsce    |    0.837 |         0.951 |         1.376 |          0.000 | False | True   |
|   0.800 | H5    | ausgrid   | TFN   | M11 | M09 | rmsce    |   -0.748 |        -0.888 |        -0.561 |          0.000 | False | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M12 | rmsce    |   -0.584 |        -0.701 |        -0.535 |          0.000 | True  | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M12 | sce      |    0.294 |         0.176 |         0.750 |          0.000 | False | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M12 | wink     |   -0.519 |        -0.632 |        -0.397 |          0.000 | False | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M04 | rmsce    |   -0.265 |        -0.489 |        -0.116 |          0.000 | False | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M04 | sce      |   -7.137 |        -7.706 |        -6.345 |          0.000 | True  | False  |
|   0.800 | H6    | ausgrid   | TFN   | M14 | M04 | wink     |   -3.849 |        -4.763 |        -3.217 |          0.000 | True  | False  |
|   0.800 | H8    | ausgrid   | TFN   | M15 | M14 | rmsce    |    2.301 |         2.375 |         2.863 |          0.000 | False | True   |
|   0.800 | H8    | ausgrid   | TFN   | M15 | M14 | wink     |    3.785 |         3.435 |         4.235 |          0.000 | False | True   |
|   0.900 | H7    | ausgrid   | AV-P6 | M14 | M01 | rmsce    |   -1.094 |        -1.375 |        -0.864 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P6 | M14 | M01 | sce      |   -5.377 |        -7.764 |        -4.224 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P6 | M14 | M01 | wink     |   -5.309 |        -5.777 |        -4.981 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P6 | M12 | M03 | rmsce    |   -0.387 |        -0.447 |        -0.066 |          0.014 | False | False  |
|   0.900 | H7    | ausgrid   | AV-P6 | M12 | M03 | sce      |   -5.841 |        -8.201 |        -4.754 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | AV-P6 | M12 | M03 | wink     |   -5.158 |        -5.676 |        -4.662 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F01   | M14 | M01 | rmsce    |   -0.718 |        -0.782 |        -0.399 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F01   | M14 | M01 | sce      |   -7.312 |        -8.319 |        -5.723 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F01   | M14 | M01 | wink     |   -6.624 |        -7.160 |        -5.443 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F01   | M12 | M03 | rmsce    |   -0.164 |        -0.144 |         0.195 |          0.826 | False | False  |
|   0.900 | H7    | ausgrid   | F01   | M12 | M03 | sce      |   -7.614 |        -8.655 |        -5.974 |          0.000 | True  | False  |
|   0.900 | H7    | ausgrid   | F01   | M12 | M03 | wink     |   -7.408 |        -8.010 |        -6.192 |          0.000 | True  | False  |
|   0.900 | H1    | ausgrid   | C2N   | M04 | M00 | rmsce    |   -3.344 |        -3.858 |        -3.361 |          0.000 | False | False  |
|   0.900 | H2    | ausgrid   | C2N   | M09 | M01 | rmsce    |   -0.064 |        -0.119 |         0.003 |          0.434 | False | False  |
|   0.900 | H2    | ausgrid   | C2N   | M09 | M01 | sce      |   -0.293 |        -0.561 |         0.107 |          1.000 | False | False  |
|   0.900 | H2    | ausgrid   | C2N   | M09 | M01 | wink     |   -0.885 |        -1.310 |        -0.396 |          0.000 | False | False  |
|   0.900 | H3    | ausgrid   | C2N   | A7  | A6  | sce      |   -0.512 |        -0.925 |        -0.399 |          0.000 | False | False  |
|   0.900 | H3    | ausgrid   | C2N   | A7  | A6  | wink     |   -0.273 |        -0.775 |        -0.020 |          0.304 | False | False  |
|   0.900 | H4    | ausgrid   | C2N   | M10 | M01 | rmsce    |   -0.354 |        -0.464 |        -0.305 |          0.000 | False | False  |
|   0.900 | H4    | ausgrid   | C2N   | M10 | M02 | rmsce    |   -0.166 |        -0.287 |         0.193 |          1.000 | False | False  |
|   0.900 | H5    | ausgrid   | C2N   | M11 | M09 | rmsce    |   -0.063 |        -0.143 |         0.084 |          1.000 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M12 | rmsce    |   -0.198 |        -0.302 |        -0.111 |          0.000 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M12 | sce      |    0.263 |        -0.189 |         0.802 |          1.000 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M12 | wink     |    0.108 |        -0.120 |         0.253 |          1.000 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M04 | rmsce    |    0.196 |         0.038 |         0.434 |          0.126 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M04 | sce      |   -0.248 |        -0.897 |         0.363 |          1.000 | False | False  |
|   0.900 | H6    | ausgrid   | C2N   | M14 | M04 | wink     |   -5.792 |        -6.885 |        -4.906 |          0.000 | True  | False  |
|   0.900 | H8    | ausgrid   | C2N   | M15 | M14 | rmsce    |    0.636 |         0.662 |         0.892 |          0.000 | False | True   |
|   0.900 | H8    | ausgrid   | C2N   | M15 | M14 | wink     |    4.575 |         4.068 |         4.721 |          0.000 | False | True   |
|   0.900 | H2    | ausgrid   | TFN   | M09 | M01 | rmsce    |    0.386 |         0.304 |         0.548 |          0.000 | False | False  |
|   0.900 | H2    | ausgrid   | TFN   | M09 | M01 | sce      |   -4.461 |        -5.162 |        -3.699 |          0.000 | True  | False  |
|   0.900 | H2    | ausgrid   | TFN   | M09 | M01 | wink     |   -3.400 |        -4.135 |        -2.831 |          0.000 | True  | False  |
|   0.900 | H3    | ausgrid   | TFN   | A7  | A6  | sce      |   -1.893 |        -2.429 |        -1.249 |          0.000 | True  | False  |
|   0.900 | H3    | ausgrid   | TFN   | A7  | A6  | wink     |   -0.943 |        -1.447 |        -0.684 |          0.000 | False | False  |
|   0.900 | H4    | ausgrid   | TFN   | M10 | M01 | rmsce    |   -0.472 |        -0.707 |        -0.391 |          0.000 | False | False  |
|   0.900 | H4    | ausgrid   | TFN   | M10 | M02 | rmsce    |    0.034 |        -0.055 |         0.305 |          0.376 | False | False  |
|   0.900 | H5    | ausgrid   | TFN   | M11 | M09 | rmsce    |   -0.003 |        -0.064 |         0.213 |          0.378 | False | False  |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M12 | rmsce    |   -0.242 |        -0.321 |        -0.175 |          0.000 | False | False  |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M12 | sce      |    0.545 |         0.438 |         0.903 |          0.000 | False | False  |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M12 | wink     |    1.813 |         1.498 |         2.119 |          0.000 | False | True   |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M04 | rmsce    |    0.537 |         0.542 |         0.816 |          0.000 | False | True   |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M04 | sce      |   -3.573 |        -4.291 |        -3.006 |          0.000 | True  | False  |
|   0.900 | H6    | ausgrid   | TFN   | M14 | M04 | wink     |   -8.475 |        -9.236 |        -7.900 |          0.000 | True  | False  |
|   0.900 | H8    | ausgrid   | TFN   | M15 | M14 | rmsce    |    1.094 |         1.150 |         1.400 |          0.000 | False | True   |
|   0.900 | H8    | ausgrid   | TFN   | M15 | M14 | wink     |    3.271 |         2.658 |         3.440 |          0.000 | False | True   |

effect: RMSCE / SCE differences A − B in pp; wink = IS ratio − 1 in %. Negative = A better.

## 11. Point accuracy of the backbones (secondary)
*Table 13. Point accuracy (supplementary): not available.*

* **Not completed:** the combination study beyond AdaptV (EW, static, Slot-SAP, fixed V, MLPoly/BOA) on the held-out
  cells. The rpool outputs exist on IBEX (`results/eval_pools/`), but they are not summarised here.

## 12. Literature
**How the references were checked.** The arXiv ids below were checked against their arXiv pages on 9 December 2026.
Venues not shown on arXiv are marked *(venue as cited by others; not verified)*.

* **Online conformal under shift.**
  - Gibbs & Candès, *Adaptive Conformal Inference Under Distribution Shift*, arXiv:2106.00170 (NeurIPS 2021).
    ACI, eq. 2: α_{t+1} = α_t + γ(α − err_t), with γ = 0.005 in their experiments and no clipping. M05 follows this
    with daily batched feedback.
  - Angelopoulos, Candès & Tibshirani, *Conformal PID Control for Time Series Prediction*, arXiv:2307.16895
    (NeurIPS 2023). It combines quantile tracking with step size η·B̂_t; the reference code uses the trailing score
    range. The saturating integrator is r_t(x) = K_I tan(x log t/(t C_sat)), and the paper uses signed (asymmetric)
    scores. M06 implements P + I without the scorecaster.
  - Zaffran, Féron, Goude, Josse & Dieuleveut, *Adaptive Conformal Predictions for Time Series*, arXiv:2202.07282
    (AgACI) *(venue as cited by others; not verified)*. Not implemented.
* **Cross-sectional and temporal pooling.** Lin, Trivedi & Sun, *Conformal Prediction with Temporal Quantile
  Adjustments*, arXiv:2205.09940 (NeurIPS 2022).
  - TQA-E (eq. 9) is implemented as M16. It coincides with ACI unless δ < α − 1, and here it was identical.
  - TQA-B is not implemented: no public code exists, and its budget function needs a fitted rank predictor.
* **Weighted and localised conformal prediction.**
  - Tibshirani, Barber, Candès & Ramdas, *Conformal Prediction Under Covariate Shift*, arXiv:1904.06019. Its
    weighted quantile with the test point's mass at +∞ is used in our engine.
  - Barber, Candès, Ramdas & Tibshirani, *Conformal Prediction Beyond Exchangeability*, arXiv:2202.13415.
    Recency-weighted quantiles carry a coverage gap bounded by the weighted total-variation terms. Our λ^age
    weights are of this type, so no finite-sample guarantee is claimed under dependence.
  - Guan, *Localized conformal prediction* (Biometrika 2023) *(arXiv id not verified)*. It motivates the kernel
    localisation of Layer A.
* **Conditional calibration.** Gibbs, Cherian & Candès, *Conformal Prediction With Conditional Guarantees*,
  arXiv:2305.12616. This is the conditional-conformal comparator CC used in the earlier two-layer project. It is
  not rerun here.
* **CQR.** Romano, Patterson & Candès, *Conformalized Quantile Regression*, arXiv:1905.03222. Used for M07 (native
  pair and LightGBM quantiles) and for the feature-CQR ablation.
* **Multivalid conformal.** Bastani et al., *Practical Adversarial Multivalid Conformal Prediction* (NeurIPS 2022)
  *(arXiv id not verified)*. Related to group-conditional guarantees; not implemented.
* **Foundation models.**
  - Ansari et al., *Chronos-2: From Univariate to Universal Forecasting*, arXiv:2510.15821.
  - Das, Kong, Sen & Zhou, *A decoder-only foundation model for time-series forecasting*, arXiv:2310.10688
    (TimesFM; ICML 2024 *(venue as cited by others; not verified)*).
  - Checkpoints: amazon/chronos-2 rev 29ec376, google/timesfm-2.5-200m-pytorch rev 1d95242.
* **Not identified.** "GLCP" (named in the task) could not be identified as a specific published method, so no
  faithful implementation was attempted. The global-only (M01), local-only (M02) and partially pooled (M10/PP-val)
  cross-sectional baselines cover the global-versus-local design space it presumably refers to.

## 13. Final assessment
*[ANSWERS pending]*
