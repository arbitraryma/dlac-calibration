# Heterogeneity-aware adaptive calibration of TSFMs and forecast combinations: preregistered experimental design

**Status.** Written and committed on 9 December 2026, **before any calibration result of this project exists** and
before the forecasts of the 12 confirmatory cells (§2) were inspected.
* FM inference for those cells was submitted at the same time (SLURM 57585822 / 57585824). Their *outcomes*
  (realised loads) are the same data the earlier point-forecasting projects used, so they are not unseen data in
  an absolute sense. But no calibration method of this project has been evaluated on them.
* Any later change is a deviation and is reported as such in `RUN_STATUS.md`.
* The design was written by Claude without a separate user approval round. It fixes the choices the task left
  open, and these are labelled **[decision]**.

## 0. Evidence carried over (exploratory, verified against result files)
These motivate H1–H3 and H7. They are *not* reused as confirmatory evidence. Values were re-read from the FM pilot's
`results/tables/uq_main.csv`, `comparisons*.csv` and `tables_full/` on 9 Dec 2026.

| Finding | Value (London / Ausgrid, dev cells) |
|---|---|
| Raw Chronos-2 90 % coverage | 86.9 % / 86.5 % (lower-tail misses 8.1 / 8.5 %) |
| Chronos-2 raw + Layer B | 89.6 % / 90.1 %, households within ±5 pp 99.5 % / 100 % |
| Chronos-2 raw+B vs P6 M4-sd+B (Winkler) | 3.115 vs 3.487 / 3.000 vs 3.278 |
| Top-disagreement-decile coverage, P6: C2 vs M4-sd+B | 86.1 → 92.1 % / 83.9 → 92.2 % |
| AdaptV(P6) vs fixed V = 14 (nMSE) | 1.003 / 1.003 (full London panel 1.0013 [1.0010, 1.0019]) |
| AdaptV(P6) vs AdaptV(P0), full London panel (3,962 hh, jobs 57565721 / 57566712 COMPLETED) | 0.929 [0.924, 0.932] |
| Chronos-2 quantile-average vs median (nMSE) | 0.934 / 0.926 (post hoc) |

## 1. Research question and status of hypotheses
Can state-dependent localisation (Layer A), adaptive partial pooling of calibration-score distributions and
individual online correction (Layer B) jointly improve predictive-uncertainty calibration across heterogeneous
series, on top of frozen forecasters? Superiority is **not** assumed. Each mechanism must show incremental value in
matched comparisons.

* **Developed from earlier exploratory results:** H1 (Layer B transfers to FM-native intervals), H2 (localisation),
  H3 (disagreement beyond native uncertainty), H7 (model-agnostic).
* **New:** H4, H5, H6 and H8 (partial pooling of calibration distributions; heterogeneity-aware shrinkage) and H9
  (cold start / shift).

## 2. Data, cells and protocol
* **Datasets.** Low Carbon London 2013 (half-hourly kWh) and Ausgrid 2012–13. The 8 rolling windows are those of
  `../../pilots/ibex_run/config.yaml`: test day td = 120 + 30 k, 84 training, 28 validation and 28 test days.
* **Households.**
  - London: the FM pilot's 200 stratified households that are live in the window.
  - Ausgrid: all live households.
  - `results/households/<ds>_w<k>.csv`.
* **[decision] Cells.**
  - **Development (D):** London w2, w6; Ausgrid w3, w6. These were already seen in the FM pilot. They are used for
    smoke tests, reproduction checks and the exploratory "Stage 1" look, and for nothing confirmatory.
  - **Confirmatory (C):** London w0, w1, w3, w4, w5, w7 and Ausgrid w0, w1, w2, w4, w5, w7.
  - Hypotheses are decided on C only. Ausgrid w7 (the known stale-candidate window) is included, and results
    excluding it are reported as well, as in `docs/07_CONFIRMATORY_PLAN.md`.
  - This replaces the task's "expand to 8 windows later". The extra windows serve as a held-out confirmation sample
    instead, which costs about 1 V100-hour of zero-shot inference and avoids redesigning on seen test data.
* **Days within a cell.** Forecasts are issued at midnight for days 0–55 (validation 0–27, test 28–55).
  - Intervals are formed for days 8–55; calibration for day k uses forecast–outcome pairs of days < k only
    (batched day-ahead feedback).
  - Hyper-parameter selection uses days 14–27; the evaluation uses test days 28–55.
  - Regressions (scale models, quantile regression) are fitted on days 8–27.
* **Scale.** Everything is computed on each household's training-window standardised scale (mean, sd + 1e-6). This is
  the scale of the existing caches. Interval scores are in standardised units, comparable within a backbone only.
* **Leakage.** FMs are frozen zero-shot. A calibration quantity for day k uses outcomes of days < k only. State-bin
  thresholds and feature standardisation come from days 1–27.
* **Pretraining overlap.** London Smart Meters is in both FMs' documented corpora, so London is **not** unseen
  zero-shot evaluation. Ausgrid has no documented overlap, which is not proof of absence. No post-cutoff dataset is
  in this pilot; identifying one is listed as required future work (§12).

## 3. Forecast backbones
| ID | Backbone | Cells | Track |
|---|---|---|---|
| F01 | Ridge Global (`lin:Global`, stage-1 cache, oracle temperature in London) | D + C | I |
| F02 | Ridge Local | D + C | I |
| F03 | LightGBM Global | D + C | I |
| F04 | LightGBM K4 (cluster) | D + C | I |
| F05 | LightGBM Local | D + C | I |
| F06 | N-HiTS Global, seed 0 | **D only** (no cache elsewhere) | I |
| F07m / F07a | Chronos-2 median / quantile average (mean of levels 0.05…0.95; an approximate conditional mean) | D + C | I; native quantiles → II |
| F08 | TimesFM-2.5 mean head (channel 0); deciles 0.1…0.9 | D + C | I; II |
| AV-P0, AV-P3, AV-P6 | AdaptV (unchanged `rpool` code) on P0, P3, P6 | D + C | I |
| AV-P2, AV-P7 | AdaptV on P0 + N-HiTS (task P2), and on P0 + N-HiTS + both FMs (task P7 = FM pilot's P8) | D only | I |

* **Pool names in this project:** P0 = {Ridge G, Ridge L, LGBM G, LGBM K4, LGBM L}; P1 = LightGBM {G, K2, K4, K8,
  L}; P2 = P0 + N-HiTS G + N-HiTS L-ft; P3 = {Chronos-2, TimesFM-2.5}; P4 = P0 + Chronos-2; P5 = P0 + TimesFM-2.5;
  P6 = P0 + both FMs; P7 = P2 + both FMs.
* **Chronos-2 in pools.** Chronos-2 enters P3–P7 as its *median*, exactly as in the FM pilot, so the earlier pools
  are reproduced. The quantile-average variant is a secondary pool (P6q).
* **Point convention [decision]:**
  - Squared-error evaluation uses mean-type points (Chronos-2 quantile average, TimesFM mean head).
  - Absolute-error evaluation uses medians.
  - Track I calibration of Chronos-2 is run on both F07a and F07m. F07a is primary.
* **Combination study (secondary, point forecasts).** On C cells, for P0, P1, P3, P4, P5, P6 and P6q (P2 / P7 on D
  only):
  - best single model selected on validation (deployable) and best on test (hindsight, labelled);
  - EW, static convex, rolling unregularised (Slot-SAP), fixed-V regularised (V = 14 and validation-selected V);
  - AdaptV, MLPoly and BOA.

  All of these use the existing `rpool` / `fm_summarize` code. Nothing changes in AdaptV.
* **Native quantiles.** Chronos-2 has 21 levels (0.01, 0.05, …, 0.95, 0.99). TimesFM-2.5 has deciles 0.1–0.9 only.
  - Native pairs: 80 % → (0.1, 0.9) for both; 90 % → (0.05, 0.95) for Chronos-2 only.
  - **TimesFM has no native 90 % pair.** Its Track II base at 90 % is the (0.1, 0.9) pair, labelled "non-native
    base". M00 is undefined for TimesFM at 90 %.
  - 50 % (0.25 / 0.75) is native for Chronos-2 only. 95 % needs 0.025 / 0.975, which neither model has, so 95 % is
    not run.

## 4. Scores, scales and states
* **Track I** (point ŷ): R⁺ = (y − ŷ)/u and R⁻ = (ŷ − y)/u. Bounds are L = ŷ − u q̂⁻ and U = ŷ + u q̂⁺.
* **Track II** (native L^FM, U^FM): R⁺ = (y − U^FM)/u and R⁻ = (L^FM − y)/u. Bounds are L = L^FM − u q̂⁻ and
  U = U^FM + u q̂⁺. q̂ may be negative, so intervals can narrow.
* q̂^± is the calibration quantile at level p = 1 − α/2 of R^±, separately per tail.
* **Scales u > 0** (all forecast-time):
  - *hist*: the trailing mean |e| of the backbone's own point residual for the household and 3-hour slot over the
    last W days. For Track II, e is the FM's primary point residual.
  - *nat*: the native 80 % width q0.9 − q0.1.
  - *iqr*: q0.75 − q0.25 (Chronos-2 only).
  - *fit*: log u = b0 + b1 log hist + b2 log nat + b3 log(d + c_d), fitted by OLS on log|e| over days 8–27, pooled over
    households and slots (the M3 construction). The nat term is dropped for non-FM backbones, and c_d is the median d.
  - **Floor:** u ← max(u, 0.05 × slot-day median of u over households, 1e-3).
  - **Cold start:** hist is replaced by the donors' median hist for the same slot-day when the target has < 1 day of
    feedback.
* **States z** (forecast-time). Each component is mapped to N(0, 1) by its empirical CDF over days 1–27 of the cell
  (all households and slots pooled), then multiplied by Φ⁻¹:
  - ŷ: forecast level, standardised scale.
  - **d:** the SD of the 7 point forecasts of the fixed auxiliary panel P6 (Ridge G/L, LGBM G/K4/L, Chronos-2
    median, TimesFM-2.5), the same for every backbone **[decision]**. A pool-specific d (the backbone pool's own
    candidates) and an AdaptV-weighted d are sensitivity analyses for AdaptV backbones.
  - **ν:** the backbone's own log native 80 % width (FM backbones). For non-FM backbones, Chronos-2's ν is used as an
    auxiliary signal in a sensitivity analysis only.
  - Asymmetry (q.9 + q.1 − 2 q.5)/(q.9 − q.1) and context volatility (sd of the last 7 days, standardised) are used in
    sensitivity analyses only.
  - w: the AdaptV weight vector (AdaptV backbones; A5 only).
  - The slot enters through per-slot pooling (S = 8 slots of 6 half-hours), as in the existing engine.
  - These are three distinct things and are never substituted for one another: between-model disagreement (d),
    within-model predictive uncertainty (ν) and historical error (hist).

## 5. Calibration estimators
Calibration data for day k and slot s are all households' scores of days [k − W, k) in slot s, with W ∈ {7, 14, 28}.

* **Localised CDF.**
  - Kernel weights ω_j = λ^{age_j} exp(−‖z_j − z_o‖² / 2τ²), with τ ∈ {0.5, 1, 2}, λ ∈ {0.95, 1}, and age measured
    in days.
  - Implementation: z_o is replaced by the nearest of K = 256 k-means centroids, fitted per cell and slot on days
    1–27 (the M4 implementation validated in the signal check). Scores are accumulated on a 1,000-point score grid
    whose knots are the validation quantiles of the scores; the grid error is reported in the unit tests.
  - Unlocalised (τ = ∞) uses ω_j = λ^{age}.
* **Finite-sample quantile [decision].** Each component CDF puts a point mass ω_o = 1 (the test point's own kernel
  weight) at +∞, as in weighted conformal prediction (Tibshirani et al. 2019): F̂(r) = Σ_j ω_j 1{R_j ≤ r} /
  (Σ_j ω_j + 1).
  - q̂ = inf{r : F̃(r) ≥ p} on the grid.
  - If no grid point reaches p, q̂ = +∞. This is recorded, and then replaced by the unlocalised global quantile of
    the same scores (the fallback), with the count reported.
  - Under dependence and non-exchangeability this is a **heuristic finite-sample adjustment, not a guarantee**.
* **ESS.** n_eff = (Σω)²/Σω² (weight concentration). If the global component has n_eff < 100, the method falls back to
  the unlocalised version of the same estimator. Concentration ESS is not a dependence-adjusted sample size.
* **Global component** F̂_{G,−i}: leave-one-series-out (the target household's own scores removed, exactly).
* **Individual component** F̂_i: the household's own scores in the window, with the same kernel weights.
* **Partially pooled CDF:** F̃_i = (1 − ρ_i) F̂_i + ρ_i F̂_{G,−i}, inverted on the grid, separately per tail. ρ rules:
  - **PP-n (primary):** ρ_i = κ / (n*_i + κ), where n*_i = n_eff,i / deff is the individual kernel ESS divided by a
    within-day design effect. deff = 1 + (m − 1) ICC with m = 6 half-hours per slot-day; the ICC of the scores is
    estimated per cell on days 1–27. κ ∈ {3, 10, 30, 100} is chosen on validation.
  - Sensitivity variants of n*: number of feedback days × 6; raw kernel ESS.
  - **PP-fix:** ρ ∈ {0.25, 0.5, 0.75}.
  - **PP-val:** one ρ ∈ {0, 0.1, …, 1} per cell, level and tail, chosen on validation.
  - **HA (heterogeneity-aware, M15).**
    - ρ_i = [V_i − C_iG] / [Var(q̂_i − q̂_G) + δ̂²], from a joint moving-day bootstrap (B = 64) of the unlocalised
      own and global quantiles. Resampling the same days for both captures common shocks; the LOO correction is
      dropped inside the bootstrap, which is documented.
    - δ̂² = τ̂²_slot-day = max(0, mean_i[(q̂_G − q̂_i)² − Var(q̂_i − q̂_G)]), the empirical-Bayes method-of-moments
      between-household heterogeneity. ρ_i is clipped to [0, 1].
    - The intensity is state-independent and is applied to the localised mixture.
    - Sensitivity HA-i: δ̂²_i = (n_i/(n_i + n₀)) max(0, (q̂_G − q̂_i)² − Var(q̂_i − q̂_G)) + (n₀/(n_i + n₀)) τ̂², with
      n₀ = 7 days.
  - **EBq:** direct quantile shrinkage q̃ = (1 − ρ_HA) q̂_i + ρ_HA q̂_G. This is a different estimator from CDF pooling
    and is labelled separately.
  - ρ = 1 (global) whenever the household has no feedback.
* **Cluster extension (7.4):** run only if PP shows meaningful value on C; otherwise reported as not run.

## 6. Layer B and online baselines
* **Layer B:** L = L^A − u θ⁻ and U = U^A + u θ⁺. After day t, θ^r ← θ^r + η(m̄^r_t − α/2), separately per tail,
  with η ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10}. This is `conformal/two_layer.layer_b`, unchanged.
  - η is selected per (backbone, method, cell, level) on days 14–27 by the selection rule below.
  - Layer B is applied to every base (fairness).
  - No clipping. Crossing (L > U) is possible: it is counted and evaluated as is (empty interval).
  - The identity mean miss − α/2 = (θ_end − θ_start)/(ηK) is checked numerically.
* **ACI (M05)** (Gibbs & Candès 2021, eq. 2), per household:
  - α_{t+1} = α_t + γ(α − m̄_t), with batched daily feedback (m̄_t = the day's miss rate; a documented deviation from
    per-observation updates).
  - Bounds use the global pooled scores (the M01 distribution) at level 1 − α_t/2 for each tail.
  - α_t < 0 gives an infinite interval (no clipping, as in the paper). It is counted as covered with infinite width,
    and its frequency is reported. Width and interval-score means are reported with and without capping such
    intervals at 2 × the slot-day's largest finite half-width.
  - γ ∈ {0.005, 0.01, 0.05}.
* **Conformal PID (M06)** (Angelopoulos, Candès, Tibshirani 2023), **P + I without scorecaster**, per household and
  tail, on the scaled scores:
  - q_{t+1} = q_t + η_t(m̄_t − α/2) + r_t(Σ_{s≤t}(m̄_s − α/2)), with r_t(x) = K_I tan(x log(t + 1)/(C_sat (t + 1)))
    (saturating to ±∞ outside the principal branch), η_t = lr × range of the household's scores over the trailing
    W days (as in the reference code), C_sat = 1 (code default).
  - K_I = k × the cell's median score range, with k ∈ {0, 0.5, 1, 2} and lr ∈ {0.01, 0.05, 0.1, 0.5}.
  - q_0 = the global pooled quantile at day 8.
  - The scorecaster (D term) is omitted. The method is therefore labelled "Conformal PID (P+I)", not the full PID.
* **TQA-E (M16)** (Lin, Trivedi & Sun 2022, eq. 9): pooled cross-sectional calibration (the M01 distribution) with a
  per-household level adjustment, updated daily.
  - δ ← δ + γ(m̄ − α) if δ ≥ α − 1, else (1 − γ)δ, with γ ∈ {0.005, 0.01, 0.05}. The quantile level per tail is
    1 − (α − δ)/2.
  - TQA-B needs the paper's rank predictor and budget function (eq. 8). It is **not implemented**, and no public code
    exists.
* **CQR (M07):**
  - FM backbones: Romano et al. 2019 on the native pair with pooled rolling calibration and u = 1.
  - Point backbones: CQR on the existing pooled LightGBM quantile models (`results/moe_followup/cqr`, the B4 of the
    MoE follow-up) with u = hist.
  - **Feature CQR (Layer A ablation):** linear quantile regression of R^± (u = hist) on (ŷ, d), (ŷ, ν) and (ŷ, ν, d),
    fitted per slot on days 8–27 over all households, then conformalised with the pooled rolling C2 calibration.

**Selection rule (all tuned choices).** The lowest mean interval score on days 14–27 among options whose validation
coverage is within 1 pp of nominal; otherwise the option closest to nominal coverage. This is the existing rule.
Grids are not fully crossed:
* W ∈ {7, 14, 28} is selected first on the unlocalised global method.
* (τ, λ) is then selected with W fixed.
* κ is then selected with (W, τ, λ) fixed.
* η last.

## 7. Methods (task §9 IDs)
| ID | Definition (Track II for FM backbones, Track I otherwise) |
|---|---|
| M00 | Raw native interval (FM backbones; TimesFM at 80 % only) |
| M01 | A0 global: scale hist, unlocalised, LOO-global CDF (ρ = 1) |
| M02 | Individual: scale hist, unlocalised, ρ = 0 |
| M03 | M01 + Layer B |
| M04 | Native interval + Layer B (FM); for point backbones "ŷ ± 0 + Layer B" is not meaningful, so M04 = M03 there |
| M05 | ACI on the M01 distribution |
| M06 | Conformal PID (P+I) |
| M07 | CQR (see §6) |
| M08 | Previous localisation principle (M4-sd type) = A4 |
| M09 | Proposed Layer A: A8 for FM backbones (fit scale, localisation on ν, d, ŷ); A4 for others (then = M08) |
| M10 | PP-n, unlocalised (scale hist) |
| M11 | PP-n with M09's scale and states |
| M12 | M09 + B |
| M13 | M10 + B |
| **M14** | **M11 + B (primary proposed method)** |
| M15 | HA ρ with M09's scale and states + B |
| M16 | TQA-E |
| EBq | Direct quantile shrinkage with ρ_HA, M09's scale and states, + B (separate estimator) |

**Layer A ablation** (task §6.3, all with the global LOO CDF, ρ = 1, so only the named factor changes):
* A0: hist, none.
* A1: hist, loc ŷ.
* A2: fit(hist, d), none.
* A3: hist, loc (d, ŷ).
* A4: fit(hist, d), loc (d, ŷ).
* A5: hist, loc w (AdaptV backbones).
* A6: hist, loc (ν, ŷ).
* A7: hist, loc (ν, d, ŷ).
* A8: fit(hist, ν, d), loc (ν, d, ŷ).

Plus feature CQR Q-d, Q-ν and Q-νd. Each is run with and without Layer B. Scale ablation (Track II): A0 with u ∈
{hist, nat, iqr, fit}.

**Single FM with auxiliary disagreement:** A6 (no d) vs A7 (d from the auxiliary panel) is exactly this comparison.

**Probabilistic combination (optional, secondary).** The two FMs share levels 0.1…0.9 only, so 80 % is the only common
level.
* Equal-weight and AdaptV(P3)-weighted quantile averaging at 0.1 / 0.9 are reported as "quantile averaging".
* No mixture CDF is built, because TimesFM's tails beyond 0.1 / 0.9 are not supplied.

## 8. Metrics (task §14), common definitions across matched methods
* **Marginal:** coverage, lower- and upper-tail miss rates, |coverage − nominal|.
* **Individual (primary):** RMSCE = sqrt(mean_i (Ĉov_i − (1 − α))²) over households, with Ĉov_i over the 28 × 48 test
  half-hours. Also reported:
  - mean absolute and median individual calibration error;
  - the worst-decile mean of |Ĉov_i − nominal|;
  - shares of households within ±2 pp and ±5 pp;
  - the full distribution.
* **State:** coverage in deciles of d, ν and ŷ, by slot, and in 2-D (ν tercile × d tercile, plus the four corner
  states low/high).
  - Bin thresholds are fixed per cell on days 1–27 and are identical across methods.
  - Reported: the maximum and the count-weighted mean |coverage − nominal| over bins (state calibration error, SCE).
  - **Primary state metric: SCE_max over the 10 d-deciles.** For FM backbones the ν-deciles are also reported.
* **Efficiency:** mean / median width, interval score (Winkler) mean, interval score by d-decile, and the share of
  crossed, empty or infinite intervals.
* **Distributional** (FM, native levels only): pinball loss and a quantile-grid CRPS approximation (labelled), with
  calibration curves over native levels. No PIT, because no complete CDF exists.
* **Adaptation:** daily and cumulative miscoverage, θ and ρ trajectories, and cost.

## 9. Inference
* Paired: within a cell, identical households, half-hours and test days.
* Moving-block bootstrap over test days (block 7; sensitivity 3 and 14), B = 1,000. Each resample redraws day blocks
  per cell and applies them jointly to all households of the cell; cells are resampled independently and pooled
  within a dataset.
* Each statistic (RMSCE difference, SCE_max difference, interval-score ratio) is recomputed on every resample.
* **Aggregation over cells [decision]:** households of all C cells of a dataset are pooled as household-windows for
  RMSCE. The interval score is the mean over all observations (observation-weighted), with the macro mean over
  cells also reported.

## 10. Hypotheses, primary comparisons and decision rules (C cells, 90 % primary; 80 % secondary)
* **Practical thresholds:**
  - RMSCE improvement ≥ 0.5 pp (absolute).
  - SCE_max improvement ≥ 1 pp.
  - Interval-score improvement ≥ 1 %.
  - **Guardrails:** the interval score must not be worse by more than 1 % (upper 95 % bound of the ratio
    < 1.01), and marginal coverage must be within ±1 pp of nominal.
* **Decision per (hypothesis, backbone, dataset):** "met" when the point estimate passes the practical threshold, the
  Holm-adjusted 95 % CI excludes no-effect and the guardrails hold.
* **Classification:**
  - **Supported:** met in both datasets for both FM backbones (Chronos-2 and TimesFM-2.5, Track II), or for the
    backbones named under H7.
  - **Partially supported:** met in at least one dataset × backbone, with no significant practical harm elsewhere.
  - **Not supported:** otherwise.
  - **Insufficient evidence:** when the method could not be run.
* **Multiplicity:** Holm across the primary tests of H1–H9 within each dataset and backbone. Unadjusted values are
  also reported.

| H | Primary comparison (90 %) | Primary metric(s) |
|---|---|---|
| H1 Layer B transfers to native FM intervals | M04 vs M00 (Chronos-2; TimesFM at 80 %) | RMSCE; guardrail IS |
| H2 Localisation | M09 vs M01 | SCE_max (d-deciles) and RMSCE; IS ratio (either calibration metric suffices if IS is non-inferior, or IS improves ≥ 1 % at non-inferior calibration) |
| H3 Disagreement beyond native uncertainty | A7 vs A6; feature-CQR Q-νd vs Q-ν | SCE_max (d-deciles), IS ratio |
| H4 Partial pooling vs global / individual | M10 vs M01 and M10 vs M02 (both must hold) | RMSCE, IS |
| H5 Pooling beyond Layer A | M11 vs M09 | RMSCE |
| H6 Beyond online correction | M14 vs M12, M04, M05, M06 (each reported; supported only if vs M12 and vs M04 hold) | RMSCE, SCE_max, IS |
| H7 Model-agnostic | M14 vs M01 and M12 vs M03, within each of F01, F03, F05, F07a, F08, AV-P0, AV-P6 (Track I); F06 / AV-P2 / AV-P7 on D, exploratory | RMSCE, SCE_max, IS (per backbone) |
| H8 Heterogeneity-aware shrinkage | M15 vs M14 | RMSCE, IS |
| H9 Cold start / shift | §11 | target-household RMSCE over deployment days 1–7 and 1–28 |

## 11. Cold-start experiment
* **Cells:** C cells, Chronos-2 Track II (primary) and AV-P6 Track I (secondary), 90 %.
* **Split:** households are split at random (seed 20261210) into 30 % targets and 70 % donors, per cell.
* **Feedback:** each target has D ∈ {0, 1, 3, 7, 14, 28} days of individual forecast–outcome pairs before test day 28.
  - Its own scores are available from day 28 − D on, accumulating during the test period.
  - Layer B starts at θ = 0 on day 28 − D.
  - The forecasts and forecast context are unchanged; only calibration feedback varies.
  - Donors have full feedback.
* **Fallbacks:** with D = 0, hist uses the donor median (§4) and ρ = 1 until the first own day arrives.
* **Methods:** raw (M00), global (M01), individual (M02, D ≥ 3), M04, M10, M11, M13, M14, M15.
* **Metrics:**
  - Target-household RMSCE, coverage and IS over the whole test period.
  - The same metrics over deployment days 1, 1–3, 1–7, 1–14, 1–28 (sequential view).
  - For D ≥ 7, the "initial" view separates the first 7 test days.
* **Shift:** a descriptive event study of days whose global miscoverage under M01 exceeds the 90th percentile of the
  validation daily miscoverage: the miss rate on days 0…+5 after the event, per method. The simulation (§12)
  carries the controlled shift experiments.

## 12. Simulation study (CPU, no FM inference)
* **Panel:** N ∈ {50, 200} series, T = 56 days, 8 slots × 6 steps, a synthetic predictive interval (a Gaussian
  predictive quantile pair) and outcomes with known calibration.
* **Settings:**
  - (S1) homogeneous;
  - (S2) moderate and (S3) strong between-series scale miscalibration (log-normal per series, sd 0.1 / 0.4);
  - (S4) cluster-specific (4 clusters);
  - (S5) state-dependent variance (a known state z drives the scale);
  - (S6) asymmetric tails;
  - (S7) a shared volatility jump at day 40;
  - (S8) individual jumps for 20 % of series;
  - (S9) AR(1) day-level errors (ρ_d = 0.5) plus common day shocks;
  - (S10) short histories (cold-start targets).
* **Methods:** global, individual, PP-n, PP-val, HA, EBq, each ± Layer B, plus oracle quantiles and an oracle ρ (the
  ρ minimising the calibration MSE given the true series quantiles).
* **Size:** a small reproducible pilot (R = 20 replications, seed 1000 + r) first, then R = 100 for the reported
  table.
* Settings where pooling should hurt (S3 with long histories) and where Layer B alone suffices (S8) are included on
  purpose.

## 13. Staging and compute
* **Stage 0:** audit, unit tests and a smoke test (1 D cell, 20 households).
* **Stage 1:** D cells, FM backbones, all methods. Exploratory; used to check correctness, not to tune the design.
  Any method change after Stage 1 is a deviation.
* **Stage 2–3:** C cells, all backbones, ablations, ± Layer B.
* **Stage 4:** cold start and simulation.
* **Stage 5:** the full London panel (3,962 households, w2 / w6) for M01 / M04 / M12 / M14 if compute allows,
  exploratory.
* All CPU via SLURM arrays (one task per cell × backbone), checkpointed per task.

## 14. Deliverables
`REPORT.md` / `REPORT.pdf`, `METHODS.md`, `RESULTS_SUMMARY.md`, `RUN_STATUS.md`, CSV summaries, figures 1–14 and
tables 1–12 (task §18). Large per-household / per-observation arrays stay on IBEX.
