# Final validation, methodology simplification and publication-readiness assessment of disagreement-aware adaptive calibration for household load forecasts

*Final report, 10 December 2026. Every number comes from completed runs; nothing is projected. The tables are in
`final_validation/tables/` (T01–T16, CSV + Markdown) and the figures in `final_validation/figures/` (F01–F10, each
with its plotted data in `figures/data/`). The companion documents are listed in §20.*

## 1. Summary

**Question.** Can a calibration layer that sits on top of any household load forecaster produce intervals that are
both *efficient* and *calibrated across households and forecast-time states*? Forecasters include classical
models, deep networks and time-series foundation models (TSFMs).

**What was tested.**

| Item | Detail |
|---|---|
| Original framework (M14) | Global conformal → state localisation (Layer A) → adaptive partial pooling → per-household online correction (Layer B) |
| Phase-1 confirmatory study | Preregistered (commit 2080e93); 12 cells, London + Ausgrid |
| Final validation | Re-ran all comparisons on the confirmatory cells; added N-HiTS as a held-out backbone; ran a frozen external validation on post-cutoff SSEN data; completed the cold-start, decision, leakage, inference and compute analyses |

**Main findings.**
1. **Pooling does not help.** Adaptive partial pooling and shrinkage add nothing over the simpler M12 = global +
   Layer A + Layer B. They are removed. M12 is a *post-confirmatory* simplification and is labelled as such.
2. **M12 is robustly better than strong baselines on point-forecast backbones.**
   - Lower interval score than global conformal (M01), global + online correction (M03), ACI, AgACI, Conformal PID
     and the PID scorecaster.
   - Much lower worst-decile state miscalibration.
   - Coverage stays within ±1 pp.
   - IS ratio vs M03 at 90 %: median 0.939 in the confirmatory data, 0.954 on the N-HiTS held-out backbone and 0.966
     in SSEN.
3. **External validation.** In the frozen SSEN test the main rules E1 and E2 are both supported 8/8. Pooling (E5)
   and the universal usefulness of disagreement (E6) are not.
4. **Native FM quantiles.** Chronos-2's native quantiles are already well calibrated and M12 adds ≤ 1 %. TimesFM-2.5
   benefits from localisation.
5. **Cold start (H9).** Not supported for the primary backbone. Unseen households benefit from Layer A.
6. **Decision study.** M12 lowers an asymmetric provisioning loss by 0.8–3.5 % relative to M03.
7. **Robustness.** Conclusions survive the robustness and leakage checks. RMSCE-based conclusions are weaker than
   IS- and SCE-based ones.

**Recommendation.** Stop method development and write for Applied Energy (§19).

## 2. What changed since the preregistration

| Item | Preregistered (phase 1) | Final validation |
|---|---|---|
| Primary method | M14 = A + adaptive pooling + B | **M12 = global + A + B**, chosen after the confirmatory results (post-confirmatory) |
| Pooling / shrinkage | Core hypotheses H4–H6, H8 | Not supported; reported as negative ablations |
| Hypotheses H1–H8 | Decided in phase 1 | **Unchanged** (Table T03) |
| H9 (cold start) | Specified loosely | Operationalised after a descriptive table (deviation FV-D3); reported as secondary |
| Independent test | None | SSEN, with protocol and amendment A1 frozen before any external forecast |
| N-HiTS | Dev cells only | Trained and evaluated on all confirmatory cells (held-out extension) |
| Decision rules and thresholds | RMSCE −0.5 pp, SCE_max −1 pp, IS ≤ 0.99; guardrails | **Unchanged** |

## 3. Data and protocol (T01, T02a/b)

**Datasets.**

| Dataset | Content | Role | Windows |
|---|---|---|---|
| London (Low Carbon London, 2013) | 200 households, kWh per half-hour | Confirmatory (+ 2 dev windows) | 6 |
| Ausgrid (2012–13) | 299 households, kWh per half-hour | Confirmatory (+ 2 dev windows) | 6 |
| SSEN LV feeders (2025-11 to 2026-08) | 300 feeders, kWh *per meter* per half-hour (average household demand on the feeder) | External | 5 (window 2 excluded by A1 for a system-wide outage day) |

**Protocol.**
- Rolling windows with day-ahead forecasts at midnight: 84 training days, then 56 forecast days.
- Calibration history on days 8–27, tuning on days 14–27, test on days 28–55. Intervals cover 48 half-hours per day.

**Backbones.**

| Track | Group | Backbones |
|---|---|---|
| Track I (point forecasts) | Stage 1 | Ridge Global (F01), LightGBM Global / Local (F03, F05) |
| Track I | Deep | N-HiTS (F06) |
| Track I | FM points | Chronos-2 quantile-average and median (F07a, F07m); TimesFM-2.5 mean (F08) |
| Track I | AdaptV combinations | AV-P0, P2, P3, P6, P7 |
| Track II (native quantiles) | – | Chronos-2 (C2N), TimesFM-2.5 deciles (TFN) |

- The primary Track I set has seven confirmatory backbones (F01, F03, F05, F07a, F08, AV-P0, AV-P6). F06 is added
  in the held-out extension and in SSEN.
- TimesFM's 0.1–0.9 pair is its native **80 %** interval. At 90 % it serves only as a base.

## 4. Method (FINAL_METHODS.md; Figure F01)

![F01](figures/F01_architecture.png)

*Figure F01. M12 architecture. Pooling and shrinkage are removed.*

**The three components.**
1. **Global split conformal (M01).**
   - Scores: scaled one-sided residuals R⁻ = (ℓ⁰ − y)/u and R⁺ = (y − u⁰)/u, per slot.
   - Quantile: pooled over all households in a recency window W, leave-one-household-out.
2. **Layer A (M09).**
   - A kernel-weighted quantile of the same scores. Weights depend on the distance between the target's
     forecast-time state and each score's state.
   - State components: forecast level, residual scale, model disagreement d (SD of 7 pool forecasts) and, for FMs,
     native width.
   - Safeguards: an ESS floor with fallback to the global quantile.
3. **Layer B.** A per-household, per-tail additive offset θ (scaled by u), updated after each day by
   θ ← θ + η(miss − α/2).

**Hyperparameters.** W, τ, λ and η are selected on tuning days by the rule: lowest tuning IS among options with
coverage within ±1 pp.

**What is guaranteed.**
- Marginal coverage of the base, under exchangeability.
- A deterministic identity for Layer B: long-run per-household, per-tail miscoverage equals α/2 + Δθ/(η|J|).
- **No conditional-coverage guarantee is claimed.**

**Crossing.**
- θ is not clipped, so crossing is possible. It occurred in 86/720 M12 runs, at a mean share of 1.4·10⁻⁵ and a
  maximum of 0.147 %. For comparison, M01 reached 0.47 % and CQR 0.87 %.
- M12 never produced infinite bounds.

## 5. Original hypotheses (T03)

| Hypothesis | 90 % | 80 % |
|---|---|---|
| H1 (native FM + B vs native) | partially (London C2N) | partially (C2N London, TFN both) |
| H2, H3 (TFN localisation) | partially | partially |
| H4–H6 (pooling) | not supported (H6: harm for TFN) | not supported |
| H7 (Layer A + B vs B on point backbones) | **supported**, 14/14 | **supported**, 14/14 |
| H8 (full method vs simpler) | not supported (harm for both FMs, both datasets) | not supported |
| H9 (cold start; FV-D3) | not supported for C2N (0 of 24 D × h × dataset cells); partly for AV-P6 (14 of 24, mostly at h = 7) | – |

**Reading.** The supported hypothesis, H7, is the contrast that defines M12. The pooling hypotheses fail.

## 6. Main comparison: M12 vs global, online and advanced baselines (T04, T06, F04)

**Table A (from T06).** 90 %, Track I. "met" follows the preregistered rule.

| Baseline | Confirmatory primary (14): met / IS median | N-HiTS held-out (6): met / IS median | SSEN primary (8): met / IS median |
|---|---|---|---|
| M03 global + B | 14 / 0.939 | 6 / 0.954 | 8 / 0.966 |
| M01 global conformal | 14 / 0.932 | 6 / 0.948 | 8 / 0.964 |
| ACI | 14 / 0.932 | 6 / 0.947 | 8 / 0.964 |
| AgACI | 14 / 0.932 | 6 / 0.949 | 8 / 0.965 |
| Conformal PID | 14 / 0.927 | 6 / 0.947 | 8 / 0.963 |
| PID + scorecaster | 14 / 0.844 (RMSCE harm 3) | 6 / 0.842 | 8 / 0.919 |
| CQR | 11 / 0.972 (IS harm 2) | 6 / 0.962 | 8 / 0.912 |
| Conditional conformal + B | 13 / 0.956 (RMSCE harm 2) | 6 / 0.962 | 7 / 0.978 |
| A1 + B (level-only localisation) | 13 / 0.961 | 6 / 0.965 | 7 / 0.976 |

**Where the gains come from.**
- The largest IS gains are for the FM point forecasts: F07a 0.873–0.892, F07m similar.
- The smallest are for the AdaptV combinations: 0.96–0.98.
- At 80 % the pattern is the same, slightly smaller: M12 vs M03 median 0.949, met 14/14.
- M12 has a lower SCE_max *and* a lower IS than both M01 and M03 in all 68 Track I backbone × dataset × level
  groups (T04, which includes SSEN). For example, Ausgrid F07a at 90 %: SCE_max M01 5.83 pp, M03 5.74 pp,
  M12 0.38 pp.

![F04](figures/F04_is_improvement.png)

*Figure F04. IS change of M12 vs M03 and M01 by backbone and dataset (90 %, 95 % basic block-bootstrap CI).*

## 7. Conditional calibration (F02, F03, F05, F06)

**Disagreement deciles (F02, F05).**
- Global conformal over-covers low-disagreement targets (≈ 94 %) and under-covers the top decile (82–84 %).
- Layer B does not change this: M03 tracks M01.
- Layer A flattens coverage across deciles. M12 stays within 89–92 %.
- It does so by narrowing the intervals where the forecasters agree and widening them where they disagree.
- The same pattern holds in SSEN.
- For the TimesFM native 0.1–0.9 pair, coverage falls from 83 % to 76 % across deciles. Calibrated arms remove most
  of this.

![F02](figures/F02_coverage_by_disagreement.png)

*Figure F02. Coverage by forecast-time disagreement decile, 90 % nominal.*

![F05](figures/F05_conditional_calibration_width.png)

*Figure F05. Width and coverage by disagreement decile; median over the 7 primary backbones.*

**Household coverage (F03, F06).**
- Layer A alone (M09) leaves a wide spread of household coverage.
- Layer B narrows it. M12 has the tightest household distribution in every dataset.
- Its cumulative household RMSCE falls fastest over the 28 test days (F06).

![F03](figures/F03_household_coverage.png)

*Figure F03. Household realised coverage, Chronos-2 point backbone (F07a).*

![F06](figures/F06_online_trajectories.png)

*Figure F06. Cumulative household RMSCE over the test days (median over primary backbones).*

**Forecast-time risk periods (T14d, 90 %).**

| Stratum (forecast-time) | Ausgrid: M01 → M12 coverage | London: M01 → M12 coverage | Effect on IS |
|---|---|---|---|
| Top decile of disagreement | 81.5 → 91.6 % | 84.0 → 91.5 % | M12 lower |
| Top decile of forecast level | 82.4 → 88.4 % | 83.3 → 88.1 % | M12 lower |
| Top decile of forecast ramp | 81.9 → 86.7 % | 82.6 → 86.3 % | M12 lower |
| Evening peak 18–21 | ≈ 90 %, unchanged | ≈ 90 %, unchanged | M12 lower (Ausgrid 4.87 vs 5.04; London 4.73 vs 4.85) |
| Morning 06–09 | ≈ 90 %, unchanged | ≈ 90 %, unchanged | M12 lower in both |

- The top-decile *realised* demand stratum is descriptive only, since it conditions on the outcome. There, all
  methods under-cover (65–70 %), with M12 the least bad.

## 8. Native foundation-model intervals (T05)

**Chronos-2 (C2N).**
- Native 90 % (0.05–0.95) coverage is 86.4 % in Ausgrid, with an RMSCE of 4.8 pp.
- Layer B on the native quantiles (M04) brings coverage to 89.5 % and RMSCE to 1.5 pp, but *raises* IS
  (3.36 vs 3.18) by widening.
- Residual conformal on the median (M01/M03/M12) reaches coverage with IS 3.17–3.19.
- M12 vs M03 is not met in either confirmatory dataset (IS 0.9996, 0.991) or in SSEN (1.000).
- **Conclusion:** Chronos-2's native quantiles are a good base. M12 adds state calibration (SCE 0.50 vs 0.71 pp in
  Ausgrid) but not efficiency.

**TimesFM-2.5 (TFN).**
- Its native 80 % interval (0.1–0.9) is miscalibrated: Ausgrid 81.5 % coverage, SCE_max 7.3 pp.
- Layer A fixes the state dependence: M12 SCE 1.6 pp and IS 2.53 vs 2.61 for M04.
- M12 vs M04 at 90 %: IS 0.947 (London) and 0.899 (Ausgrid).

**London caveat.** London is in both FMs' pretraining corpora, so London FM results are not zero-shot
(FINAL_DATA_LEAKAGE_AUDIT.md, L12). Ausgrid has no documented overlap. SSEN post-dates both checkpoints.

## 9. Ablations (T07–T10)

**Layer A (T07).**

| Contrast | Confirmatory Track I | SSEN Track I | Comment |
|---|---|---|---|
| M09 vs M01 (Layer A alone) | IS 0.945 (18/18 met), RMSCE +0.40 pp (harm 17/18) | IS 0.969 | Layer A alone *worsens* household RMSCE |
| M12 vs M03 (Layer A given B) | IS 0.939 and RMSCE −0.32 pp (18/18, no harm) | 10/10 | The harm disappears once B is present |
| M12 vs A1+B (full state vs level only) | 17/18, IS 0.959 | 8/10, IS 0.976 | The full state adds over level-only localisation |
| M12 vs CC+B (kernel vs linear conditional conformal) | 17/18, IS 0.955 | 8/10, IS 0.978 | – |
| Track II | 2/4 | 1/2 | Weaker |

**Disagreement (T08; SSEN rule E6).**
- *Replacing the scale state by d (L-d+B vs L-u+B):* SCE_max falls by 2.5–7.4 pp for the Track I ablation
  backbones. IS changes by −0.3 % to +1.1 %, with harm for AV-P6 London.
- *Adding d to (level, scale) or to level:* met in about half of the confirmatory groups, mostly through SCE.
- *SSEN E6:* 1/5 for both contrasts, with IS harm in 4/5.
- **Conclusion:** d is a useful state for state-conditional calibration on some backbones. It is not a universally
  useful ingredient.

**Layer B and latency (T09).**
- M12 vs M09: RMSCE −1.65 pp, IS 0.991, met 18/18.
- M03 vs M01: RMSCE −0.79 pp, met 16/18. In SSEN it is met in 1/10: household heterogeneity is smaller there, and
  feeders average ≥ 10 meters.
- **Lag-2 feedback** costs 0.1–0.3 % IS. M12-lag2 vs M03-lag2 is still met in 6/8.
- Exception: C2N Ausgrid M04 loses 6.7 % IS under lag 2.

**Pooling and shrinkage (T10a, T10b).**
- *M14 vs M12 at 90 %:* 0/18 confirmatory, 0/6 N-HiTS, 0/12 SSEN. IS harm in 7/18 and 7/12.
- *At 80 %:* SSEN shows harm in 10/12.
- *At 60 %:* 5/10 met, on RMSCE only (−0.56 pp).
- *Phase-1 shrinkage variants (EBq, M15, PP*):* none improves on M09+B in IS or SCE (T10b).

## 10. N-HiTS held-out extension (T11a/b)

- M12 vs M03 met in 12/12 groups: 3 backbones × 2 datasets × 2 levels, with IS 0.931–0.982.
- M14 vs M12 met in 0/12.
- Seed sensitivity is negligible. The 90 % IS ratio is 0.9305 / 0.9319 / 0.9320 in Ausgrid and
  0.9596 / 0.9603 / 0.9602 in London across seeds 0–2.

## 11. Cold start (T12, F07)

**Design.**
- 30 % of households are held out as targets.
- D ∈ {0, 1, 3, 7, 14, 28} days of own feedback precede the test period; "none" means the household is unseen
  throughout.
- Target-cluster bootstrap with B = 2000.

**Findings.**
- **C2N:** M14 vs M03 (the H9 contrast) is never met. M12 is slightly *worse* than M03 in target RMSCE at small D
  (+0.2 to +0.3 pp): localisation adds little to Chronos-2 quantiles, and Layer A's spread costs RMSCE until
  Layer B catches up.
- **AV-P6:** M14 vs M03 is met at h = 7 for most D in both datasets, and at h = 28 for D = 14 and D = 28.
- **Unseen households (D = none):** Layer B cannot act. M12/M14 vs M03 lowers target RMSCE by 1.3–2.2 pp for
  AV-P6, through Layer A.
- **Problem 3** (limited own history for the *forecaster*) was not tested. It is a limitation.

![F07](figures/F07_cold_start.png)

*Figure F07. Target RMSCE over the first h test days. M01/M03 and M12/M14 coincide when D = none.*

## 12. External validation on SSEN (T13a/b, F09)

**Protocol.**
- Frozen before any external forecast: EXTERNAL_VALIDATION_PROTOCOL.md (commit 8af7279), with Amendment A1 (data
  properties only).
- The dataset was not changed after the results were seen.

**Decisions (B = 2000, 5/5 windows):**

| Rule | Result |
|---|---|
| E1, M12 vs M03 (8 primary) | **SUPPORTED 8/8.** IS 0.949–0.983. 4/4 secondary. |
| E2, M12 vs M01 | **SUPPORTED 8/8** |
| E3, native FM | C2N: M12 vs M04 met on IS (0.989), RMSCE harm +0.15 pp; M12 vs M01 not met. TFN (80 %): M12 vs M04 met (SCE −3.35 pp, IS 0.983; RMSCE harm +0.40 pp); M12 vs M01 met on SCE. |
| E4, M12 vs ACI / AgACI / PID / PID-SC / CC+B | Claimed: 8/8, 8/8, 8/8, 8/8 and 7/8 (CC+B: RMSCE harm 2) |
| E5, M14 vs M12 | 0/8, harm 7 (AV-P0 IS 1.011). Pooling not re-admitted. |
| E6, disagreement | 1/5 for both contrasts. No universal claim. |

- All decisions are identical under the wider Holm family.
- **Effects are smaller than in the confirmatory data** (median IS 0.966 vs 0.939). Feeder per-meter series are
  smoother, and their household heterogeneity is averaged over ≥ 10 meters.

**SSEN point accuracy (nMSE).**

| Backbone | nMSE |
|---|---|
| AV-P7 | 0.476 |
| AV-P6 | 0.477 |
| F07a | 0.477 |
| AV-P3 | 0.479 |
| F08 | 0.484 |
| F07m | 0.489 (best MAE: 0.404) |
| AV-P2 | 0.504 |
| F06 | 0.528 |
| AV-P0 | 0.542 |
| F03 | 0.577 |
| F01 | 0.592 |
| F05 | 0.650 |

The FMs and FM-containing combinations are the most accurate on post-cutoff data.

![F09](figures/F09_external_validation.png)

*Figure F09. SSEN, 90 %: IS and SCE_max changes of M12 vs the baselines.*

## 13. Decision study (T14a–d, F08)

**Loss.** Provisioning a at the upper bound of a (2τ − 1) interval, with loss c_u(y − a)₊ + (a − y)₊, c_u = τ/(1 − τ),
in kWh.
- This equals the τ-pinball loss scaled by 1/(1 − τ). It is a stylised, *proper* evaluation of the upper bound as a
  τ-quantile.
- No monetary claims are made.
- Upper bounds are used as quantiles only where their one-sided calibration was checked. At τ = 0.95, M12's
  upper-miss frequency is 0.050 in Ausgrid.

**Results at τ = 0.95** (median arm/M12 ratio over the primary backbones; count of backbones with CI > 0):

| Arm | Ausgrid | London | SSEN |
|---|---|---|---|
| Point forecast | 2.19 | 2.23 | 2.86 |
| M03 | 1.035 (8/8) | 1.025 (7/8) | 1.008 (8/8) |
| M01 | 1.038 | 1.029 | 1.011 |
| AgACI | 1.041 | 1.027 | 1.010 |
| PID-SC | 1.25 | 1.13 | 1.07 |
| CQR | 1.071 | 1.064 | 1.15 |
| M14 | 1.018 (worse in 6) | 0.997 (better in 5) | 1.001 |

**Further detail.**
- About 71–75 % of households have a higher loss under M03 than under M12. The per-household ratio p10–p90 is
  0.97–1.13.
- At τ = 0.9 and τ = 0.8, M12 again has the lowest loss of all arms except M14 (≈ 1.000).

**FM native quantiles.**
- The Chronos-2 native q0.95 ties M12 in London (ratio 1.0002) and Ausgrid (1.0035, CI includes 0). It is worse in
  SSEN (1.011).
- TimesFM has no native 0.95 quantile, so its τ = 0.95 arm is unmatched.

![F08](figures/F08_decision_loss.png)

*Figure F08. Decision loss of each arm relative to M12, by τ.*

## 14. Statistical robustness (T15a/b; FINAL_STATISTICAL_INFERENCE_AUDIT.md)

**Main analysis.** Paired moving-block bootstrap over days (L = 7, B = 2000), basic CIs, Holm within each
dataset × backbone × level × metric.

**Robustness analysis (B = 5000).**
- *IS conclusions are stable.* For M12 vs M03, 59/60 groups have a CI excluding 1 at L = 3, 7 and 14, and 58/60
  under the household × day two-way bootstrap, with either CI type.
- *RMSCE conclusions are interval-type sensitive.* For M12 vs M03, the basic CI excludes 0 in 28/60 groups at L = 7
  and 21/60 under the two-way scheme; the percentile CI does so in 54/60 and 50/60.
  - The cause is resampling bias in the nonlinear RMSCE (median 0.02–0.40 pp; maximum 0.81 pp).
  - This is also why some basic CIs exclude their own estimate.
- *p-values* at the Monte-Carlo floor are reported as p ≤ 1/B, never as 0.

**RMSCE noise floor.** Even an oracle has RMSCE ≈ 0.82 pp from sampling. Layer B steers realised misses and can go
below it: 0.37–0.50 pp in simulation S2–S4. RMSCE is therefore never used alone.

**Temperature leakage (T15b).**
- Replacing the realised temperature (an oracle input to the stage-1 models, and through them to the pools and d)
  by persistence leaves all Track I decisions unchanged.
- Six of 156 contrasts flip, all in Ausgrid. They include C2N M12 vs AgACI / CC / CC+B, met → not met.

## 15. Simulation: why the components behave as they do (Table 11, unchanged)

The simulation used N = 200, 100 replications, 90 %.

| Setting | What happens | Explains |
|---|---|---|
| S1: homogeneous | Almost all methods ≈ the oracle (RMSCE 0.74–0.84 pp; fixed pooling PP-n 1.02) | No gain is expected when households are alike |
| S2–S4: stable scale heterogeneity, clusters | Global + B reaches RMSCE 0.37–0.50 pp (oracle 0.81–0.82) and IS within 0.5 % of the oracle. Pooling variants are no better. | Layer B already handles stable household differences, so **pooling is redundant** (H4–H6, E5) |
| S5: state-dependent variance | Localisation recovers almost all of the oracle's efficiency (loc-global IS 4.42 vs oracle 4.39 vs global 5.04) but raises RMSCE (1.01 vs 0.82); loc-PP+B reaches 0.35 pp | **Layer A gives the efficiency and Layer B fixes its RMSCE cost.** This is the M09 vs M12 pattern in the data. |
| S7: common volatility jump | No method handles it (RMSCE ≈ 3–4 pp) | A limitation shared by all methods |
| S8: individual jumps | Individual calibration wins (2.5 vs 8.7 pp) | The only setting where per-household estimation would pay. The real data do not show it (M02 IS 3.97 vs 3.48 for M01, T10b). |
| S9: AR(1) + common day shocks | Every method rises to 1.3–2.4 pp (uncalibrated 3.3) | Temporal dependence widens all RMSCEs; it motivates block bootstrap inference |
| S10: S3 with short histories | Global + B 0.64 pp, individual 1.17 pp | Pooling through the *global* base handles short histories; cold start needs no separate pooling layer |

## 16. Compute (T16a/b, F10)

**Calibration** (one CPU core per window; 48 days × all households × 48 half-hours).
- M01: 8.5–15.8 s.
- M12 at fixed hyperparameters: 83–136 s, i.e. **5.8–14.2 ms per household-forecast-day**. Of this, Layer A takes
  about 72–120 s per window and Layer B about 6 ms per window (median 0.17 % of M12; at most 1.6 %).
- M12 including the (τ, λ) grid search: 442–772 s.
- M14 costs 85–139 s more than M12.
- Baselines: AgACI 1–2 s; PID-SC 4.5–11.5 s; conditional conformal 843–1408 s.
- Peak memory ≤ 1.8 GB.

**Forecasting** (for context).
- Chronos-2: 65 s per window for 16,800 series (context 4032), A100, 3.0 GB GPU memory.
- TimesFM-2.5: 64 s, 13 GB.
- Stage 1: 28–43 s on 8 CPU cores.
- N-HiTS: 1–6 min per window and seed.
- The calibration cost is therefore of the same order as one FM inference pass, on a single CPU core, and needs no
  retraining.

**Scaling.**
- The pooled score set grows with N·W, so per-day cost grows faster than linearly in N.
- Across datasets, the measured times do not isolate N: London (N = 200) is slower than Ausgrid (N = 299). The
  selected recency windows and states dominate.
- No dedicated scaling experiment was run, so nothing is extrapolated beyond N = 300.

![F10](figures/F10_performance_vs_cost.png)

*Figure F10. Median IS vs global conformal against calibration time (confirmatory Track I, 90 %). M12 time
includes the hyperparameter grid.*

## 17. Component decisions (METHOD_COMPONENT_DECISIONS.md)

| Decision | Components |
|---|---|
| RETAIN AS CORE | Global base, Layer A, Layer B |
| SECONDARY | Disagreement state, native FM calibration, decision study |
| LIMITATION / SECONDARY | Cold start |
| SUPPLEMENTARY | N-HiTS extension, latency variant |
| REMOVE (negative ablations) | Adaptive partial pooling, heterogeneity-aware shrinkage |

The name "DDAC" over-weights disagreement. A name that stresses state-dependent, household-adaptive calibration is
more accurate.

## 18. Limitations

1. **Post-confirmatory simplification.** M12 was chosen after the confirmatory study. SSEN is its only independent
   test.
2. **Oracle temperature** in the stage-1 models for London and Ausgrid. This is disclosed and its sensitivity
   analysed; SSEN has no temperature.
3. **London pretraining overlap** with both FMs. Ausgrid's overlap is undocumented, not verified absent.
4. **Window dependence.** Training periods overlap across windows, so pooled CIs are somewhat narrow. Counts of
   backbones are reported as well.
5. **No conditional-coverage guarantee.** The SCE gains are empirical.
6. **RMSCE sampling floor and feedback steering.**
7. **Baselines.** AgACI, Conformal PID, PID-SC and conditional conformal are re-implementations. TQA-B and SPCI are
   not included.
8. **Cold start.** Problem 3 (limited forecasting context) is untested. H9 was operationalised post hoc.
9. **Decision study.** Stylised: pinball-equivalent, no prices.
10. **SSEN data.** Feeder averages over ≥ 10 meters, not single households. Eligibility used future data
    availability (no outcomes or forecasts).
11. **Single domain** (electricity).

## 19. Publication readiness (PUBLICATION_READINESS.md)

**Direction A: Applied Energy. Ready to write.**
- Sufficient: the confirmatory, held-out and external evidence; the ablations, audits, compute and decision study.
- Essential: honest framing of the simplification; exact guarantees; the disclosures in §18.
- Optional: cold-start problem 3; a second post-cutoff dataset; a temperature-forecast input; TQA-B / SPCI; a
  priced decision study.

**Direction B: AI/ML venue. Not recommended now.**
- Methodological novelty is limited and there is no new guarantee.
- A minimal plan would be: a localised long-run coverage bound (theory), plus a frozen 3–4-domain benchmark against
  the newest online-aggregation methods.

**More methodology work** is not justified. **Writing should start.**

## 20. Deliverables

**Documents.**
- FINAL_REPORT (.md / .pdf), EXECUTIVE_SUMMARY, FINAL_METHODS.
- FINAL_DATA_LEAKAGE_AUDIT, FINAL_STATISTICAL_INFERENCE_AUDIT.
- EXTERNAL_VALIDATION_PROTOCOL, NOVELTY_AND_LITERATURE_REVIEW.
- PUBLICATION_READINESS, METHOD_COMPONENT_DECISIONS, EXPERIMENT_COMPLETION_STATUS.

**Results.**
- `tables/` (T01–T16), `figures/` (F01–F10, with data).
- `results/{main,ext,nhits,leak,cold,figdata}`.
- Pilot-level `results/tables/fv_*.csv`.

**Code and logs.**
- `scripts/`: `fv_cell`, `fv_aggregate`, `fv_inference`, `fv_decision_agg`, `fv_tables`, `fv_figures`, etc.
- `slurm/`, `configs/`.
- `logs/fv_slurm_logs.tgz`: all 1789 SLURM logs of the final-validation jobs.

**Run inventory.** Job IDs, failures and resubmissions are listed in EXPERIMENT_COMPLETION_STATUS.md.
