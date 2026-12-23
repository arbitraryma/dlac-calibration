# Final statistical-inference audit

*Final validation, 10 December 2026.*

**Inputs.**
- Main aggregation: `fv_aggregate.py`, B = 2000, L = 7. Jobs 57622630 (confirmatory), 57624418 (N-HiTS held-out)
  and 57650853 (SSEN).
- Robustness analysis: `fv_inference.py`, job 57622631, B = 5000. Output `results/tables/fv_inference_robust.csv`,
  Table T15a.
- Phase-1 aggregation, for the original H1–H8 decisions.

**Rule followed throughout.** No preregistered decision rule, threshold or family was changed after results were
seen. Every sensitivity analysis below is reported *next to* the original decision, never in place of it.

## 1. Estimands

All contrasts are paired: same households, days, half-hours and windows; method A vs method B.

| Metric | Estimand | Unit | Direction |
|---|---|---|---|
| IS ratio | mean IS(A) / mean IS(B): a ratio of means pooled over household-half-hours, test days and windows | ratio | < 1 favours A |
| ΔRMSCE | RMSCE(A) − RMSCE(B), where RMSCE = root mean square over households of (household realised coverage − nominal) | pp | < 0 favours A |
| ΔSCE_max | max over forecast-time disagreement deciles of \|coverage − nominal\|, A minus B | pp | < 0 favours A |
| Coverage | marginal realised coverage of A | % | guardrail ±1 pp |
| Decision loss | mean c_u(y − a)₊ + (a − y)₊ in kWh | kWh, ratio and difference | < 0 / < 1 favours M12 |

**Ratio vs difference.**
- The IS is reported as a ratio because its scale differs by backbone and dataset (standardised units).
- RMSCE and SCE are reported as differences because they are already in coverage units.
- The decision study reports both the kWh difference and the ratio.

**Scale.** IS values are in standardised units. They are comparable within a backbone, not across backbones. The
decision loss is in kWh per household-half-hour (SSEN: per meter).

## 2. Resampling scheme

**Main analysis: paired moving-block bootstrap over test days**
- L = 7 days, B = 2000 (SSEN preliminary: B = 1000, superseded).
- Each block is resampled jointly for all households and both methods. This preserves:
  - temporal dependence within a week;
  - the weekly cycle;
  - cross-household dependence on the same day (common weather and calendar shocks);
  - the pairing of the two methods.
- Windows are independent strata. Each is resampled separately and the results are then pooled.

**Robustness analysis (B = 5000), four schemes**
- Block lengths L = 3, 7 and 14.
- A two-way bootstrap: households resampled with replacement (cluster) × day blocks with L = 7. This adds
  household-sampling uncertainty, i.e. generalisation to other households from the same population.

**Dependence between windows.**
- Training periods of consecutive windows overlap (FINAL_DATA_LEAKAGE_AUDIT.md, L3). Treating windows as independent
  strata ignores that overlap.
- The overlap makes the CIs somewhat too narrow.
- Conclusions are therefore also stated as counts of backbone-groups. A claim needs a majority of backbones in each
  dataset, not one small pooled CI.

## 3. Confidence-interval type

**Basic vs percentile.**
- Decisions use the basic (reverse-percentile) interval [2θ̂ − q₉₇.₅, 2θ̂ − q₂.₅]. This is the phase-1 deviation 2,
  recorded in RUN_STATUS.md.
- It corrects for the bootstrap bias of nonlinear statistics.
- The percentile interval [q₂.₅, q₉₇.₅] is reported alongside it.

**Intervals that exclude their own estimate.**
- A basic CI can exclude the point estimate when the bootstrap distribution is strongly biased: θ̂ then lies outside
  [2θ̂ − q₉₇.₅, 2θ̂ − q₂.₅].
- Share of basic CIs that contain the estimate (T15a, column basic_CI_contains_estimate):

| Metric | Share containing the estimate |
|---|---|
| IS, at L = 3, L = 7 and two-way | 100 % in every contrast |
| IS, at L = 14 | 83–95 % |
| RMSCE | 17–100 % (M12 vs M03: 35–78 %) |

**Why RMSCE is biased under resampling.**
- RMSCE is a root mean square of household coverage errors.
- Resampling days adds sampling noise to every household's realised coverage, which inflates the bootstrap RMSCE.
- The inflation differs between methods: it is larger for methods with smaller true RMSCE.
- The bootstrap distribution of ΔRMSCE is therefore shifted.

**Size of the bias.**
- ΔRMSCE: the median absolute bias per contrast and scheme is 0.02–0.40 pp; the largest single group is 0.81 pp.
- IS ratio: the median absolute bias is at most 0.09 %.

**Consequence for decisions (M12 vs M03, 60 dataset × backbone × level groups):**

| Metric | Basic CI excludes 0 (L3 / L7 / L14 / two-way) | Percentile CI excludes 0 (L3 / L7 / L14 / two-way) |
|---|---|---|
| IS | 59 / 59 / 59 / 58 | 59 / 59 / 59 / 58 |
| RMSCE | 35 / 28 / 36 / 21 | 54 / 54 / 57 / 50 |

- **IS conclusions are robust** to block length, the two-way scheme and the interval type.
- **RMSCE conclusions are interval-type sensitive.**
  - The basic interval is the conservative choice here.
  - M12's RMSCE advantage over M03 is median −0.32 pp, below the −0.5 pp threshold in most groups.
  - It is therefore reported as small and, under the household-cluster bootstrap, often not distinguishable from 0.
- **Effect on the preregistered decisions.** The "met" decisions for M12 vs M03 rest on IS and SCE, not on RMSCE.
  The RMSCE sensitivity leaves them unchanged.

## 4. p-values

**Definition.** Two-sided bootstrap p-value, p = max(1/B, mean(|θ* − θ̂| ≥ |θ̂|)) in `fv_aggregate.py` and
`fv_decision_agg.py`.

**Floor.** The Monte-Carlo floor is 1/B: 5·10⁻⁴ at B = 2000 and 2·10⁻⁴ at B = 5000.
- A p-value at the floor is reported as "p ≤ 1/B", never as 0.
- In T15a, the column p_at_floor counts such comparisons.

**What a floor p-value means.** It says only that none of the B resamples was as extreme as the estimate. It does
not give the actual tail probability.

## 5. Multiplicity

**Main aggregation.**
- Holm–Bonferroni within (dataset, backbone, level, source, metric) across *all* contrasts in the table, i.e. around
  20 contrasts per family.
- This is more conservative than the preregistered families, which hold the primary contrasts only.

**SSEN.**
- The external protocol (§5) defines the E1/E2 family as 5 tests per backbone.
- Results are identical under the protocol family and under the wider aggregator family (T13a, column
  met_wide_holm).

**Counts are not corrected across backbones.** A conclusion such as "16/16 backbone-groups" is a count, not a
single test. It is reported descriptively, with the per-group CIs.

**Decision study.** No multiplicity correction is applied. Its results are reported as CIs and counts, not as
hypothesis decisions.

## 6. Temporal and cross-household dependence

**Temporal.**
- Coverage errors are autocorrelated within a day and across days. Layer B deliberately induces such
  autocorrelation.
- Block lengths of 3–14 days span the dependence range. IS conclusions do not change across them.

**Cross-household.**
- Households share weather and calendar shocks.
- The day-block bootstrap resamples whole days for all households together, so this dependence is kept.
- Treating household-half-hours as independent would greatly overstate precision. No such analysis is used.

**Household sampling.**
- The main CI is conditional on the sampled households.
- The two-way bootstrap widens the RMSCE CIs. M12 vs M03 drops from 28 to 21 groups with a basic CI excluding 0.
  The IS CIs barely change (59 → 58).

## 7. RMSCE: why it cannot be used alone

**The noise floor.**
- RMSCE measures the spread of household realised coverage around the nominal level.
- Even a perfectly calibrated oracle has sampling RMSCE > 0. With 28 test days × 48 half-hours = 1344 Bernoulli
  outcomes per household at 90 %, the independent-sampling floor is √(0.09/1344) ≈ 0.82 pp. Dependence raises it.

**Layer B steers realised coverage.**
- Layer B updates on each household's realised misses.
- By its deterministic identity (FINAL_METHODS.md, "Long-run coverage"), it forces each household's realised
  miscoverage towards α/2 on the realised path.
- It can therefore push RMSCE *below* the oracle's sampling floor.

**Simulation evidence (Table 11, N = 200, 100 replications):**

| Setting | Method | RMSCE | Oracle-q RMSCE |
|---|---|---|---|
| S2 | global + B | 0.50 pp | 0.81 pp |
| S3 | global + B | 0.40 pp | 0.82 pp |
| S4 | global + B | 0.37 pp | 0.82 pp |
| S5 | loc-PP + B | 0.35 pp | 0.81 pp |

**Interpretation.**
- RMSCE below the floor is feedback control on the realised path. It is not better calibration of the predictive
  distribution.
- The corresponding IS gains are small: S3 global+B 4.489 vs oracle 4.463.

**Consequences.**
- RMSCE is never used alone. Every claim is paired with IS (efficiency) and SCE_max (calibration across forecast-time
  states).
- For M12, the claim rests on IS and SCE. The small RMSCE advantage over M03 is secondary.
- Layer B's benefit is described as *regulation of long-run household coverage*, not as conditional calibration.

## 8. Deviations and unverified items

| ID | Deviation | Effect |
|---|---|---|
| Phase 1, deviation 2 | Basic instead of percentile CIs for decisions | All phase-1 classifications are identical under both types and under block lengths 3/7/14 (phase 1). Final-validation RMSCE sensitivity is in §3. |
| FV-D3 | The H9 (cold start) operationalisation was fixed after the descriptive cold-start table had been seen: primary contrast M14 vs M03, horizons 7 and 28 days, D ∈ {0, 1, 3, 7, 14, 28} | H9 is reported as secondary. Its classification ("not supported for C2N; partially supported for AV-P6 at h = 7") must be read as post hoc. |
| AgACI grid | Own 8-value γ grid {0.0005, …, 0.1}, with Bernstein online aggregation per household and tail. Not the authors' code; the original grid was not verified. | Labelled an approximation. M12's IS advantage over AgACI (median 0.932) is about the same as over ACI (0.932), so the conclusion does not hinge on the exact grid. |
| Other baselines | Conformal PID, the scorecaster and conditional conformal are re-implementations (FINAL_METHODS.md, Comparators) | Labelled approximations |
| SSEN C2N 0.9 in T15a | The robustness run started before SSEN window 0 of C2N had finished, so it used 4 of 5 windows | That group only. The main SSEN aggregation (57650853) uses 5/5. |
| Main-table B | The `fv_inference.py` docstring says "main analysis B = 1000"; the final main aggregation used B = 2000 | Documentation only |

**Unchanged.**
- Thresholds: RMSCE −0.5 pp, SCE_max −1 pp, IS ≤ 0.99.
- Guardrails: IS upper bound < 1.01; coverage within ±1 pp.
- H1–H8 classifications from phase 1.
- The E1–E6 rules of the external protocol.

## 9. Overall assessment

| Conclusion | Robust to block length | Robust to the two-way bootstrap | Robust to CI type | Status |
|---|---|---|---|---|
| M12 has a lower IS than M03, M01, ACI, AgACI and PID (Track I) | yes | yes | yes | **Robust** |
| M12 has a lower SCE_max than M03 / M01 | not re-tested (L = 7 only) | not re-tested | not re-tested | **Robust in the main analysis**; large effect (median −5 pp) relative to the bias seen for RMSCE |
| M12 has a lower RMSCE than M03 | partly | no (21/60) | no | **Small; not a headline claim** |
| M14 vs M12 (pooling) | – | – | – | Not supported in any analysis |
| C2N M12 vs M03 | – | – | – | Not met in any analysis |

**What a reader may conclude.**
- M12 improves *efficiency* (IS) and *calibration across forecast-time states* (SCE) relative to global and online
  conformal baselines, on point-forecast backbones.
- These conclusions survive every robustness check applied here.
- No conditional-coverage guarantee is claimed.
