# Statistical-inference audit (full London)

*12 December 2026. Scripts: `final_validation/scripts/fv_aggregate.py`, `fv_inference.py`, `fv_decision_agg.py`
(unchanged), `full_london_validation/scripts/flv_point_extra.py` (point comparisons). Tables T09–T11, T16, T21.*

## 1. Estimands (unchanged from the 200-household study)
- Pooled over the 6 confirmatory windows per backbone and level: coverage, household RMSCE (RMS over household-windows
  of test coverage − nominal), SCE_max (largest |coverage − nominal| over forecast-time disagreement deciles),
  interval (Winkler) score IS, width, lower/upper miss, decision loss.
- Contrasts: differences (RMSCE, SCE_max, coverage) and ratios (IS) of method A vs method B on identical forecasts.
- Point accuracy: mean household nMSE; ratio of two forecasts as a geometric mean of window ratios.

## 2. Resampling
- Main: paired moving-block bootstrap over the 28 test days, L = 7, no wrap, B = 2000 (200-household study:
  B = 1000), blocks shared by all households and methods of a window; windows resampled independently; RMSCE and
  SCE_max recomputed inside every resample.
- Sensitivity (`fv_inference.py`, B = 5000): L = 3 and L = 14; two-way bootstrap (households resampled with
  replacement within each window × day blocks L = 7).
- Point comparisons: the same day-block scheme (L = 7, B = 2000, seed 20261211) on per-day household squared errors.
- Decision loss: day blocks L = 7, B = 2000 (seed 20261211).

## 3. Intervals and p-values
- Basic 95 % CIs drive the frozen rule; percentile CIs are reported. p-values are centred bootstrap p-values floored
  at 1/B (2000 → 5e-4; 5000 → 2e-4) and reported as "≤ floor", never as 0. With ≈ 4,000 households many IS
  contrasts sit at the floor (T16 `p_at_floor`).

## 4. Multiplicity
- Holm within dataset group × backbone × level × metric across the 35-comparison list of `fv_aggregate.COMPARE`
  (35 tests per family when all comparators exist; fewer for backbones without lag or native arms). Identical to the
  200-household study. Point comparisons: Holm over the main list (1)–(10) (9 tests in Config A; 16 in Config B, which adds the N-HiTS pools P2, P7).

## 5. Robustness results (T16)
- **IS:** for M12 vs M03 the basic CI excludes 1 on 17/18 backbone-levels for L = 3, 7 and 14 and on 15/18 for the
  two-way scheme; M12 vs M01 17/17/17/16; M12 vs AgACI 17/17/17/16. The cells that change are those with ratios
  within 0.3 % of 1 (C2N). Basic CIs contain the IS point estimate in 18/18 for L = 3, 7 and two-way, 17/18 for L = 14.
- **RMSCE:** bootstrap bias is non-negligible relative to the small differences: the basic CI contains the RMSCE point
  estimate in 0–17 of 18 cells depending on contrast and scheme (M12 vs M03, L = 7: 2/18). This is the same
  phenomenon as in the 200-household audit (§7 there): RMSCE is a non-linear functional of resampled day counts, the
  resampled distribution is shifted, and basic intervals (2·est − quantiles) can then lie entirely on one side of
  the estimate. Conclusions that rest only on RMSCE (e.g. M09 vs M01 RMSCE harm on 7/7) are therefore reported with
  the point estimates (worse on 6/7) and treated as directional.
- **Temporal / cross-household dependence:** the day-block scheme keeps every household's day together, so
  cross-household correlation within a day is preserved; the two-way scheme additionally adds household-sampling
  variance. CIs at full N are only modestly narrower than at N = 200 because date-level variation dominates; more
  households do not remove it, and half-hours are never treated as independent.
- **Overlapping windows:** consecutive windows are 30 days apart and share training data, not test days; they are
  resampled independently (as in the 200 study). Full London and the 200-household results share households and
  windows and are not independent replications.

## 6. Decision-rule application
- `met` = RMSCE ≤ −0.5 pp, or SCE_max ≤ −1 pp, or IS ratio ≤ 0.99, each with Holm p < 0.05 and basic CI excluding 0
  (or 1); guardrails: IS ratio upper CI < 1.01 and treated coverage within ±1 pp. Harm = basic CI entirely on the
  wrong side. Nothing re-tuned. T21 classifies each family (SUPPORTED / MOSTLY / MIXED / NOT SUPPORTED); the
  classification labels are descriptive summaries added for this report.

## 6b. Cold start
T14c uses the 200-household cold-start inference unchanged (target-household cluster bootstrap within cells,
B = 2000, days not resampled; operationalisation FV-D3 of the 200-household audit). With 7,131 targets the RMSCE CIs
are narrow, so small C2N harms (+0.1 pp) become significant; the IS guardrail CIs for AV-P6 are wide because one
household dominates the Winkler score.

## 7. Deviations and unverified items
- Restricted re-scoring on the original 200 (T20) has no SCE_max (stratum arrays are household-aggregated); the rule
  is applied with RMSCE and IS only there.
- Separation of the calibration-population effect used Config A nested runs (protocol §10 said Config B); the
  Config B restricted results agree.
- F05 diagnostic exclusion (T20b) is post hoc and descriptive; primary results include every household-window.
- The household-quantile and win-rate figures for point accuracy are descriptive (no inference).

## 8. Overall assessment
The inference is adequate for the IS- and SCE-based conclusions, which are robust to block length and to household
resampling. RMSCE differences are small at full scale and their basic CIs are biased; they support direction, not
precise magnitude. The very small p-values at full N reflect many households, not stronger evidence across dates;
practical thresholds (IS ≤ 0.99, RMSCE ≤ −0.5 pp, SCE ≤ −1 pp) remain the decision criterion.
