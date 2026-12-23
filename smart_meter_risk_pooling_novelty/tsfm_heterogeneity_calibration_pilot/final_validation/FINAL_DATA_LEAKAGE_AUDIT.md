# Final data-leakage audit

*Final validation, 10 December 2026.*

**Scope.** Every quantity that enters a test-day interval for M12 and its comparators. For each one the audit asks:

* Is it available at the forecast origin (midnight before the target day)?
* If not, does the deviation matter for the conclusions?

**Original results are not overwritten.** Where a sensitivity rerun was needed, it was written to a separate
directory (`final_validation/results/leak/`).

## Summary

| # | Item | Status | Effect on conclusions |
|---|---|---|---|
| L1 | Realised temperature in the stage-1 Ridge / LightGBM features | **Oracle input** (inherited) | None for Track I conclusions; one Track II contrast changes (see L1) |
| L2 | Chronology of forecasts, calibration and evaluation | Clean | – |
| L3 | Rolling-window overlap | Training periods overlap; test periods do not | Windows are not fully independent replicates (inference caveat) |
| L4 | Disagreement d | Built from forecasts only | – |
| L5 | Scale model, state normalisation, risk-period thresholds | Days 1–27 only (pre-test) | – |
| L6 | Trailing scale on calendar days 0–1 | Uses day-1 outcome for day 0 | Calibration history only; no test-day effect |
| L7 | Layer B feedback timing | One-day lag; lag-2 sensitivity run | IS +0.1–0.3 % under lag 2; Track I conclusions hold |
| L8 | Hyperparameter selection | Tuning days 14–27 only | – |
| L9 | Cold-start masking | Bug found and fixed in phase 1; rerun | Buggy outputs quarantined, not used |
| L10 | Target alignment | Verified | – |
| L11 | SSEN feeder selection (Amendment A1) | Data-property selection over days 0–297 | Mild availability look-ahead; no outcome or forecast used |
| L12 | Foundation-model pretraining overlap | London in pretraining corpora; Ausgrid undocumented; SSEN after both checkpoints | London is not a zero-shot test |

## L1. Realised temperature in stage 1 (oracle input)

**The issue.**
- The stage-1 Ridge (F01) and LightGBM (F03, F05) features in `ibex_run/common.py` use the realised temperature at
  the target half-hour, in both London and Ausgrid.
- For a day-ahead forecast issued at midnight this is an oracle input: a real system would use a temperature
  forecast.
- The phase-1 audit recorded it as inherited. It was not corrected there.

**What it reaches.** The temperature enters:
- the Track I backbones F01, F03 and F05;
- the AdaptV combinations (F08 and AV-P*), because they combine these candidates;
- the disagreement d, because d is the SD of 7 pool forecasts that include them;
- through d, Layer A for every backbone, including the FM backbones (F07a, C2N, TFN).

The FMs themselves use load history only.

**Sensitivity analysis.**
- Script: `final_validation/scripts/leak_prepare.py` (jobs 57609782–57609785).
- What changes: temperature is replaced by **persistence**, i.e. the temperature at the same half-hour 24 h
  earlier. This is fully observed at the origin.
- Correlation between realised and persistence temperature: London 0.913, Ausgrid 0.848.
- Everything downstream was recomputed: stage-1 refits, pools, d, and the full calibration for 5 backbones
  (F01, F03, F05, F07a, C2N) × 2 datasets × 6 windows at 90 %, with B = 2000.
- Output: `results/tables/fv_leak_vs_main.csv`, Table T15b.

**Stage-1 test MSE, persistence vs oracle** (`results/tables/fv_leak_stage1_mse.csv`, 120 candidate-windows):

| Dataset | Family | Median change | Range |
|---|---|---|---|
| London | Ridge | −0.02 % | −0.8 to +0.4 % |
| London | LightGBM | +0.04 % | −0.2 to +0.8 % |
| Ausgrid | Ridge | +0.5 % | −0.6 to +7.7 % |
| Ausgrid | LightGBM | +2.7 % | −0.3 to +9.2 % |

The oracle advantage is therefore negligible in London and modest in Ausgrid.

**Calibration conclusions.** 156 contrasts were rerun.

*M12 vs M03, 90 %*
- The decision (met / not met) is identical for all 10 backbone-datasets.
- The largest change is Ausgrid F07a: IS ratio 0.873 → 0.880.
- Ausgrid C2N is not met in either run: 0.991 → 0.997.

*Decision changes (6 of 156)*
- Ausgrid C2N, M12 vs AgACI, CC and CC+B: met → not met. The C2N advantage over these baselines in Ausgrid depended
  on the oracle-informed d.
- Ausgrid F03: M12 vs CQR (M07) and M03 vs M01, met → not met.
- Ausgrid F01: M03 vs M01, not met → met.

The Layer-B-only contrasts (M03 vs M01) sit close to their thresholds in Ausgrid. That explains why two of them flip
in opposite directions.

**Conclusion.**
- No Track I conclusion about M12 depends on the oracle temperature.
- The C2N Ausgrid M12-vs-AgACI result is reported as not robust to it.
- SSEN uses no temperature at all (§1 of the external protocol), so the external validation is free of this issue.
- The main tables still report the original runs, with the oracle input disclosed.

## L2. Chronology

**Stage-1 candidates.** They are fitted on the 84 training days. Validation days (calendar 0–27) and test days
(28–55) come after the training period.

**FM forecasts.** Each FM forecast for day j uses context strictly before midnight of day j. This is asserted in
`fm_infer.py` and in `infer_fm_ext.py` for SSEN.

**N-HiTS.** Trained on the training period only (`fit_nhits_fv.py`), with 3 seeds.

**Calibration.** A calibration quantity for day k uses outcomes of days < k only:
- **Conformal score window:** days [k − W, k).
- **Leave-one-household-out:** excludes the target household's own scores from its own quantile (M01, M09, M12).
- **Layer B:** updated after day k's outcomes are observed (L7).
- **ACI, AgACI, PID and the scorecaster:** online and causal by construction.
  - `hcal/online.py: aci, pid_pi` and `fvlib.py: agaci, pid_sc` update their state after each day's outcomes.
  - The AgACI docstring states that the day-j weights use days < j only.

**AdaptV combination weights.** They use past losses only. The phase-1 rebuild matched the stored losses within
3·10⁻⁷ relative.

## L3. Rolling-window overlap

**Layout.** Test start td = 120 + 30k (London, Ausgrid) and td = 119 + 30k (SSEN). Each window has 84 training,
28 validation and 28 test days.

**Overlap.**
- Test periods are 30 days apart and 28 days long, so they never overlap.
- The test days of window k do lie inside the training or validation days of windows k+1 … k+4.
- This is not leakage, because each window is forecast and calibrated independently.
- It does mean that windows share data and are not independent replicates.

**How inference handles it.**
- The bootstrap resamples day blocks within each window and treats windows as independent strata.
- Positive dependence between windows makes the pooled CIs somewhat too narrow. This is discussed in
  FINAL_STATISTICAL_INFERENCE_AUDIT.md §6.
- Conclusions are also reported as counts of backbone-groups, which do not depend on this assumption.

## L4. Disagreement d

**Definition.** d is the standard deviation of the 7 P6 pool point forecasts for the same target. It uses forecasts
only, never outcomes.

**Availability.** It is available at the origin, because all 7 forecasts are issued at the origin.

**Caveat.** The pool contains the stage-1 candidates, so d inherits the L1 oracle input in London and Ausgrid.

## L5. Scale model, state normalisation, strata

**`fit_scale`.**
- Pooled OLS on log |e| over days 8–27. Days 14–27 are also the tuning days.
- These days precede the test period.
- The scale model is held fixed on test days.

**States.**
- Each state component is mapped to N(0, 1) by its pooled empirical CDF over days 1–27.
- Cluster centroids are also fitted on days 1–27.

**Risk-period strata (T14d).**
- Disagreement, forecast level, forecast ramp and historical volatility deciles: thresholds from days 1–27 and
  forecast-time quantities only.
- The *realised-demand* stratum is labelled "descriptive only". It conditions on the outcome, so it cannot be used
  to claim performance in high-demand periods.

## L6. Trailing scale on days 0–1

**The issue.** `trailing_hist` copies the day-2 historical scale to calendar days 0 and 1. The day-2 scale averages
day 1's errors, so day 0's score uses one day of future information.

**Why it does not matter.**
- Days 0–1 are calibration history only. They are not interval days (K0 = 8) and not tuning or test days.
- Their scores can enter the conformal window of later days. Every outcome involved precedes every test day.
- No test-day interval uses an outcome from its own day or later.

**Decision.** Disclosed; not corrected.

## L7. Layer B feedback timing

**Main protocol.** Day j's outcomes update day j+1's offsets: a one-day delay at the midnight origin. This assumes
that the previous day's meter reads are available by midnight. Many AMI systems deliver data with a longer delay.

**Lag-2 sensitivity.**
- Jobs 57609799: 48 tasks over 8 confirmatory backbone-groups, 90 %.
- Day j+1 is updated with day j−1's outcomes. η is reselected under lag 2 in the "lag2sel" variant.

**Results** (Table T09):

| Contrast | IS ratio median | Range |
|---|---|---|
| M12-lag2 vs M12-lag1 | 1.001 | 1.000–1.003 |
| M03-lag2 vs M03-lag1 | 1.002 | 1.000–1.003 |
| M12-lag2 vs M03-lag2 | 0.952 (met 6/8) | – |

- The two lag-2 vs lag-1 differences are flagged as "harm" because their CIs exclude 1. They are 0.1–0.3 % in size.
- M12-lag2 vs M03-lag2 is met in 6/8, the same pattern as under lag 1.
- **Exception:** C2N Ausgrid M04 loses 6.7 % IS under lag 2. Native-quantile Layer B relies more heavily on fresh
  feedback.

**Conclusion.** A realistic extra day of delay costs little for M12. It is reported as a deployment condition.

## L8. Hyperparameter selection

**Rule.** All grids (W, τ, λ, η, kernel and ESS options, baseline grids) are selected per cell, level and backbone.
The rule is the lowest tuning-day IS among options with tuning coverage within ±1 pp.

**Data used.** Tuning days 14–27 only. No test day enters selection.

**SSEN.** The grids and the selection rule are frozen at the external-protocol commit.

## L9. Cold-start masking

**The bug (phase 1, job 57601006).** Masked target errors were written back into the shared task object, so the masks
accumulated across D.

**The fix.**
- Unmasked errors are now kept separately.
- NaN target scales fall back to the donor median.

**Handling.**
- The run was redone (57601192), and the final-validation cold runs (57604082) use the fixed code.
- The buggy outputs are kept in `results/cold_buggy/` and are not used.

**Masking check.** A target household's outcomes are hidden from every component, including Layer B, the
leave-one-out score pool and the scale model, until its own-feedback start day.

## L10. Target alignment

**FM targets.** FM realised targets match the data within 2·10⁻⁶ in all confirmatory cells. The phase-1 loader
asserts ids and scales against the candidate caches in every cell.

**SSEN.**
- `ssen_extract.py` builds the per-meter kWh target as per-meter Wh / 1000 and asserts that it is finite.
- FM and stage-1 targets come from the same array.

**N-HiTS.** Targets are read from the same candidate-cache arrays.

## L11. SSEN feeder selection (Amendment A1)

**What the selection uses.** Data properties evaluated over days 0–297, excluding the three outage days:
- missingness;
- longest gap;
- device count ≥ 10;
- value range;
- runs of zeros.

**Look-ahead.** These days include the test periods, so the eligibility filter conditions on future availability
and data quality.

**What it does not use.** It uses no forecast and no forecast error.

**Possible bias.** The bias this could induce is towards well-behaved feeders. It would affect all methods alike
and cannot favour one calibrator.

**Target normalisation.**
- The per-meter target divides by the concurrent active-device count. This defines the target and is not a
  forecast input.
- Forecasters see lagged per-meter values only.

**Timing.** Amendment A1 was committed before any external forecast was produced.

## L12. Foundation-model pretraining overlap

| Dataset | Chronos-2 (amazon/chronos-2 @29ec376) | TimesFM-2.5 (google/timesfm-2.5-200m-pytorch @1d95242) | Interpretation |
|---|---|---|---|
| London (Low Carbon London, 2013) | In the documented pretraining corpus | In the documented pretraining corpus | **Not a zero-shot test.** The FM backbones may have seen these households' series. |
| Ausgrid (2012–13) | No documented overlap | No documented overlap | Absence of documentation is not proof of absence |
| SSEN LV feeders (2025-11-01 to 2026-08-31) | Weights last changed 2025-10-30 | Weights last refreshed 2025-10-01 | **Every observation is after both checkpoints.** No exact-series contamination is possible. Structural similarity (UK load shapes) is not ruled out. |

**Implication for London.** London results for F07a, F07m, C2N and TFN may overstate FM point accuracy. They are
nonetheless calibration results: M12 is fitted on top of whatever the FM produces.

**Robustness of the M12 conclusion.**
- The M12-vs-M03 conclusion holds in Ausgrid and in SSEN.
- The magnitude is smaller in SSEN: median IS ratio 0.966, against 0.939 in the confirmatory sets.
- So the conclusion does not depend on pretraining overlap.

## Items checked and found clean (no action)

**Forecast-time-only information.**
- No method uses the realised outcome of a test day before that day's interval is issued.
- Missing outcomes (SSEN fill, London live mask) never update Layer B: m := α/2.

**Bootstrap.** Bootstrap resampling is applied to evaluation losses only. It never feeds back into calibration.
