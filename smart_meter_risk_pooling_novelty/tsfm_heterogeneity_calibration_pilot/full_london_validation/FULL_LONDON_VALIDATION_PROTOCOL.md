# Full-London validation of M12: frozen protocol

**Status.** Written and committed on 10 December 2026, **before any full-London calibration, AdaptV or FM result
of this study exists or has been inspected.**
- Repository state at freezing: commit `88795d6` (final validation of the 200-household study).
- FM inference for the missing full-population windows may be *submitted* in parallel with this commit. Its outputs
  are frozen-model forecasts; they are not inspected (beyond alignment and finiteness checks) before this file is
  committed.
- Any later change is a deviation. Deviations are listed in `EXPERIMENT_COMPLETION_STATUS.md` with date and reason.
  A change to anything frozen here needs the user's approval first.

**What this study is.**
- It is a **scale-up replication** of the existing London experiments, from about 200 to all eligible households
  per window.
- It is **not** independent external validation. London households, windows and outcomes were used to develop the
  method (the 200-household subset is part of the full population), and London Smart Meters is in both FMs'
  pretraining corpora. SSEN remains the independent validation; Ausgrid and SSEN results are preserved and only
  quoted.
- No new method is developed. M12 and every comparator are run with the code of commit `88795d6`, unchanged.

## 1. Research questions
- RQ1: does M12 keep its advantage over M03 and M01 from ~200 to ~3,960 households?
- RQ2: are Layer A and Layer B still complementary?
- RQ3: does calibration still improve Chronos-2 and TimesFM-2.5 point-based (Track I) and native (Track II)
  intervals?
- RQ4: is M12 competitive with ACI, AgACI, Conformal PID, PID-SC, CQR, conditional conformal (CC, CC+B) and
  level-only localisation (A1, A1+B)?
- RQ5: do FMs in AdaptV improve full-London point forecasts, and does AdaptV beat the strongest single FM?
- RQ6: how do runtime, memory and calibration change with N?
- RQ7: was the original 200-household subset representative?

## 2. Population and windows
**Eligible households.**
- Per window, all households in the stage-1 candidate file `ibex_run/results/candidates/london_w<k>.npz`. These are
  the households that pass `common.live_mask`: SD > 10⁻³ kWh in each of the training, validation and test periods.
- Counts (from the cache, not forced): w0 3,965; w1 3,963; w3 3,959; w4 3,957; w5 3,963; w7 3,961 (dev: w2 3,962;
  w6 3,963).
- **This rule uses future data availability.** A household that is constant in the test period is excluded. This is
  the original rule and is kept; the share it excludes is reported in T01.
- No other exclusion. The original 200-household subset of window k is `results/households/london_w<k>.csv` (the FM
  pilot's stratified sample, restricted to live households); it is a subset of the full population of every window.

**Windows.**
- Confirmatory: w0, w1, w3, w4, w5, w7 (test day td = 120 + 30k).
- Development: w2, w6. Used only for implementation, timing and smoke checks; never in a confirmatory summary.

**Chronology (verified against `hcal/engine.py` and `run_cell.py`).**
- 84 training days, then 56 forecast days (calendar days 0–55): validation 0–27, test 28–55.
- Day-ahead, issued at midnight, 48 half-hours per day, 8 slots of 3 h.
- Interval days 8–55 (K0 = 8). Calibration for day k uses pairs of days < k only.
- Tuning days 14–27 (interval days 6–19); evaluation on test days 28–55 (interval days 20–47).
- Standardisation: per household, training-window mean and SD (+10⁻⁶), as in the existing caches.

## 3. Temperature configurations
- **Config A (PRIMARY): persistence temperature.** Ridge and LightGBM candidates use the temperature at the same
  half-hour 24 h earlier, which is known at the forecast origin. Caches: the full-population refits of the completed
  leakage audit, `results/leak/candidates/london_w<k>.npz` (6 confirmatory windows only). Everything downstream is
  recomputed under A: AdaptV pools P0 and P6, the disagreement state d, scales, states and calibration.
- **Config B (ORACLE SENSITIVITY): realised temperature**, as in the original stage-1 caches. Labelled "oracle"
  everywhere. Config B is the configuration of the original 200-household study and is therefore the one used for
  the 200-vs-full comparison (RQ7).
- **Not affected by temperature:** frozen FM forecasts (Chronos-2, TimesFM-2.5) and AdaptV-P3 (FM-only).
  Native-interval backbones (C2N, TFN) still change between A and B through the disagreement state d.
- **Known residual oracle inputs, labelled and not fixed:**
  - The LightGBM quantile base of CQR on Track I (`results/moe_followup/cqr`) uses realised temperature. Under A,
    M07 on Track I therefore keeps an oracle base. This favours the comparator.
  - N-HiTS (F06, AV-P2, AV-P7) was trained with realised temperature; the N-HiTS block is run under Config B only.

## 4. Backbones
| ID | Backbone | Track | Config A | Config B |
|---|---|---|---|---|
| F01 | Ridge Global | I | primary | yes |
| F03 | LightGBM Global | I | primary | yes |
| F05 | LightGBM Local | I | primary | yes |
| F02, F04 | Ridge Local, LightGBM K4 (original clustering) | pool members only (as in the original study) | | |
| F07a | Chronos-2 mean of quantile levels 0.05…0.95 ("quantile-average"; an approximation of the predictive mean, not an exact mean) | I | primary | yes |
| F07m | Chronos-2 median | I | secondary | – |
| F08 | TimesFM-2.5 mean head | I | primary | yes |
| C2N | Chronos-2 native quantiles | II | primary | yes |
| TFN | TimesFM-2.5 native deciles (0.1–0.9 = native 80 %; at 90 % it is an "80 % base for 90 % construction") | II | primary | yes |
| AV-P0 | AdaptV on P0 | I | primary | yes |
| AV-P6 | AdaptV on P6 | I | primary | yes |
| AV-P3 | AdaptV on P3 (FM only) | I | secondary | – |
| F06 | N-HiTS Global, seed 0 | I | – | secondary (Stage 4) |
| AV-P2, AV-P7 | AdaptV on P2 / P7 | I | – | secondary (Stage 4) |

- **Primary Track I set:** F01, F03, F05, F07a, F08, AV-P0, AV-P6 (the original seven). Primary Track II: C2N, TFN.
- FMs: same checkpoints and revisions (`fm_infer.REV`), same 84-day context, no fine-tuning, univariate, households
  independent. Full-population inference uses `fm_infer.py --hh all` unchanged, writing into this study's directory.
- Global/cluster/local stage-1 models were already fitted on all live households in the original pipeline; the
  200-household study used a subset of their outputs. **No global model is refitted.** Expanding to all households
  therefore changes only (i) the evaluation population, (ii) the calibration population and (iii) the AdaptV
  population (its cross-household shrinkage and risk normalisation). N-HiTS Global was also trained on all
  households; extending it needs only new predictions for the extra households (see §11).

## 5. AdaptV
- **Pools** (from `scripts/prepare_cells.py`, verified): P0 = {Ridge G, Ridge L, LGBM G, LGBM K4, LGBM L};
  P2 = P0 + N-HiTS {G, L-ft} (seed 0); P3 = {Chronos-2 median, TimesFM-2.5 mean}; P6 = P0 + P3; P7 = P2 + P3.
  Chronos-2 enters pools as its median (as in the original study).
- `rpool` run unchanged through `scripts/run_pool_task.py`: same V grid {3, 7, 14, 28}, families
  {ew, sap, slot_sap, shr_diag, tw|global|cur}, online aggregation, weights saved. AdaptV = `conformal.pointfc.adaptv`
  over the V-specific `tw|global|cur` residuals, exactly as `hcal.cell.adaptv_residuals`.
- Pools run on the full population per window: Config A: P0, P6; Config B: P0, P3, P6; P2, P7 in Stage 4 (B).
- **Point metrics:** per-household nMSE = test MSE / test variance; MSE, RMSE, MAE (standardised and kWh); household
  median and quartiles; win rates; per window and pooled.
- **Comparisons (paired, same households):** (1) AV-P0 vs best conventional single (validation-selected);
  (2) P2 vs P0; (3) P6 vs P0; (4) P7 vs P2; (5) P7 vs P6; (6) P3 vs each FM; (7) P6, P7 vs F07a; (8) P6, P7 vs F08;
  (9) P6, P7 vs the validation-selected best candidate of the pool; (10) P6, P7 vs the hindsight-best candidate
  (labelled oracle). Also equal weights (`ew`), static (`sap`) and online aggregation where `rpool` outputs them.
- **Pool size vs weighting:** gain of a larger pool under equal weights (EW-P6 vs EW-P0) vs the gain of AdaptV over
  EW within a pool.
- **Weights (explanatory only):** mean weight by family (statistical, ML, FM, DL), distribution over households,
  slot and window, concentration (Herfindahl), day-to-day variability, selected-V distribution.
- **Inference for points:** paired moving-block bootstrap over test days (L = 7, B = 2000), cells independent,
  statistic = ratio of mean household nMSE. Holm over the comparison list above within each configuration.

## 6. Calibration methods
- Every method of `run_cell.py` (`--set full` for 90 % and 80 %, `--set core` for 60 %) and `fv_cell.py` (with
  `--abl 1` on exactly the backbone × level tasks that had it in the original `tasks_fv_conf.txt`), with the original
  method × backbone × level scopes. The method dictionary (T04) is generated from these scripts' output keys.
- Core arms: M00, M01, M02, M03, M04, M09, M12, M14. Advanced: M05 (ACI), AgACI, M06 (PID), PID-SC, M07 (CQR), CC,
  CC+B, A1, A1+B, M16 (TQA-E). Pooling/shrinkage: PPfix, PPval, M10, M11, M13, M15, M15u, M15i, EBq. State and scale
  ablations: A1–A8, L-*, S-*, Q-*.
- Layer A and Layer B exactly as `FINAL_METHODS.md`. Grids: W ∈ {7, 14, 28}; τ ∈ {0.5, 1, 2}; λ ∈ {0.95, 1};
  η ∈ {0, 0.05, …, 10}; κ ∈ {3, 10, 30, 100}; K = 256 centroids on ≤ 20,000 state vectors; ESS floor 100; selection
  rule: lowest tuning IS among options with tuning coverage within ±1 pp, else closest coverage.
- **Note on K = 256 and the 20,000-point subsample:** these are fixed constants of the method, so at full N the
  centroids are fitted on a smaller fraction of the state vectors. This is the method as specified and is not changed.

## 7. Levels
- 90 % primary, 80 % secondary (all primary backbones, both configs).
- 60 % sensitivity under Config A on the original 60 % backbone set (C2N, TFN, F01, F03, F07a, F08, AV-P6).

## 8. Primary analysis and decision rules (unchanged from the final validation)
- **Primary family (RQ1):** M12 vs M03 and M12 vs M01, Config A, full population, pooled over the 6 confirmatory
  windows, per backbone and level, for the 7 primary Track I backbones (and Track II reported alongside).
- **Rule (`fv_aggregate.py`, unchanged):** "met" if RMSCE change ≤ −0.5 pp, or SCE_max change ≤ −1 pp, or IS ratio
  ≤ 0.99, each with Holm-adjusted p < 0.05 and the 95 % basic CI excluding 0 (or 1); guardrails: IS ratio upper CI
  < 1.01 and coverage of the treated method within ±1 pp of nominal. Harm is reported symmetrically.
- **Four-arm ablation (RQ2):** M09 vs M01, M03 vs M01, M12 vs M03, M12 vs M09, M12 vs M01, M14 vs M12, with the same
  rule. Expected pattern from the 200-household study (to be tested, not assumed): A improves state calibration and
  IS but can worsen household calibration; B repairs household calibration; both together balance.
- **Holm families:** as in `fv_aggregate.py` (within dataset group × backbone × level × metric, across the
  comparison list). The number of tests per family is reported.
- **Metrics:** coverage, lower/upper miscoverage, household RMSCE (RMS of household coverage − nominal), share of
  households within ±5 pp, SCE_max (largest |coverage − nominal| over forecast-time disagreement deciles), interval
  (Winkler) score, width, tail pinball, crossing and infinite-bound shares, cumulative RMSCE over the 28 test days.
- **Inference:** paired moving-block bootstrap over test days, L = 7, B = 2000, blocks shared by all households and
  methods of a cell, cells independent; RMSCE and SCE_max recomputed in every resample; basic CIs primary, percentile
  reported. Sensitivity: L = 3 and 14; two-way household × day bootstrap with B = 5000 (`fv_inference.py`).
  More households do not reduce date-level uncertainty; half-hours are not treated as independent.
- **Practical thresholds** are those above; nothing is re-tuned on full-London results.

## 9. Secondary analyses
- **Feature ablations (RQ5 of §13):** L-u, L-d, L-yu, L-yd, L-yud, L-nu, L-nud, L-yunu, L-yunud, A1, with and
  without B; S-fitd, S-fitnu; Q-*; the comparisons of `fv_aggregate.COMPARE`. Strata: disagreement, forecast level,
  volatility, forecast ramp, slot, weekend, native width (forecast-time) and realised level (descriptive only).
- **Pooling (RQ6 of §22):** M14 vs M12, M11 vs M09, M13 vs M03, PPval, M15, EBq.
- **Native FM (RQ3):** M00, M04, M07, M09, M12 on C2N and TFN at matched nominal levels only; TFN 90 % labelled as
  non-native base.
- **Feedback latency:** `fv_cell.py --lag 1` for C2N, F03, F07a, AV-P6 at 90 % (Config A).
- **Cold start:** `fv_cold.py` for C2N and AV-P6 at 90 %, original protocol (Config A). Lowest priority (§12).
- **Energy decisions:** `fv_decision_point.py` / `fv_decision_agg.py` unchanged: provisioning at τ = 0.80, 0.90,
  0.95 with the original asymmetric (scaled pinball) loss; strata defined at forecast time. No monetary claim.
- **Temperature (T17):** all primary backbones under A and B; same comparisons; effect of the config on each
  conclusion.

## 10. Scalability and representativeness
- **Nested subsets.** N ∈ {200 (exact original subset), 500, 1000, 2000, all}. Sets are nested: the original 200,
  then the other households in the order of one random permutation drawn with `numpy.random.default_rng(20261210)`
  over the sorted household ids of each window (seed fixed here).
- **Calibration scaling** (forecasts fixed: full-population caches and full-population AdaptV restricted to the
  subset): `run_cell.py --set core` + `fv_cell.py` for C2N, F07a, AV-P6, F03 at 90 %, Config A, 6 windows, every N.
- **End-to-end scaling:** measured FM, rpool and calibration costs per N on the development windows; stage-1 costs
  from the original logs.
- **Recorded per task:** wall and CPU time, peak RSS, cores, GPU time and memory (FM/N-HiTS), tuning vs fixed-
  hyperparameter time, Layer A vs Layer B time, per-day and per-household-day time, ESS, fallback rate, crossings,
  non-finite bounds, node type.
- **Representativeness (RQ7).** 200 subset vs full population per window: mean and SD of load, daily and weekly
  profile correlation, peak share, forecast error and residual scale per backbone, disagreement, missingness,
  K4 cluster shares. Five more random 200-household subsets (same seed stream) for M12 vs M03 on C2N and AV-P6 at
  90 %, if budget allows (Stage 5).
- **Separating effects.** (a) evaluation population: full-calibration results restricted to the original 200
  households vs all households; (b) calibration population: N = 200 subset calibrated alone vs the same 200 within
  the full calibration (Config B, same forecasts); (c) AdaptV population: AV backbones from 200-household pools
  (original caches) vs full-population pools, scored on the same 200. Global models are not retrained (§4), so a
  "retraining" effect is zero by construction and is reported as such. Overlapping households and windows are not
  independent replications.

## 11. Computational rules
- **Exactness.** Allowed optimisations (parallelism over (day, slot) units, caching of identical intermediate
  arrays, chunking) must leave the estimator unchanged. Before any full-London task, the optimised code must
  reproduce the stored 200-household outputs (`results/raw`, `results/fv`) on at least two cells: interval-score
  arrays and miss counts identical up to 1e-9 relative (floating-point summation order) and every selected
  hyperparameter, fallback share and Layer B identity identical. Any approximation would be a separate labelled
  variant; none is planned.
- **N-HiTS extension (Stage 4):** the frozen per-window G model is reused if it can predict without retraining;
  otherwise G is retrained with the original script on the same (full) training set and the 200-household overlap
  is checked against the cache; L-ft is fine-tuned per extra household with the original settings.
- **Missing forecasts / failed tasks:** a household with any non-finite forecast for a backbone is excluded from
  that backbone only and counted. A failed SLURM task is rerun unchanged (excluding faulty nodes if needed). A cell
  without results after two reruns is reported as missing; no pooled result is called final while a planned cell is
  missing.

## 12. Stages and priority (if compute is short, lower priorities are dropped in this order: 12 → 1)
| Priority | Stage | Content |
|---|---|---|
| 0 | 0 | Audit, this protocol, manifest and checksums |
| 0 | 1 | Equivalence of the optimised code on 200 households; profiling at N = 200, 500, 1000 (dev window w2) |
| 0 | 2 | FM inference (6 windows × 2 models), AdaptV pools (A: P0, P6; B: P0, P3, P6), singles caches, alignment checks |
| 1 | 3 | Config A, primary backbones, 90 % and 80 %: `run_cell.py --set full` + `fv_cell.py` (core four arms and all baselines) |
| 2 | 5 | Nested-N calibration scaling (Config A) |
| 3 | 4 | Config B, primary backbones, 90 % and 80 % (RQ7, T17) |
| 4 | 5 | Point accuracy and AdaptV comparisons, weights (A and B) |
| 5 | 5 | Decision study (A) |
| 6 | 4 | 60 % (A) |
| 7 | 4 | Latency (A) |
| 8 | 4 | F07m, AV-P3 (A) |
| 9 | 5 | Inference robustness (L = 3, 14; two-way B = 5000) |
| 10 | 4 | N-HiTS block (B): F06, AV-P2, AV-P7 |
| 11 | 5 | Extra random 200-household subsets |
| 12 | 4 | Cold start |

## 13. Reporting
- Tables T01–T22 and figures 1–15 as specified in the task, CSV + Markdown, real data only.
- Mixed and negative results are reported as they come out. Conclusions are compared with the 200-household study
  in three classes: strengthened, weakened, unchanged.
- The Applied Energy manuscript is not edited with provisional or incomplete numbers.

## Amendment 1 (11 December 2026, before any confirmatory full-London calibration result)
- **Clarification of §6 (scope).** The original study ran `run_cell.py --set full` only for AV-P6, C2N and TFN, and
  `--set core` for the other backbones; `fv_cell.py --abl 1` only for AV-P6, C2N, F03, F07a and TFN at 90 %. §6's
  "`--set full` for 90 % and 80 %" is corrected to these original scopes (the protocol's own rule: keep the original
  method × backbone × level scopes). Task lists: `scripts/make_tasks.py`.
- **Profiling run (Stage 1)** used development window w2 under config B at N = 200, 500, 1000 and all, with the
  nested lists of §10; only timings and memory were read.
- **Equivalence result (Stage 1, before this amendment):** 6/6 rerun tasks bitwise identical to the stored outputs;
  AdaptV full-panel outputs on w2/w6 identical to the FM pilot's (80 files). Details in
  `IMPLEMENTATION_EQUIVALENCE_AUDIT.md`.
