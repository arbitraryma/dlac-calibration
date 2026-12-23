# Final methods: the simplified framework M12 ("DDAC", provisional name) and its comparators

## Status of the method
**What M12 is.**
* M12 = global split-conformal calibration + **Layer A** (localised, leave-one-household-out weighted conformal
  quantiles) + **Layer B** (per-household, per-tail online correction).
* It was chosen *after* the confirmatory analysis of phase 1. It was **not** the preregistered primary method.
* The preregistered full method is M14 = M11 + B (M11 = Layer A with partial pooling towards the individual
  household distribution, ρ = κ/(n*+κ)). M14 is retained unchanged as the original method.
* Pooling (M10, M11, M13, M14), heterogeneity-aware shrinkage (M15) and EBq are ablations only.

**What these components are.** M12's components are those of the confirmatory study. The code is unchanged
(`hcal/engine.py`, `hcal/online.py`, `hcal/cell.py`, `scripts/run_cell.py`). This document describes what that code
does, with references to the lines responsible.

**Name.** "DDAC" is a working name only. It stands for disagreement-aware, doubly adaptive calibration: the
adaptivity is localisation across forecast states (Layer A) and over time (Layer B).

## Notation and protocol
**Indexing.**
- Households i = 1…N, forecast days k = 0…55, slots s = 1…8 of 3 h, half-hours h = 1…6 within a slot.
- Calendar days 0–27 are the stage-1 validation period and days 28–55 the test period.
- Interval days are k = 8…55 (K0 = 8). Tuning days are k = 14…27 and test days k = 28…55.

**Inputs.** Target y; base interval [ℓ⁰, u⁰]:
- Track I (point backbones): ℓ⁰ = u⁰ = ŷ.
- Track II (FM native quantiles): the native quantile pair.

**Scale and scores.**
- Historical scale hist_{i,k,s}: the mean |e| of household i in slot s over days [max(1, k−W), k).
  - It is floored at 5 % of the slot-day median over households and at 10⁻³.
  - Days 0–1 copy day 2 (`trailing_hist`). These two days appear only as early calibration history; see the leakage
    audit.
- Two one-sided scores per tail: R⁻ = (ℓ⁰ − y)/u and R⁺ = (y − u⁰)/u.
- Each tail is calibrated at p = 1 − α/2.
- Interval: [ℓ⁰ − u·q⁻, u⁰ + u·q⁺].

## Global split conformal (M01)
* **Calibration set** for day k, slot s: all scores of all households on days [max(1, k−W), k) in the same slot.
  - W ∈ {7, 14, 28} is selected once per cell on tuning days by the selection rule.
  - Selection rule: lowest tuning interval score among options with tuning coverage within ±1 pp of nominal,
    otherwise closest coverage.
* **Leave-one-household-out.** The target household's own scores are removed from the global distribution:
  F_G,−i(r) = Σ_{j∉i} w_j 1{R_j ≤ r} / (Σ_{j∉i} w_j + 1).
  - The "+1" is the test point's mass at +∞ (weighted split conformal, Tibshirani et al. 2019).
  - The quantile is the smallest knot g of a 1,000-knot score grid with F(g) ≥ p. The grid is built from validation
    days, with geometric extensions above and below. Scores are binned upward, so q is the exact quantile rounded up
    to the next knot.
* **Coverage guarantee.** For M01 with exchangeable scores within the window, marginal coverage of each one-sided
  bound is ≥ p up to grid rounding, which is conservative. The two-sided interval therefore has coverage
  ≥ 1 − α (union bound).
  - Exchangeability is violated by temporal dependence and drift. This guarantee is a reference point, not a claim
    about the test data.

## Layer A (M09): localised weighted conformal quantiles
**Steps.**
1. **Scale model** (`fit_scale`). The scale is fitted by pooled OLS on log|e| over days 8–27:
   log u = b₀ + b₁ log hist + b₂ log ν + b₃ log d₊ (FM-state backbones), or log u = b₀ + b₁ log hist + b₃ log d₊
   (other backbones). Here d₊ = d + median(d over days 1–27). The result is floored as above.
   - The fit uses validation days only. Days 14–27 are also the tuning days, so the scale model and the
     hyperparameter selection share data. No test days are used.
2. **States** z (`states`). Each component is mapped to N(0, 1) by its pooled empirical CDF over days 1–27:
   - **forecast level** ŷ: for Track II, the native median;
   - **disagreement** d: the SD of the 7 point forecasts of pool P6 (Ridge G/L, LightGBM G/K4/L, Chronos-2 mean,
     TimesFM-2.5). It is available at forecast time and includes the target backbone itself;
   - **native width** ν = q₀.₉ − q₀.₁ of the backbone's FM, for FM-based backbones (C2N, TFN, F07a/m, F08).
   For a monotone transformation, the ECDF normalisation makes the state invariant to the choice of log or raw scale.
3. **Centroids** (`centroids`). Per slot, k-means (K = 256, k-means++, seed 0 + s) on up to 20,000 state vectors from
   days 1–27. Each target point is assigned to its nearest centroid c.
4. **Kernel weights.** Each calibration score j is weighted w_j(c) = λ^{age_j} exp(−‖z_j − c‖² / (2τ²)):
   - age_j ∈ {1, …, W} days;
   - the calibration points use their exact states, while the target is represented by its centroid;
   - τ ∈ {0.5, 1, 2} (bandwidth in ECDF-normal units) and λ ∈ {0.95, 1} (recency) are selected jointly on tuning
     days by the selection rule, at the W already chosen.
5. **Weighted quantile:** the leave-one-household-out F_G,−i above, with these weights.
6. **ESS fallback.** If the Kish effective sample size of the global weights, (Σw)²/Σw², is < 100 for a target, the
   unlocalised quantile (same scores, same λ) is used instead. The fallback share is reported.
7. **Infinite fallback.** If no grid knot reaches p (q = +∞), the unlocalised global quantile of the same scores is
   used. Any remaining infinite bounds are capped for evaluation only (`cap_infinite`), and their share is reported.
   In all runs it was 0 for M12.

**What Layer A does not guarantee.**
- Localised weighting at a centroid gives approximate conditional coverage given the state only under
  exchangeability and a smooth score distribution in z.
- No finite-sample conditional-coverage guarantee is claimed: the target's state differs from its centroid, the
  weights are data-dependent through the selected (τ, λ), and the scores are dependent in time.

## Layer B: per-household online correction
**Update.** For each household i and tail t ∈ {lower, upper} (`hcal/online.py: layer_b`):
- θ_{i,t} = 0 at interval day 0 (calendar day 8).
- Interval on day j: ℓ_j − θ_{i,lo}·u_j and u_j + θ_{i,up}·u_j, where u is the scale used by the base method (u for
  Layer A in M12).
- After day j's outcomes are observed, θ_{i,t} ← θ_{i,t} + η (m_{i,t,j} − α/2). Here m is the share of the household's
  48 half-hours on day j below the lower (above the upper) bound.

**Timing.**
- Day j's outcomes update day j+1's interval: a one-day feedback delay at midnight.
- Real AMI data often arrive with an additional delay. The lag-2 sensitivity check (`fv_cell.py --lag 1`,
  `fvlib.layer_b_lag`) updates day j+1 with day j−1's outcomes.

**Learning rate.** η ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10} is selected on tuning days by the selection rule, per
method and cell. η = 0 recovers the base method.

**Edge cases.**
- **Missing outcomes:** a household-day with any missing y does not move θ (m := α/2).
- **Clipping:** θ is not clipped. Negative θ shrinks the interval and crossing (ℓ > u) is possible; its share is
  reported (`cross`). Verified over all 720 run_cell summaries (London, Ausgrid, SSEN; all backbones and levels):
  M12 crossings occurred in 86/720 runs, at a mean share of 1.4 × 10⁻⁵ and a maximum of 0.147 % of test intervals.
  The maximum was 0.47 % for M01 and 0.87 % for CQR, and there were none on SSEN. The share of infinite bounds was
  0 for M12 in every one of the 560 final-validation runs; only ACI (≤ 0.07 %) and Conformal PID (≤ 0.04 %) produced
  any. (An earlier draft of this paragraph said crossings were 0 in all M12 runs; that was wrong and is corrected here.)
- **Cold start:** θ starts at 0 on the first own-feedback day (`start`).

**Long-run coverage (deterministic).** Summing the updates gives
mean_{j∈J}(m_{i,t,j}) − α/2 = (θ_{i,t,end} − θ_{i,t,start}) / (η |J|).
- This is verified numerically in every run (`identity_check`).
- θ stays bounded whenever the scores are bounded: once θ·u exceeds the score range, misses stop. The long-run
  per-household, per-tail miscoverage therefore converges to α/2 at rate O(1/(η|J|)), whatever the data
  distribution (cf. Gibbs & Candès 2021).
- This is a long-run *average* statement per household. It says nothing about coverage on any given day or state.

## Comparators (all with the same base intervals, scale, window and selection rule)
| ID | Method | Notes |
|---|---|---|
| M00 | raw native FM interval (Track II) | Chronos-2 native 80/90 %. TimesFM-2.5's native pair is 0.1–0.9 (80 %). Its 90 % "native" arm is the 80 % pair and is relabelled *not native*. |
| M04 | M00 + B | |
| M01 | global split conformal (ρ = 1) | |
| M02 | individual conformal (ρ = 0) | own household only |
| M03 | M01 + B | **key comparator of M12** |
| M05 | ACI (Gibbs & Candès 2021), per household, two tails | γ selected on tuning days |
| AgACI | online expert aggregation of ACI over γ ∈ {0.0005, …, 0.1} (Zaffran et al. 2022) | Bernstein online aggregation (BOA) per household and tail, pinball-loss gradient trick. Close to the published method; not their code. |
| M06 | Conformal PID (Angelopoulos et al. 2023), P + I terms | no scorecaster |
| PID-SC | P + I + quantile scorecaster | **Approximation:** the scorecaster is the household's own trailing score quantile, not a learned forecaster. Learning rate and K_I selected on tuning days. |
| M07 | CQR (Romano et al. 2019) | Track I: pooled LightGBM quantile base; Track II: native quantiles with unit scale |
| CC, CC+B | linear conditional (group-conditional) conformal | **Approximation** of Gibbs, Cherian & Candès (2023): daily rolling linear quantile regression of the scores on slot, d-tercile, ŷ and ν indicators (20k-point subsample), without the test-point augmentation |
| A1, A1+B | level-only localisation | Layer A with ŷ as the only state |
| M14 | M11 + B (original full method) | ablation |
| L-*, S-* | state and scale ablations (each with and without +B) | See the disagreement ablation section of FINAL_REPORT. |

## Hyperparameters and selection order (per cell, level and backbone; all on tuning days 14–27)
W (on M01) → (τ, λ) for each localised method → η for each +B arm.
- κ for M11 and γ / lr / K_I for the online baselines are selected by the same rule.
- No hyperparameter is ever chosen on test days.
- The external dataset uses the identical grids and rule (EXTERNAL_VALIDATION_PROTOCOL.md).
