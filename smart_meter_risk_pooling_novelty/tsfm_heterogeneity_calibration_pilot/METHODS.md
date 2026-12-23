# Methods (as implemented)

Code: `hcal/engine.py` (calibration quantiles), `hcal/shrink.py` (HA intensity), `hcal/online.py` (Layer B, ACI,
PID, TQA-E), `hcal/cell.py` (data, scales, states), `scripts/run_cell.py` (methods per task),
`scripts/aggregate.py` (inference). Design: `EXPERIMENT_DESIGN.md`.

## Notation
* Household i, calendar day k (0–55), 3-hour slot s (8 per day), half-hour h (6 per slot).
* Intervals are issued for days 8–55 with outcomes of days < k only.
* Base interval [L⁰, U⁰]: the native FM pair (Track II) or ŷ, ŷ (Track I). Scale u > 0.
* Scores per tail: R⁻ = (L⁰ − y)/u, R⁺ = (y − U⁰)/u.
* Interval: [L⁰ − u q̂⁻, U⁰ + u q̂⁺], with q̂^± the calibration quantile at p = 1 − α/2.

## Calibration distribution (Layer A + partial pooling)
* **Calibration set** for (k, s): all scores of slot s on days [max(1, k − W), k).
* **Weights.** Each score j gets w_j(c) = λ^{age_j} exp(−‖z_j − c‖²/2τ²).
  - The target's state is replaced by its nearest k-means centroid c (K = 256 per slot, fitted on days 1–27).
  - States are ECDF → normal transforms over days 1–27.
* **Component CDFs.**
  - Global leave-one-series-out: F_{G,−i}(r) = Σ_{j∉i} w_j 1{R_j ≤ r} / (Σ_{j∉i} w_j + 1).
  - Individual: F_i(r) = Σ_{j∈i} w_j 1{R_j ≤ r} / (Σ_{j∈i} w_j + 1).
  - The "+1" is the test point's own mass at +∞ (weighted conformal prediction). Under serial dependence it is a
    heuristic finite-sample adjustment, not a guarantee.
* **Mixture and quantile.** F̃ = (1 − ρ)F_i + ρF_{G,−i}, separately per tail. q̂ = min{grid knot g : F̃(g) ≥ p}.
  - The grid has about 1,000 knots: validation-score quantiles, dense in the upper tail, extended beyond the range.
  - CDFs are exact at the knots, so q̂ is the exact mixture quantile rounded up to the next knot.
  - Unit tests compare against a brute-force implementation.
* **Fallbacks.**
  - Localised methods with global kernel ESS (Σw)²/Σw² < 100 use the unlocalised estimator with the same λ and ρ.
  - q̂ = +∞ (no knot reaches p) uses the unlocalised global quantile.
  - Both shares are logged per task.
* **ρ rules.**
  - Global ρ = 1. Individual ρ = 0.
  - PP-fix ρ ∈ {0.25, 0.5, 0.75}.
  - PP-val: ρ ∈ {0, 0.1, …, 1} chosen on validation.
  - **PP-n:** ρ_i = κ/(n*_i + κ). n*_i is the individual kernel ESS divided by the design effect 1 + (6 − 1)·ICC, with
    the within-slot-day ICC of the scores on days 1–27. κ ∈ {3, 10, 30, 100} is chosen on validation.
  - With no own scores, ρ = 1.
* **HA (heterogeneity-aware), `hcal/shrink.py`.** Per (k, s, tail):
  - Own and pooled unlocalised conformal quantiles, plus a joint moving-block bootstrap over days (block 3, B = 64,
    the same day draws for own and pooled).
  - From the bootstrap: V_i = Var q̂_i*, C_i = Cov(q̂_i*, q̂_G*), D_i = Var(q̂_i* − q̂_G*).
  - τ̂² = max(0, mean_i[(q̂_G − q̂_i)² − D_i]).
  - ρ_i = clip((V_i − C_i)/(D_i + τ̂²), 0, 1). HA-i replaces τ̂² by a precision-weighted individual δ̂²_i.
  - The bootstrap's pooled quantile is not leave-one-out (the effect of one household out of ≥ 200 is negligible).
  - **EBq** shrinks the quantiles directly: q̃ = (1 − ρ_HA) q̂_i + ρ_HA q̂_G.

## Scales and states
* **hist:** the trailing mean |e| per household and slot over the selected W days.
* **nat:** q0.9 − q0.1 of the FM.
* **iqr:** q0.75 − q0.25 (Chronos-2).
* **fit:** OLS of log|e| on log hist, log nat (FM backbones) and log(d + median d), fitted on days 8–27.
* All scales are floored at max(0.05 × slot-day median, 10⁻³).
* **States:**
  - ŷ (FM median for Track II, the point forecast otherwise);
  - d = the SD of the 7 P6 point forecasts (the same auxiliary panel for every backbone);
  - ν = log native 80 % width.

## Online corrections
* **Layer B:** per household and tail, θ ← θ + η(daily miss rate − α/2).
  - Bounds become L − uθ⁻, U + uθ⁺. No clipping.
  - η ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10} chosen on days 14–27.
  - The identity mean miss − α/2 = Δθ/(ηK) is verified for every method (max error logged).
* **ACI** (Gibbs & Candès 2021, eq. 2): per household, α_{t+1} = α_t + γ(α − err_t), with err_t the daily miss rate.
  - Both tails use the pooled distribution at level 1 − α_t/2.
  - α_t ≤ 0 gives an infinite interval (capped for interval-score reporting; the share is reported).
* **Conformal PID, P + I** (Angelopoulos, Candès & Tibshirani 2023):
  - Quantile tracking with η_t = lr × the household's score range over the trailing W days (as in the reference
    code).
  - Integrator r_t(x) = K_I tan(x log(t + 1)/(C_sat (t + 1))), with C_sat = 1 and K_I = k × the median score range.
  - The scorecaster (D term) is not used.
* **TQA-E** (Lin, Trivedi & Sun 2022, eq. 9): this equals ACI except for the decay branch when δ < α − 1. TQA-B is
  not implemented: no public code exists, and its budget function needs a rank predictor the paper fits per task.

## Comparators
* **CQR** (Romano, Patterson & Candès 2019):
  - On the native pair with u = 1 (M07 for FM backbones).
  - On pooled LightGBM quantile models with u = hist (M07 for point backbones, M07-LGBM for FM backbones).
* **Feature CQR:** linear quantile regression of the hist-scaled scores on ECDF-normal states, fitted on days 8–27
  (30k subsample, HiGHS), then pooled conformal calibration of the remaining scores.

## Evaluation
* Test days 28–55.
* Household coverage over 28 × 48 half-hours.
* RMSCE = sqrt(mean_i (cov_i − nominal)²).
* SCE_max over d-deciles, with thresholds from days 1–27.
* Interval (Winkler) score: (U − L) + (2/α)·(excess beyond the bound).
* Paired moving-block bootstrap over test days (block 7, B = 1,000), resampled independently per cell and pooled per
  dataset.
* Holm correction within dataset × backbone over the primary tests.
