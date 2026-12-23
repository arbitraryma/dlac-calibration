# Method component decisions

*Final validation, 10 December 2026.*

**Decision categories:** RETAIN AS CORE / SECONDARY / ABLATION ONLY / SUPPLEMENTARY / LIMITATION / REMOVE.

**Evidence used:**
- confirmatory London and Ausgrid, 6 windows each, B = 2000;
- the N-HiTS held-out extension;
- the frozen SSEN external validation (5 windows);
- the phase-1 pooling and shrinkage ablation;
- the simulation (Table 11, unchanged);
- the decision study;
- compute measurements.

**Notation.** "Track I" = calibration of point forecasts; "Track II" = calibration of native FM quantiles.

**Status of M12.** M12 = global conformal + Layer A + Layer B is the *final candidate*. It was chosen after the
confirmatory results and is not the originally preregistered primary method. The original full method was M14,
which adds adaptive partial pooling.

## Decision table

| Component | Decision | Main evidence | Caveat |
|---|---|---|---|
| Global split conformal base (M01) | **RETAIN AS CORE** (base) | Gives marginal coverage within ±1 pp in every cell; it is the fallback for Layer A when ESS is low | Marginal guarantee only, under exchangeability |
| Layer A: state-localised weighted conformal quantiles | **RETAIN AS CORE** | M12 vs M03 met in 18/18 confirmatory, 6/6 N-HiTS and 10/10 SSEN Track I groups at 90 % (IS median 0.939 / 0.954 / 0.966; SCE −4.8 / −4.5 / −0.9 pp). M09 vs M01 IS 0.945 (18/18). | Raises RMSCE when used alone (M09 vs M01 +0.40 pp, RMSCE harm in 17/18), so it needs Layer B. Small or absent gains on Chronos-2 native quantiles (Track II C2N: M12 vs M03 IS 0.987–1.000, not met). |
| Layer B: per-household online correction | **RETAIN AS CORE** | M12 vs M09: RMSCE −1.65 pp, IS 0.991 (18/18 met). M03 vs M01: RMSCE −0.79 pp (16/18). Negligible cost (median 0.17 % of M12 time). Long-run per-household miscoverage → α/2 deterministically. | Regulates realised coverage and can beat the oracle's RMSCE floor (simulation), so RMSCE alone overstates its value. Assumes next-day feedback: lag 2 costs 0.1–0.3 % IS (6.7 % for C2N Ausgrid M04). |
| Model disagreement d as a state component | **SECONDARY** (state-dependent calibration; not a headline novelty) | Replacing the scale with d (L-d+B vs L-u+B): SCE −2.5 to −7.4 pp on Track I, but IS ratio 0.999–1.011. Adding d to (level, scale): met in a minority of groups. SSEN E6: 1/5 for both contrasts, IS harm in 4/5. | Usefulness is backbone- and dataset-specific. The paper should frame the contribution as state-dependent calibration, with d as one useful state, and not claim d as universally useful. |
| Adaptive partial pooling (M10/M11/M14) | **REMOVE** (report as a negative ablation) | M14 vs M12: 0/18 confirmatory and 0/6 N-HiTS at 90 %; SSEN E5 0/8, with IS harm in 7/8. IS harm in 7/18 confirmatory groups. At 60 %, 5/10 met on RMSCE only. Cost: +85–139 s per window. | Small RMSCE gains (−0.1 to −0.3 pp) at unchanged or worse IS. Kept only as an ablation in the supplement. |
| Heterogeneity-aware shrinkage (M15, EBq, PP*) | **REMOVE** (supplementary ablation) | Phase-1 Table T10b: no shrinkage variant beats M09+B on IS (3.36) or SCE (0.84 pp). EBq+B IS 3.44, M15+B 3.54. In simulation, shrinkage helps only under individual jumps (S8), which the data do not show. | Report as a negative result with the simulation explanation. |
| Cold-start mechanism (donor scale, θ start) | **LIMITATION / SECONDARY** | H9 not supported for C2N; for AV-P6 partially supported at a 7-day horizon. Unseen households: M12/M14 have 1.3–2.2 pp lower target RMSCE than M03 with AV-P6. Problem 3 (limited forecasting context) was not tested. | Post-hoc operationalisation (FV-D3) |
| Native FM interval calibration (Track II) | **SECONDARY** | C2N: Layer B on native quantiles (M04) lowers RMSCE by 3–6 pp but raises IS (Ausgrid 90 % IS 1.058). M12 ≈ M01 on IS. TFN: Layer A helps (M12 vs M04 IS 0.947 / 0.899). | TimesFM 0.1–0.9 is a native 80 % interval: at 90 % it is a base, not a native interval. FM-specific results do not generalise across FMs. |
| Decision study (asymmetric provisioning loss) | **SECONDARY** (stylised) | At τ = 0.95, M12 has the lowest loss of all arms except M14 (≈ equal). Median ratio arm/M12 for M03: 1.035 (Ausgrid), 1.025 (London), 1.008 (SSEN). | The loss is equivalent to scaled pinball loss. No monetary claims. Upper bounds are used as quantiles only where their one-sided calibration was checked (upper miss ≈ 0.050 at τ = 0.95). |
| N-HiTS backbone | **SUPPLEMENTARY** (held-out extension) | M12 vs M03 met 12/12 (IS 0.931–0.982); stable across 3 seeds. | Not part of the preregistered confirmatory set |
| Advanced baselines (ACI, AgACI, PID, PID-SC, CQR, CC, CC+B, A1+B) | **RETAIN as comparators** | M12 beats all of them on IS in the large majority of Track I groups (T06). E4 claims on SSEN for M05, AgACI, M06, PID-SC and CC+B. | AgACI, PID, PID-SC and CC are re-implementations (approximations) |
| Latency-robust variant (lag 2 with reselected η) | **SUPPLEMENTARY** | M12-lag2sel vs M03-lag2sel met 6/8 | Deployment note |

## Resulting method (what the paper should describe)

**DDAC (provisional name) = M12.** For each slot and tail:

1. **Global base.** A global split-conformal quantile of scaled one-sided scores over all households, from a recency
   window, with leave-one-household-out.
2. **Layer A.** The quantile is localised by kernel weights around the forecast-time state:
   - forecast level;
   - residual scale;
   - for point backbones, model disagreement d;
   - for FM backbones, native width.
   An ESS floor applies, with a fallback to the global quantile.
3. **Layer B.** A per-household, per-tail additive offset on the scaled bound, updated by
   θ ← θ + η(miss − α/2) after each day's outcomes.

**Properties.**
- **Works with any forecaster without retraining.** It needs only point forecasts (or quantiles) and past errors.
- **Hyperparameters.** W, τ, λ and η, selected on tuning days by a fixed rule.

**Guarantees (stated, not overstated).**
- Global marginal coverage under exchangeability, from the base.
- A deterministic long-run per-household coverage identity, from Layer B.
- No conditional-coverage guarantee.

## What is removed from the original framework and why

**Adaptive partial pooling and shrinkage.**
- They do not improve efficiency or state calibration over M12.
- They add compute.
- Their small RMSCE gains are of the kind Layer B already provides.

**Reporting.** The original full method (M14) and its pooling variants are reported as ablations. The
preregistered H1–H8 outcomes are reported unchanged, and so is the fact that the final method was simplified after
the confirmatory analysis.
