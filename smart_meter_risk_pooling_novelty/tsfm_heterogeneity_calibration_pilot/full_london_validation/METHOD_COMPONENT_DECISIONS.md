# Method component decisions after full-London validation

*12 December 2026. Updates `final_validation/METHOD_COMPONENT_DECISIONS.md` with full-London evidence (Config A
primary, 6 windows, ≈ 3,960 households). No component was changed; this document only re-assesses the decisions.*

**Categories:** RETAIN AS CORE / SECONDARY / ABLATION ONLY / SUPPLEMENTARY / LIMITATION / REMOVE.

| Component | 200-household decision | Full-London evidence | Decision now |
|---|---|---|---|
| Global split conformal base (M01) | CORE | coverage within ±0.2 pp in every backbone and level; fallback for Layer A in 0.008 % of units | **RETAIN AS CORE** (unchanged) |
| Layer A (state-localised weighted conformal) | CORE | M12 vs M03 met 6/7 primary (IS median 0.967, SCE_max −3 to −7 pp); alone (M09) raises household RMSCE on 6/7 and its IS gain is smaller (median 0.987); one extreme household-window on F05 inflates IS by 17 % | **RETAIN AS CORE**, with a new stated **LIMITATION**: sensitivity to extreme point forecasts of a single household (Ridge Local) |
| Layer B (per-household online correction) | CORE | M03 vs M01 7/7; M12 vs M09 7/7 (RMSCE −1.3 to −2.3 pp); < 0.2 s per window; latency +0.5 % IS at most | **RETAIN AS CORE** (strengthened) |
| Disagreement d as a state | SECONDARY | adding d to (level, scale) + B: 4/5 met via SCE_max (−1.5 pp), IS ≈ 0.998; adding d to level only + B: 2/5 | **SECONDARY** (unchanged): useful for state calibration, not for IS |
| Adaptive partial pooling (M14) | REMOVE | M14 vs M12 met 1/7 (F05 only) at 90 %, 0/7 at 80 %; IS 0.995; energy loss 0.3 % lower | **REMOVE** (unchanged); report the tiny energy-loss benefit and the F05 damping as ablation facts |
| Heterogeneity-aware shrinkage | REMOVE | not rerun | **REMOVE** (unchanged) |
| Native FM calibration (Track II) | SECONDARY | B repairs native under-coverage on both FMs; M12 vs native + B: IS 0.942 (TimesFM 90 %, 80 % base), 0.996 (Chronos-2) | **SECONDARY** (unchanged); Chronos-2 native intervals leave little room in IS |
| AdaptV point combination (P6) | – (point backbone) | 10 % better than conventional AdaptV but only 0.35 % better than TimesFM-2.5 and 1.4 % worse than the Chronos-2 quantile-average point; 80 % weight on FMs | **SUPPLEMENTARY** as a backbone; do not claim it beats the strongest FM |
| N-HiTS candidates | SUPPLEMENTARY | M12 vs M03 met on F06, AV-P2, AV-P7; N-HiTS improves P0 by 5.5 % but adds nothing to P6 | **SUPPLEMENTARY** (unchanged) |
| Cold start | LIMITATION / SECONDARY | H9 (M14 vs M03) met only for unseen households; C2N: Layer A slightly hurts short-history households; AV-P6: RMSCE −0.3 to −0.8 pp but IS guardrail fails because of MAC002612@w0 | **LIMITATION / SECONDARY** (unchanged; weaker for AV-P6) |
| Advanced comparators | comparators | M12 beats ACI, AgACI, PID, PID-SC, CQR, CC on 6–7/7; CC + B 5/7 (90 %), 4/7 (80 %) | **RETAIN**; present CC + B as the strongest competitor |
| Latency-robust variant | SUPPLEMENTARY | M12-lag2(sel) vs M03-lag2(sel) met on 3/4 (not C2N) | **SUPPLEMENTARY** (unchanged) |

## Resulting method
Unchanged: M12 = global split conformal (LOO, W ∈ {7, 14, 28}) → Layer A (kernel-localised weighted conformal
quantiles over (forecast level, disagreement, [native width]) states, K = 256 centroids, τ ∈ {0.5, 1, 2},
λ ∈ {0.95, 1}, ESS floor 100) → Layer B (θ ← θ + η(miss − α/2), η selected on tuning days).

## What the full-London evidence adds to the method description
- A robustness note: Layer A inherits the tail behaviour of the point forecaster; a single household with extreme
  local-model errors can dominate the pooled interval score. A guard (e.g. capping Layer A's scale relative to the
  global quantile) is a natural extension but **was not tested** and is not part of M12.
- Calibrating on more households neither helps nor hurts the households already in the calibration set (T20).
