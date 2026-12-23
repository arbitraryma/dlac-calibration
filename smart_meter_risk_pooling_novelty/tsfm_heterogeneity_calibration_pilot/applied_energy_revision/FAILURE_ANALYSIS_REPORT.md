# Failure analysis: full-London Local LightGBM (legacy F05)

## Primary result (unchanged)

Full London, Config A, all households, 90 %:

- DLAC / Global-CP + L2 IS ratio: **1.1666** (CI excludes 1).
- At 80 %: 1.0093.

This is the primary full-population result. It stays in the manuscript as reported (Section 7.2 and Figure 8a).

Label correction: the full-London report called F05 "Ridge Local". The code (`pilots/ibex_run/fit_candidates.py`;
`hcal/cell.py` SINGLE map `F05 → lgbm:Local`) shows that F05 is **Local LightGBM**, one LightGBM per household. The
revision uses the correct name.

## Localisation of the failure

Source: `results/analysis/hetero_worst_full.csv`.

| Cell | Household | Relative IS change | Absolute IS difference | Share of the total difference |
|---|---|---|---|---|
| london_w0 | MAC002612 | +2,470 % | 18,747 | **121.6 %** |
| london_w1 | MAC001522 | +237 % | 226 | 1.5 % |
| london_w7 | MAC000148 | +568 % | 182 | 1.2 % |

One household-window accounts for more than the whole population-level difference. The remaining 23,767
unit-windows favour DLAC: median change −5.3 %, unit-window win rate 87 %.

## Mechanism

Script: `scripts/ae_failure_diag.py`. It re-runs the four core arms for london_w0 / F05 / 0.9 through the unchanged
calibration engine and stores the household arrays in `results/failure/london_w0_F05_0.9_MAC002612.{npz,json}`.

Reproduction check against the stored outputs (max abs. difference in daily Winkler sums for the household):
Global-CP 0.004, Global-CP + L2 0.002, Layer-1 arms 0.12. The Layer-1 arms are re-run at the stored selected
(τ, λ) = (2, 0.95). The household's IS is about 10^4 standard units per day, so these differences are negligible.

| Quantity (test days) | MAC002612 | Population median | Rank |
|---|---|---|---|
| Training mean / SD (kWh per half-hour) | 0.00004 / 0.0014 | — | near-empty meter |
| Mean absolute error (standardised) | 127 | 0.51 (q99 1.16) | 1 / 3,965 |
| Historical scale | 123 | 0.51 | 1 |
| Cross-model disagreement | 47 | 0.17 | 1 |
| Layer-1 conditional scale | **3,374** | 0.32 | 1 |

What happens:

1. Training standardisation by a near-zero SD turns tiny absolute errors into errors of about 100 standard units.
2. The candidate models extrapolate differently from a nearly constant series, so disagreement is extreme.
3. Layer 1's log-linear scale model (`log|e| ~ log uh + log d`, fitted on the pooled population) extrapolates 27-fold
   beyond the household's own historical scale. The interval becomes enormous, and the interval score, which
   includes the width, explodes.
4. Global-CP + L2 uses the historical scale and is not affected.
5. In this cell the tuning rule selected η = 0 for DLAC, which switches Layer 2 off, and η = 1 for Global-CP + L2.
   Nothing therefore corrected the scale. Even with Layer 2 on, a 27-fold scale error could not be undone within 28
   test days.
6. The household's kernel effective sample size is about 41. The fallback (ESS < 100) applies to the *localised
   quantile*, not to the scale, so it does not protect against this.

## Sensitivity analysis (post hoc, without re-tuning, NOT a replacement result)

Script: `scripts/ae_failure_sens.py`. Output: `results/failure/full_london_exclusion_sensitivity.csv`. The stored
per-unit test sums are re-pooled with units removed; nothing is re-run or re-tuned.

| Backbone | Contrast | All units | Excl. MAC002612 (w0) | Excl. 33 unit-windows with SD < 0.01 kWh |
|---|---|---|---|---|
| Local LightGBM | DLAC / Global-CP + L2 | 1.1666 | 0.9637 | 0.9597 |
| Local LightGBM | Global-CP + L1 / Global-CP | 1.1782 | 0.9815 | 0.9722 |
| Global LightGBM | Global-CP + L1 / Global-CP | 0.9980 | 0.9708 | 0.9659 |
| Combination P0 | Global-CP + L1 / Global-CP | 1.0203 | 0.9809 | 0.9774 |
| Global Ridge | DLAC / Global-CP + L2 | 0.9498 | 0.9384 | 0.9380 |
| Chronos-2 | DLAC / Global-CP + L2 | 0.8922 | 0.8924 | 0.8926 |

The same household also dampens the Layer-1 effect for other backbones in full London. The rule "SD < 0.01 kWh" was
formulated after the diagnosis; it is descriptive only.

## What is and is not claimed

- The full-population result remains primary. DLAC was **not** modified, re-tuned or re-validated on these data.
- Recommended deployment guard, to be validated prospectively:
  - cap the Layer-1 scale at a multiple of the historical scale; or
  - exclude meters that fail an activity check before calibration.
  Neither guard was tested here.
- Whether the 200-household sample contains comparable near-zero meters was not checked. The failure appeared only
  at full scale.
