# Results summary (held-out cells; full detail in REPORT.md / REPORT.pdf)

**Data.** 12 unseen cells (6 London LCL windows × 200 households, 6 Ausgrid windows × ~299 households), day-ahead
half-hourly, 90 % (80 % secondary). Decisions use paired block-bootstrap CIs with Holm correction and thresholds
preregistered in commit 2080e93.

| Hypothesis | Verdict (90 %) | Key number |
|---|---|---|
| H1 Layer B repairs raw FM intervals | partially supported | Chronos-2 RMSCE 4.9 → 1.3 pp (London); Ausgrid fails the IS guardrail (+5.8 %) |
| H2 Layer A improves FM state calibration | partially (TimesFM) | SCE_max(d) 5.4 → 0.9 pp (Ausgrid TimesFM) |
| H3 disagreement adds to native uncertainty | partially (TimesFM) | Q-nud vs Q-nu SCE −2.0 to −3.6 pp |
| H4 partial pooling beats global / individual | not supported | ≤ 0.67 pp vs global; worse RMSCE than individual |
| H5 pooling still helps after Layer A | not supported | ≤ 0.29 pp |
| H6 pooling still helps after Layer B | not supported (harm vs raw + B for TimesFM) | ≤ 0.24 pp |
| H7 Layer A + B is model-agnostic | **supported** (all backbones, both datasets, both levels) | RMSCE −0.5 to −1.9 pp, SCE −2.4 to −7.5 pp, IS −2.8 to −12.9 % |
| H8 HA shrinkage beats PP-n | not supported (harm) | IS +3 to +5 %, over-coverage |

**Cold start.** {{COLDSHORT}}

**Recommendation.**
* Retain pooled conformal + kernel localisation on (disagreement, forecast level) + per-household online correction.
* Drop partial pooling and HA shrinkage.
* Calibrate Chronos-2 from its native interval. For TimesFM-2.5, native-pair and residual intervals are equivalent.

**Paper.**
* No standalone statistical-methodology paper on heterogeneity-aware pooling: its confirmatory tests failed.
* A narrower applied paper on disagreement-localised, online-corrected calibration of FM and combination forecasts
  is supported.
