### T02b. Calibration methods

M12 was selected after the original confirmatory analysis; it is not the preregistered primary method (M14).

| ID | definition | role |
|---|---|---|
| M00 | native FM quantile interval (Track II only) | baseline |
| M01 | pooled split conformal, recency window W, leave-one-household-out | baseline |
| M03 | M01 + Layer B (per-household online offset) | baseline / ablation |
| M04 | M00 + Layer B | baseline (Track II) |
| M05 | ACI (Gibbs & Candès 2021) per household on the M01 score | baseline |
| AgACI | aggregated ACI over 8 learning rates (Zaffran et al. 2022), own gamma grid | baseline (approximation: own grid) |
| M06 | Conformal PID, P + I terms (Angelopoulos et al. 2023) | baseline (no scorecaster) |
| PID-SC | Conformal PID with a ridge scorecaster on lagged scores | baseline (approximation of the scorecaster) |
| M07 | CQR on LightGBM quantiles (Track I) / native quantiles (Track II) | baseline |
| CC | conditional conformal with a linear quantile on forecast-state features (Gibbs, Cherian & Candès) | baseline (approximation: sub-sampled linear class) |
| CC+B | CC + Layer B | baseline |
| A1+B | kernel localisation on forecast level only + Layer B | level-only localisation baseline |
| M09 | Layer A: kernel-localised weighted conformal quantile on (level, scale, disagreement[, native width]) | component |
| M12 | M09 + Layer B (= global conformal + Layer A + Layer B; provisional name DDAC) | final candidate (post-confirmatory) |
| M14 | Layer A + adaptive partial pooling + Layer B (original preregistered full method) | original method / ablation |
