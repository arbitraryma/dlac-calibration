### T16b. Measured forecasting cost (from job logs)

Seconds are inference wall time per window; N-HiTS value is the median job time.

| model | hardware | series (households) | origins | context (half-hours) | seconds | peak GPU GB | note |
|---|---|---|---|---|---|---|---|
| Chronos-2 (amazon/chronos-2 @29ec376) | A100-80GB | 300 | 56 | 4032.000 | 65.200 | 2.970 | SSEN, per window (16,800 series) |
| TimesFM-2.5 (google/timesfm-2.5-200m-pytorch @1d95242) | A100-80GB | 300 | 56 | 4032.000 | 63.600 | 13.000 | SSEN, per window (16,800 series) |
| Ridge + LightGBM stage-1 (6 models incl. pools) | 8 CPU cores | 300 | 56 |  | 35.000 |  | SSEN, per window wall time (28-43 s) |
| N-HiTS Global (fit + predict) | A100-80GB | 299 | 56 |  | 270.000 |  | per window and seed, 59 s-5.9 min |
