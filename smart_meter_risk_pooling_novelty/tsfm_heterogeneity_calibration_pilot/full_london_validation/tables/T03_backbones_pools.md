### T03. Backbones and AdaptV pools

P0 = lin:Global, lin:Local, lgbm:Global, lgbm:K4, lgbm:Local. London is in the pretraining corpora of both FMs.

| ID | backbone | track | configs |
|---|---|---|---|
| F01 | Ridge Global (stage 1) | I | A, B |
| F03 | LightGBM Global | I | A, B |
| F05 | Ridge Local (per household) | I | A, B |
| F06 | N-HiTS L-ft (seed 0) | I | B only |
| F07a | Chronos-2 quantile-average point (not an exact predictive mean) | I | A, B |
| F07m | Chronos-2 median point | I | A, B (secondary) |
| F08 | TimesFM-2.5 median point | I | A, B |
| AV-P0 | AdaptV over P0 (5 conventional) | I | A, B |
| AV-P3 | AdaptV over P3 (2 FMs) | I | A, B (secondary) |
| AV-P6 | AdaptV over P6 (5 conventional + 2 FMs) | I | A, B |
| AV-P2 | AdaptV over P2 (P0 + 2 N-HiTS) | I | B only |
| AV-P7 | AdaptV over P7 (P0 + N-HiTS + FMs) | I | B only |
| C2N | Chronos-2 native quantiles | II | A, B |
| TFN | TimesFM-2.5 native quantiles (0.1-0.9 = native 80 %; at 90 %: 80 % base for 90 % construction) | II | A, B |
