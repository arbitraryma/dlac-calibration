### T02a. Forecasting backbones

| ID | backbone | notes | cells |
|---|---|---|---|
| F01 | Ridge Global (lin:Global) | stage-1 cache; uses realised temperature (oracle exogenous input; sensitivity in T15) | all |
| F02 | Ridge Local | stage-1 cache | pool only |
| F03 | LightGBM Global | stage-1 cache | all |
| F04 | LightGBM K4 (cluster) | stage-1 cache | pool only |
| F05 | LightGBM Local | stage-1 cache | all |
| F06 | N-HiTS Global, seed 0 | N-HiTS cache | all (held-out completed in final validation) |
| F07a / F07m | Chronos-2 quantile-average / median point | zero-shot, 84-day context | all |
| F08 | TimesFM-2.5 mean head | zero-shot, 84-day context | all |
| C2N | Chronos-2 native quantiles (21 levels), Track II | 90 %: 0.05/0.95; 80 %: 0.1/0.9 | all |
| TFN | TimesFM-2.5 native deciles, Track II | TimesFM-2.5 native deciles; 0.1-0.9 = native 80 % (primary); the "90 %" arm is a non-native 90 % built on the 80 % pair | all |
| AV-P0 | AdaptV on P0 = {Ridge G, Ridge L, LGBM G, LGBM K4, LGBM L} | rpool two-way, V ∈ {3,7,14,28} | all |
| AV-P3 | AdaptV on P3 = {Chronos-2 median, TimesFM-2.5} |  | all |
| AV-P6 | AdaptV on P6 = P0 + both FMs |  | all |
| AV-P2 / AV-P7 | AdaptV on P0 + N-HiTS (G, L-ft) / + both FMs |  | all (held-out completed in final validation) |
