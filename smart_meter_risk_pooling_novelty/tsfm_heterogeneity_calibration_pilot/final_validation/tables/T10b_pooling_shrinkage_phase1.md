### T10b. Partial pooling and shrinkage variants (phase-1 confirmatory, 90 %, median over dataset x backbone)

M02 individual, PP* fixed/validated pooling, M10 adaptive pooling, M15* heterogeneity-aware shrinkage, EBq empirical-Bayes quantile, M11 = A + pooling. From results/tables/table07_pooling_ablation.csv (unchanged).

| method | cov % (median over groups) | RMSCE pp | SCE_max pp | IS |
|---|---|---|---|---|
| EBq | 90.80 | 2.21 | 1.92 | 3.44 |
| EBq+B | 90.08 | 1.46 | 1.32 | 3.44 |
| M01 | 89.94 | 2.27 | 4.59 | 3.48 |
| M01+B | 89.84 | 1.59 | 4.73 | 3.47 |
| M02 | 89.22 | 2.03 | 3.96 | 3.97 |
| M02+B | 89.47 | 1.48 | 3.62 | 4.00 |
| M09 | 90.36 | 2.84 | 1.44 | 3.37 |
| M09+B | 89.98 | 1.48 | 0.84 | 3.36 |
| M10 | 90.55 | 1.86 | 3.15 | 3.60 |
| M10+B | 90.18 | 1.52 | 3.63 | 3.60 |
| M11 | 91.61 | 2.79 | 2.69 | 3.40 |
| M11+B | 90.25 | 1.29 | 1.24 | 3.38 |
| M15 | 91.77 | 2.56 | 2.63 | 3.54 |
| M15+B | 90.22 | 1.33 | 1.34 | 3.54 |
| M15i | 91.81 | 2.63 | 2.63 | 3.61 |
| M15i+B | 90.21 | 1.32 | 1.26 | 3.61 |
| M15u | 89.53 | 1.86 | 4.81 | 3.62 |
| M15u+B | 89.66 | 1.58 | 4.70 | 3.63 |
| PPfix0.25 | 91.14 | 1.84 | 3.15 | 3.87 |
| PPfix0.5 | 91.29 | 2.04 | 3.54 | 3.64 |
| PPfix0.75 | 90.89 | 2.02 | 3.35 | 3.49 |
| PPval | 90.38 | 2.06 | 3.69 | 3.47 |
| PPval+B | 90.06 | 1.52 | 4.17 | 3.46 |
