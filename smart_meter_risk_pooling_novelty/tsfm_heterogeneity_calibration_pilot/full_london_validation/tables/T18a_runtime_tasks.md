### T18a. Measured runtime and memory per task (wall seconds on IBEX CPU nodes; median and max)

run_cell = M01-M11 grid tuning + M09 fit; fv_cell = all final-validation methods and ablations. CPU = parent + forked workers. Exact parallel engine (identical estimator; IMPLEMENTATION_EQUIVALENCE_AUDIT.md).

| cfg | N_label | target | tasks | wall_s_median | wall_s_max | cpu_s_median | workers | rss_parent_gb_max | rss_worker_gb_max |
|---|---|---|---|---|---|---|---|---|---|
| A | 1000 | fv_cell | 24 | 1589 | 3158 | 19567 | 16 | 5.6 | 6.4 |
| A | 1000 | run_cell | 24 | 1066 | 2151 | 11241 | 16 | 5.8 | 6.4 |
| A | 200 | fv_cell | 24 | 1240 | 2362 | 5586 | 16 | 4.9 | 4.9 |
| A | 200 | run_cell | 24 | 465 | 1776 | 2690 | 16 | 4.9 | 1.4 |
| A | 2000 | fv_cell | 24 | 2370 | 4589 | 44592 | 16 | 9.1 | 12.2 |
| A | 2000 | run_cell | 24 | 2352 | 4651 | 25669 | 16 | 10.8 | 12.2 |
| A | 500 | fv_cell | 24 | 1321 | 2712 | 10682 | 16 | 5.1 | 5.1 |
| A | 500 | run_cell | 24 | 644 | 1435 | 5889 | 16 | 5.1 | 3.3 |
| A | all | fv_cell | 198 | 4110 | 47410 | 110395 | 24 | 18.5 | 24.0 |
| A | all | fv_decision_point | 6 | 227 | 270 | 227 | 4 | 6.1 | 0.0 |
| A | all | run_cell | 174 | 4602 | 46079 | 69059 | 24 | 22.6 | 24.0 |
| B | 1000 | fv_cell | 3 | 3108 | 4930 | 54680 | 16 | 5.6 | 5.6 |
| B | 1000 | run_cell | 3 | 1782 | 1846 | 19607 | 16 | 5.6 | 5.4 |
| B | 200 | fv_cell | 3 | 1511 | 1729 | 9152 | 16 | 4.8 | 4.8 |
| B | 200 | run_cell | 3 | 531 | 733 | 3308 | 16 | 4.8 | 1.2 |
| B | 500 | fv_cell | 3 | 2118 | 2434 | 22356 | 16 | 5.1 | 5.1 |
| B | 500 | run_cell | 3 | 919 | 1068 | 8050 | 16 | 5.1 | 2.8 |
| B | all | fv_cell | 147 | 6716 | 29004 | 137897 | 24 | 18.6 | 24.1 |
| B | all | fv_decision_point | 6 | 1414 | 1539 | 1403 | 16 | 6.4 | 0.0 |
| B | all | run_cell | 147 | 6214 | 19529 | 82086 | 24 | 21.5 | 24.1 |
| orig | all | fv_cell | 3 | 1180 | 1468 | 7873 | 16 | 1.2 | 1.3 |
| orig | all | run_cell | 3 | 296 | 602 | 2155 | 16 | 1.3 | 1.2 |
