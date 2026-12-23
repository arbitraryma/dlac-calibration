### T01. Population and windows (London, 6 confirmatory windows)

Eligible = live mask of the original protocol (per-household SD > 1e-3 kWh in training, validation and test). Each window: 84 training, 28 validation, 28 test days; day-ahead, 48 half-hours. Dev windows w2, w6 used for implementation checks only.

| window | test day index | households_in_file | households_with_any_data | eligible | excluded_by_live_mask | original_subset | first test date |
|---|---|---|---|---|---|---|---|
| 0 | 120 | 3976 | 3976 | 3965 | 11 | 200 | 2013-05-01 |
| 1 | 150 | 3976 | 3976 | 3963 | 13 | 200 | 2013-05-31 |
| 3 | 210 | 3976 | 3976 | 3959 | 17 | 200 | 2013-07-30 |
| 4 | 240 | 3976 | 3976 | 3957 | 19 | 200 | 2013-08-29 |
| 5 | 270 | 3976 | 3975 | 3963 | 13 | 200 | 2013-09-28 |
| 7 | 330 | 3976 | 3976 | 3961 | 15 | 200 | 2013-11-27 |
