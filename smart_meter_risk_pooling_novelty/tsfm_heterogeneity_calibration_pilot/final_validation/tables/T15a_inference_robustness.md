### T15a. Statistical robustness: block length (3, 7, 14 days), two-way (household x day-block) bootstrap, basic vs percentile intervals (B = 5000)

groups = dataset x backbone x level (London, Ausgrid, SSEN). p_at_floor = number of comparisons whose bootstrap p-value is at the Monte-Carlo floor 1/B; these are reported as p <= 2e-4, never as 0.

| A | B_ | metric | scheme | groups | basic_CI_excludes_null | percentile_CI_excludes_null | basic_CI_contains_estimate | median_abs_bias | p_at_floor |
|---|---|---|---|---|---|---|---|---|---|
| M04 | M00 | IS | L14 | 12 | 11 | 12 | 0.833 | 0.00094 | 11 |
| M04 | M00 | IS | L3 | 12 | 11 | 10 | 1.000 | 0.00011 | 9 |
| M04 | M00 | IS | L7 | 12 | 11 | 11 | 1.000 | 0.00021 | 9 |
| M04 | M00 | IS | twoway | 12 | 10 | 9 | 1.000 | 0.00020 | 8 |
| M04 | M00 | rmsce | L14 | 12 | 12 | 12 | 0.500 | 0.00188 | 12 |
| M04 | M00 | rmsce | L3 | 12 | 12 | 12 | 0.167 | 0.00398 | 12 |
| M04 | M00 | rmsce | L7 | 12 | 12 | 12 | 0.333 | 0.00289 | 12 |
| M04 | M00 | rmsce | twoway | 12 | 12 | 12 | 0.583 | 0.00289 | 12 |
| M12 | AgACI | IS | L14 | 60 | 59 | 59 | 0.900 | 0.00055 | 59 |
| M12 | AgACI | IS | L3 | 60 | 59 | 59 | 1.000 | 0.00021 | 56 |
| M12 | AgACI | IS | L7 | 60 | 59 | 59 | 1.000 | 0.00045 | 58 |
| M12 | AgACI | IS | twoway | 60 | 59 | 58 | 1.000 | 0.00046 | 54 |
| M12 | AgACI | rmsce | L14 | 60 | 50 | 58 | 0.500 | 0.00087 | 40 |
| M12 | AgACI | rmsce | L3 | 60 | 46 | 53 | 0.817 | 0.00066 | 30 |
| M12 | AgACI | rmsce | L7 | 60 | 44 | 56 | 0.733 | 0.00070 | 28 |
| M12 | AgACI | rmsce | twoway | 60 | 40 | 54 | 0.850 | 0.00070 | 16 |
| M12 | M01 | IS | L14 | 60 | 59 | 59 | 0.833 | 0.00072 | 59 |
| M12 | M01 | IS | L3 | 60 | 59 | 59 | 1.000 | 0.00021 | 56 |
| M12 | M01 | IS | L7 | 60 | 59 | 59 | 1.000 | 0.00042 | 57 |
| M12 | M01 | IS | twoway | 60 | 58 | 58 | 1.000 | 0.00044 | 54 |
| M12 | M01 | rmsce | L14 | 60 | 59 | 60 | 0.750 | 0.00070 | 58 |
| M12 | M01 | rmsce | L3 | 60 | 58 | 60 | 0.783 | 0.00094 | 50 |
| M12 | M01 | rmsce | L7 | 60 | 59 | 60 | 0.850 | 0.00074 | 55 |
| M12 | M01 | rmsce | twoway | 60 | 58 | 59 | 0.967 | 0.00074 | 49 |
| M12 | M03 | IS | L14 | 60 | 59 | 59 | 0.867 | 0.00060 | 58 |
| M12 | M03 | IS | L3 | 60 | 59 | 59 | 1.000 | 0.00022 | 56 |
| M12 | M03 | IS | L7 | 60 | 59 | 59 | 1.000 | 0.00049 | 56 |
| M12 | M03 | IS | twoway | 60 | 58 | 58 | 1.000 | 0.00050 | 54 |
| M12 | M03 | rmsce | L14 | 60 | 36 | 57 | 0.350 | 0.00131 | 22 |
| M12 | M03 | rmsce | L3 | 60 | 35 | 54 | 0.767 | 0.00072 | 15 |
| M12 | M03 | rmsce | L7 | 60 | 28 | 54 | 0.533 | 0.00132 | 12 |
| M12 | M03 | rmsce | twoway | 60 | 21 | 50 | 0.783 | 0.00132 | 5 |
| M14 | M12 | IS | L14 | 60 | 46 | 48 | 0.950 | 0.00023 | 44 |
| M14 | M12 | IS | L3 | 60 | 45 | 46 | 1.000 | 0.00006 | 36 |
| M14 | M12 | IS | L7 | 60 | 45 | 45 | 1.000 | 0.00012 | 36 |
| M14 | M12 | IS | twoway | 60 | 41 | 44 | 1.000 | 0.00011 | 24 |
| M14 | M12 | rmsce | L14 | 60 | 54 | 57 | 0.850 | 0.00019 | 47 |
| M14 | M12 | rmsce | L3 | 60 | 54 | 53 | 0.717 | 0.00049 | 42 |
| M14 | M12 | rmsce | L7 | 60 | 49 | 54 | 1.000 | 0.00016 | 44 |
| M14 | M12 | rmsce | twoway | 60 | 47 | 52 | 1.000 | 0.00015 | 30 |
