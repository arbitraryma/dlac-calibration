### T16a. Measured calibration cost per window (seconds, one CPU core; median over backbones, 90 %)

One window = 48 calendar days of rolling calibration (days 8-55) for all households, all 48 half-hours. Layer B is included in M12; its measured cost is 6 ms per window for M12 (median 0.17 %, max 1.6 % of M12 time over 560 runs).

| dataset | track | households | runs | M01 calibration | M12 at fixed (tau, lam) | M12 incl. (tau, lam) grid search | M14 extra over M12 | ACI experts + AgACI | PID-SC tuning + run | conditional conformal fit | peak RSS (GB) | M12 ms per household and forecast day (fixed) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ausgrid | I | 299.0 | 72 | 12.2 | 117.4 | 673.0 | 124.9 | 1.2 | 6.4 | 884.6 | 1.6 | 8.2 |
| ausgrid | II | 299.0 | 12 | 10.8 | 83.0 | 442.0 | 85.3 | 0.9 | 6.2 | 843.0 | 1.7 | 5.8 |
| london | I | 200.0 | 72 | 15.8 | 136.2 | 771.9 | 138.9 | 1.6 | 11.5 | 1408.3 | 1.2 | 14.2 |
| london | II | 200.0 | 12 | 8.5 | 102.9 | 633.1 | 112.6 | 1.1 | 4.5 | 922.8 | 1.2 | 10.7 |
| ssen | I | 300.0 | 60 | 11.7 | 120.4 | 702.3 | 134.7 | 1.9 | 6.4 | 871.9 | 1.7 | 8.4 |
| ssen | II | 300.0 | 10 | 11.4 | 114.3 | 636.0 | 120.0 | 1.8 | 6.4 | 874.8 | 1.8 | 7.9 |
