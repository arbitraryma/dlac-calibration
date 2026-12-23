### T14a. Feedback latency (90 %)

lag1 = feedback of day k available for day k+1 (main protocol); lag2 = one extra day of delay; lag2sel = eta re-selected under lag 2 on tuning days.

| backbone | level | contrast | cov A % | dRMSCE pp [CI] | dSCE_max pp [CI] | IS ratio [CI] | met | IS harm | source |
|---|---|---|---|---|---|---|---|---|---|
| C2N | 0.9 | M12-lag2 vs M12-lag1 | 89.93 | +0.02 [-0.00, +0.02] | -0.00 [-0.02, +0.00] | 1.000 [1.000, 1.000] | no | yes | full London, Config A (primary) |
| F03 | 0.9 | M12-lag2 vs M12-lag1 | 89.96 | +0.06 [-0.09, +0.00] | -0.09 [-0.12, -0.06] | 1.005 [1.005, 1.006] | no | yes | full London, Config A (primary) |
| F07a | 0.9 | M12-lag2 vs M12-lag1 | 89.95 | +0.05 [-0.02, +0.02] | -0.00 [-0.01, +0.01] | 1.000 [1.000, 1.000] | no | yes | full London, Config A (primary) |
| AV-P6 | 0.9 | M12-lag2 vs M12-lag1 | 89.91 | +0.08 [-0.04, +0.03] | -0.05 [-0.06, -0.03] | 1.003 [1.003, 1.004] | no | yes | full London, Config A (primary) |
| C2N | 0.9 | M12-lag2 vs M12-lag1 | 89.97 | +0.01 [-0.01, +0.02] | -0.01 [-0.04, +0.01] | 1.000 [1.000, 1.000] | no | yes | original 200 (Config B) |
| F03 | 0.9 | M12-lag2 vs M12-lag1 | 90.00 | +0.05 [-0.10, -0.00] | -0.05 [-0.10, +0.00] | 1.003 [1.003, 1.003] | no | yes | original 200 (Config B) |
| F07a | 0.9 | M12-lag2 vs M12-lag1 | 89.97 | +0.03 [-0.04, +0.01] | -0.01 [-0.03, +0.06] | 1.000 [1.000, 1.001] | no | yes | original 200 (Config B) |
| AV-P6 | 0.9 | M12-lag2 vs M12-lag1 | 89.95 | +0.07 [-0.06, +0.04] | -0.03 [-0.11, +0.01] | 1.002 [1.002, 1.003] | no | yes | original 200 (Config B) |
| C2N | 0.9 | M03-lag2 vs M03-lag1 | 89.91 | +0.03 [-0.00, +0.02] | +0.00 [-0.00, +0.02] | 1.000 [1.000, 1.000] | no | yes | full London, Config A (primary) |
| F03 | 0.9 | M03-lag2 vs M03-lag1 | 89.91 | +0.07 [-0.04, +0.03] | +0.07 [+0.04, +0.11] | 1.004 [1.004, 1.004] | no | yes | full London, Config A (primary) |
| F07a | 0.9 | M03-lag2 vs M03-lag1 | 89.78 | +0.08 [-0.01, +0.05] | +0.04 [+0.02, +0.06] | 1.002 [1.002, 1.002] | no | yes | full London, Config A (primary) |
| AV-P6 | 0.9 | M03-lag2 vs M03-lag1 | 89.79 | +0.07 [-0.01, +0.05] | +0.04 [+0.03, +0.07] | 1.002 [1.002, 1.002] | no | yes | full London, Config A (primary) |
| C2N | 0.9 | M03-lag2 vs M03-lag1 | 89.93 | +0.03 [-0.00, +0.02] | +0.01 [-0.01, +0.06] | 1.000 [1.000, 1.000] | no | yes | original 200 (Config B) |
| F03 | 0.9 | M03-lag2 vs M03-lag1 | 89.92 | +0.06 [-0.05, +0.03] | +0.05 [-0.03, +0.11] | 1.003 [1.003, 1.003] | no | yes | original 200 (Config B) |
| F07a | 0.9 | M03-lag2 vs M03-lag1 | 89.66 | +0.08 [-0.02, +0.06] | +0.07 [+0.01, +0.11] | 1.003 [1.002, 1.003] | no | yes | original 200 (Config B) |
| AV-P6 | 0.9 | M03-lag2 vs M03-lag1 | 89.81 | +0.08 [-0.03, +0.04] | +0.05 [-0.01, +0.08] | 1.003 [1.002, 1.003] | no | yes | original 200 (Config B) |
| C2N | 0.9 | M12-lag2sel vs M03-lag2sel | 89.93 | +0.23 [+0.26, +0.31] | -0.35 [-0.51, -0.32] | 0.998 [0.998, 0.998] | no | no | full London, Config A (primary) |
| F03 | 0.9 | M12-lag2sel vs M03-lag2sel | 89.99 | -0.23 [-0.23, -0.05] | -4.38 [-4.93, -3.63] | 0.969 [0.967, 0.974] | yes | no | full London, Config A (primary) |
| F07a | 0.9 | M12-lag2sel vs M03-lag2sel | 89.95 | -0.68 [-0.52, -0.08] | -3.52 [-3.66, -3.29] | 0.892 [0.891, 0.893] | yes | no | full London, Config A (primary) |
| AV-P6 | 0.9 | M12-lag2sel vs M03-lag2sel | 89.93 | -0.29 [-0.32, -0.19] | -3.34 [-3.85, -2.99] | 0.976 [0.974, 0.979] | yes | no | full London, Config A (primary) |
| C2N | 0.9 | M12-lag2sel vs M03-lag2sel | 89.96 | +0.06 [+0.03, +0.14] | -0.19 [-0.38, -0.14] | 1.000 [0.999, 1.000] | no | no | original 200 (Config B) |
| F03 | 0.9 | M12-lag2sel vs M03-lag2sel | 90.04 | -0.24 [-0.23, +0.05] | -4.52 [-5.41, -3.31] | 0.955 [0.949, 0.959] | yes | no | original 200 (Config B) |
| F07a | 0.9 | M12-lag2sel vs M03-lag2sel | 89.97 | -0.66 [-0.54, +0.15] | -3.83 [-4.28, -3.35] | 0.891 [0.889, 0.895] | yes | no | original 200 (Config B) |
| AV-P6 | 0.9 | M12-lag2sel vs M03-lag2sel | 89.95 | -0.31 [-0.32, -0.10] | -3.14 [-3.96, -2.49] | 0.968 [0.965, 0.970] | yes | no | original 200 (Config B) |
| C2N | 0.9 | M12-lag2 vs M03-lag2 | 89.93 | +0.17 [+0.20, +0.24] | -0.37 [-0.55, -0.35] | 0.998 [0.998, 0.998] | no | no | full London, Config A (primary) |
| F03 | 0.9 | M12-lag2 vs M03-lag2 | 89.96 | -0.22 [-0.21, -0.03] | -4.53 [-5.08, -3.81] | 0.968 [0.967, 0.972] | yes | no | full London, Config A (primary) |
| F07a | 0.9 | M12-lag2 vs M03-lag2 | 89.95 | -0.56 [-0.38, +0.07] | -3.46 [-3.60, -3.22] | 0.891 [0.890, 0.892] | yes | no | full London, Config A (primary) |
| AV-P6 | 0.9 | M12-lag2 vs M03-lag2 | 89.91 | -0.27 [-0.28, -0.15] | -3.38 [-3.88, -3.14] | 0.975 [0.974, 0.978] | yes | no | full London, Config A (primary) |
| C2N | 0.9 | M12-lag2 vs M03-lag2 | 89.97 | +0.16 [+0.16, +0.27] | -0.18 [-0.38, -0.13] | 1.000 [0.999, 1.000] | no | no | original 200 (Config B) |
| F03 | 0.9 | M12-lag2 vs M03-lag2 | 90.00 | -0.27 [-0.28, +0.02] | -4.64 [-5.56, -3.49] | 0.955 [0.950, 0.958] | yes | no | original 200 (Config B) |
| F07a | 0.9 | M12-lag2 vs M03-lag2 | 89.97 | -0.60 [-0.47, +0.22] | -3.79 [-4.25, -3.30] | 0.890 [0.888, 0.893] | yes | no | original 200 (Config B) |
| AV-P6 | 0.9 | M12-lag2 vs M03-lag2 | 89.95 | -0.23 [-0.23, +0.01] | -3.15 [-3.97, -2.50] | 0.967 [0.964, 0.969] | yes | no | original 200 (Config B) |
| C2N | 0.9 | M04-lag2 vs M04-lag1 | 89.78 | +0.05 [-0.04, +0.02] | -0.05 [-0.07, -0.03] | 1.001 [1.001, 1.001] | no | yes | full London, Config A (primary) |
| C2N | 0.9 | M04-lag2 vs M04-lag1 | 89.81 | +0.06 [-0.08, +0.05] | -0.04 [-0.07, +0.01] | 1.001 [1.000, 1.001] | no | yes | original 200 (Config B) |
