### T08. Model-disagreement ablation (90 %)

Ablation backbones fixed in the design (F03, F07a, AV-P6, C2N, TFN). y = forecast level, u = historical residual scale, d = disagreement (SD of the 7 P6 point forecasts), nu = native FM width. Estimates with 95 % basic block-bootstrap CIs.

| source | dataset | backbone | contrast | meaning | dRMSCE pp | dSCE_max pp | IS ratio | met | IS harm |
|---|---|---|---|---|---|---|---|---|---|
| confirmatory | ausgrid | AV-P6 | L-d+B vs L-u+B | d instead of scale | -0.24 [-0.42, -0.13] | -5.69 [-6.21, -5.42] | 1.011 [0.995, 1.019] | False | False |
| confirmatory | ausgrid | C2N | L-d+B vs L-u+B | d instead of scale | +0.06 [+0.02, +0.15] | -0.58 [-1.05, -0.50] | 1.006 [0.998, 1.011] | False | False |
| confirmatory | ausgrid | F03 | L-d+B vs L-u+B | d instead of scale | -0.41 [-0.67, -0.28] | -7.38 [-8.28, -7.01] | 1.004 [0.993, 1.011] | False | False |
| confirmatory | ausgrid | F07a | L-d+B vs L-u+B | d instead of scale | -0.16 [-0.33, -0.03] | -4.54 [-5.01, -4.22] | 1.011 [0.994, 1.020] | False | False |
| confirmatory | ausgrid | TFN | L-d+B vs L-u+B | d instead of scale | +0.01 [-0.01, +0.08] | -2.91 [-3.15, -2.67] | 0.997 [0.988, 1.003] | True | False |
| confirmatory | london | AV-P6 | L-d+B vs L-u+B | d instead of scale | -0.04 [-0.13, -0.00] | -2.91 [-3.08, -2.75] | 1.005 [1.003, 1.007] | True | True |
| confirmatory | london | C2N | L-d+B vs L-u+B | d instead of scale | -0.12 [-0.18, -0.13] | +0.05 [+0.02, +0.16] | 1.000 [1.000, 1.001] | False | True |
| confirmatory | london | F03 | L-d+B vs L-u+B | d instead of scale | -0.09 [-0.16, +0.00] | -4.88 [-5.01, -4.63] | 1.001 [0.999, 1.003] | True | False |
| confirmatory | london | F07a | L-d+B vs L-u+B | d instead of scale | -0.01 [-0.05, +0.06] | -2.55 [-2.65, -2.48] | 0.999 [0.998, 1.000] | True | False |
| confirmatory | london | TFN | L-d+B vs L-u+B | d instead of scale | +0.07 [+0.06, +0.13] | -1.80 [-1.87, -1.67] | 0.997 [0.996, 0.998] | True | False |
| confirmatory | ausgrid | AV-P6 | L-yd+B vs A1+B | add d to level | -0.06 [-0.10, -0.02] | -1.54 [-1.82, -1.47] | 1.001 [0.998, 1.002] | True | False |
| confirmatory | ausgrid | C2N | L-yd+B vs A1+B | add d to level | +0.07 [+0.03, +0.10] | -0.24 [-0.42, -0.12] | 1.000 [0.996, 1.002] | False | False |
| confirmatory | ausgrid | F03 | L-yd+B vs A1+B | add d to level | -0.07 [-0.10, +0.01] | -1.56 [-1.73, -0.95] | 0.996 [0.994, 0.998] | True | False |
| confirmatory | ausgrid | F07a | L-yd+B vs A1+B | add d to level | -0.01 [-0.07, +0.03] | -1.06 [-1.31, -0.90] | 1.001 [0.996, 1.003] | True | False |
| confirmatory | ausgrid | TFN | L-yd+B vs A1+B | add d to level | +0.04 [+0.00, +0.10] | -1.92 [-2.54, -1.80] | 0.992 [0.987, 0.995] | True | False |
| confirmatory | london | AV-P6 | L-yd+B vs A1+B | add d to level | -0.04 [-0.07, -0.01] | -0.61 [-0.67, -0.53] | 1.001 [1.000, 1.001] | False | True |
| confirmatory | london | C2N | L-yd+B vs A1+B | add d to level | +0.10 [+0.08, +0.13] | -0.19 [-0.35, -0.12] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F03 | L-yd+B vs A1+B | add d to level | -0.03 [-0.09, +0.00] | -1.04 [-1.11, -0.90] | 0.999 [0.999, 1.000] | True | False |
| confirmatory | london | F07a | L-yd+B vs A1+B | add d to level | -0.01 [-0.04, +0.01] | -0.26 [-0.28, -0.14] | 1.003 [1.002, 1.003] | False | True |
| confirmatory | london | TFN | L-yd+B vs A1+B | add d to level | -0.01 [-0.03, +0.02] | -0.97 [-1.25, -0.87] | 0.996 [0.996, 0.998] | False | False |
| confirmatory | ausgrid | AV-P6 | L-yud+B vs L-yu+B | add d to (level, scale) | -0.14 [-0.18, -0.05] | -3.08 [-3.48, -2.87] | 0.992 [0.990, 0.993] | True | False |
| confirmatory | ausgrid | C2N | L-yud+B vs L-yu+B | add d to (level, scale) | +0.15 [+0.14, +0.25] | -0.42 [-0.71, -0.28] | 0.998 [0.996, 0.999] | False | False |
| confirmatory | ausgrid | F03 | L-yud+B vs L-yu+B | add d to (level, scale) | -0.07 [-0.13, -0.03] | -1.28 [-1.39, -1.02] | 1.012 [1.011, 1.014] | False | True |
| confirmatory | ausgrid | F07a | L-yud+B vs L-yu+B | add d to (level, scale) | -0.12 [-0.18, -0.05] | -2.14 [-2.41, -1.97] | 0.993 [0.990, 0.995] | True | False |
| confirmatory | ausgrid | TFN | L-yud+B vs L-yu+B | add d to (level, scale) | -0.01 [-0.04, +0.06] | -1.97 [-2.51, -1.77] | 0.986 [0.983, 0.988] | True | False |
| confirmatory | london | AV-P6 | L-yud+B vs L-yu+B | add d to (level, scale) | -0.07 [-0.09, +0.00] | -1.86 [-1.94, -1.72] | 1.002 [1.001, 1.002] | True | True |
| confirmatory | london | C2N | L-yud+B vs L-yu+B | add d to (level, scale) | +0.01 [-0.01, +0.02] | -0.05 [-0.13, +0.04] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F03 | L-yud+B vs L-yu+B | add d to (level, scale) | -0.04 [-0.07, -0.01] | -2.13 [-2.21, -2.04] | 0.997 [0.996, 0.997] | True | False |
| confirmatory | london | F07a | L-yud+B vs L-yu+B | add d to (level, scale) | -0.05 [-0.10, +0.00] | -1.35 [-1.42, -1.27] | 1.003 [1.003, 1.004] | True | True |
| confirmatory | london | TFN | L-yud+B vs L-yu+B | add d to (level, scale) | -0.01 [-0.04, +0.03] | -1.02 [-1.14, -0.89] | 0.999 [0.998, 1.000] | True | False |
| confirmatory | ausgrid | C2N | L-nud+B vs L-nu+B | add d to native width | +0.08 [+0.08, +0.15] | -0.61 [-0.91, -0.51] | 0.995 [0.992, 0.997] | False | False |
| confirmatory | ausgrid | F07a | L-nud+B vs L-nu+B | add d to native width | +0.04 [-0.02, +0.08] | -0.55 [-0.80, -0.38] | 0.999 [0.996, 1.000] | False | False |
| confirmatory | ausgrid | TFN | L-nud+B vs L-nu+B | add d to native width | +0.05 [+0.04, +0.12] | -2.93 [-3.25, -2.74] | 0.986 [0.983, 0.988] | True | False |
| confirmatory | london | C2N | L-nud+B vs L-nu+B | add d to native width | +0.06 [+0.05, +0.10] | -0.01 [-0.14, +0.06] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F07a | L-nud+B vs L-nu+B | add d to native width | +0.00 [-0.03, +0.02] | -0.52 [-0.59, -0.46] | 1.001 [1.001, 1.001] | False | True |
| confirmatory | london | TFN | L-nud+B vs L-nu+B | add d to native width | +0.01 [-0.01, +0.05] | -1.49 [-1.59, -1.38] | 0.997 [0.996, 0.998] | True | False |
| confirmatory | ausgrid | C2N | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | +0.08 [+0.07, +0.15] | -0.48 [-0.79, -0.39] | 0.997 [0.995, 0.998] | False | False |
| confirmatory | ausgrid | F07a | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.01 [-0.04, +0.06] | -1.14 [-1.35, -1.06] | 0.996 [0.994, 0.998] | True | False |
| confirmatory | ausgrid | TFN | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | +0.03 [+0.01, +0.09] | -1.49 [-1.72, -1.34] | 0.990 [0.987, 0.992] | True | False |
| confirmatory | london | C2N | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.01 [-0.04, -0.00] | +0.03 [-0.01, +0.14] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F07a | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.06 [-0.08, +0.03] | -1.20 [-1.28, -1.09] | 0.991 [0.991, 0.992] | True | False |
| confirmatory | london | TFN | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.02 [-0.03, +0.01] | -0.90 [-0.96, -0.80] | 0.999 [0.998, 0.999] | False | False |
| confirmatory | ausgrid | AV-P6 | L-yud vs L-yu | add d, no Layer B | -0.23 [-0.28, -0.12] | -2.48 [-2.72, -1.74] | 0.992 [0.990, 0.994] | True | False |
| confirmatory | ausgrid | C2N | L-yud vs L-yu | add d, no Layer B | +0.03 [-0.01, +0.09] | -0.42 [-0.76, -0.28] | 0.998 [0.996, 0.999] | False | False |
| confirmatory | ausgrid | F03 | L-yud vs L-yu | add d, no Layer B | -0.63 [-0.79, -0.61] | -1.40 [-1.51, -1.08] | 1.011 [1.010, 1.013] | False | True |
| confirmatory | ausgrid | F07a | L-yud vs L-yu | add d, no Layer B | -0.31 [-0.38, -0.27] | -1.90 [-1.96, -1.42] | 0.992 [0.989, 0.994] | True | False |
| confirmatory | ausgrid | TFN | L-yud vs L-yu | add d, no Layer B | -0.24 [-0.31, -0.10] | -2.01 [-2.74, -1.66] | 0.986 [0.983, 0.988] | True | False |
| confirmatory | london | AV-P6 | L-yud vs L-yu | add d, no Layer B | -0.19 [-0.21, -0.12] | -1.41 [-1.48, -0.94] | 1.001 [1.000, 1.002] | True | True |
| confirmatory | london | C2N | L-yud vs L-yu | add d, no Layer B | +0.02 [+0.00, +0.04] | +0.00 [-0.03, +0.16] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F03 | L-yud vs L-yu | add d, no Layer B | -0.23 [-0.30, -0.19] | -1.70 [-1.78, -1.10] | 0.997 [0.997, 0.998] | True | False |
| confirmatory | london | F07a | L-yud vs L-yu | add d, no Layer B | -0.27 [-0.35, -0.24] | -1.08 [-1.14, -0.71] | 1.002 [1.002, 1.003] | True | True |
| confirmatory | london | TFN | L-yud vs L-yu | add d, no Layer B | -0.15 [-0.24, -0.07] | -1.18 [-1.40, -1.03] | 0.998 [0.998, 0.999] | True | False |
| confirmatory | ausgrid | AV-P6 | L-yd vs A1 | add d to level, no Layer B | -0.02 [-0.06, +0.04] | -1.61 [-1.96, -1.57] | 1.001 [0.998, 1.003] | True | False |
| confirmatory | ausgrid | C2N | L-yd vs A1 | add d to level, no Layer B | -0.02 [-0.07, -0.01] | -0.21 [-0.33, +0.00] | 1.000 [0.996, 1.002] | False | False |
| confirmatory | ausgrid | F03 | L-yd vs A1 | add d to level, no Layer B | -0.28 [-0.36, -0.23] | -2.09 [-2.34, -2.01] | 0.994 [0.992, 0.996] | True | False |
| confirmatory | ausgrid | F07a | L-yd vs A1 | add d to level, no Layer B | -0.03 [-0.09, +0.01] | -1.23 [-1.63, -1.17] | 1.001 [0.996, 1.004] | True | False |
| confirmatory | ausgrid | TFN | L-yd vs A1 | add d to level, no Layer B | -0.21 [-0.27, -0.12] | -2.00 [-2.78, -1.82] | 0.991 [0.985, 0.993] | True | False |
| confirmatory | london | AV-P6 | L-yd vs A1 | add d to level, no Layer B | -0.17 [-0.20, -0.14] | -0.62 [-0.67, -0.54] | 1.000 [1.000, 1.001] | False | False |
| confirmatory | london | C2N | L-yd vs A1 | add d to level, no Layer B | +0.01 [-0.01, +0.02] | -0.11 [-0.16, +0.05] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F03 | L-yd vs A1 | add d to level, no Layer B | -0.41 [-0.54, -0.37] | -1.40 [-1.48, -1.30] | 0.998 [0.998, 0.999] | True | False |
| confirmatory | london | F07a | L-yd vs A1 | add d to level, no Layer B | -0.20 [-0.26, -0.19] | -0.52 [-0.73, -0.48] | 1.001 [1.001, 1.002] | False | True |
| confirmatory | london | TFN | L-yd vs A1 | add d to level, no Layer B | -0.30 [-0.43, -0.08] | -1.37 [-1.84, -1.15] | 0.996 [0.995, 0.998] | True | False |
| confirmatory | ausgrid | AV-P6 | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.25 [-0.29, +0.10] | -5.46 [-7.86, -4.32] | 0.971 [0.965, 0.976] | True | False |
| confirmatory | ausgrid | C2N | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.06 [-0.10, -0.03] | +0.20 [+0.07, +0.66] | 0.998 [0.997, 0.999] | False | False |
| confirmatory | ausgrid | F03 | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.09 [-0.06, +0.38] | -6.76 [-9.11, -5.16] | 0.949 [0.942, 0.956] | True | False |
| confirmatory | ausgrid | F07a | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.18 [-0.22, +0.10] | -5.00 [-7.13, -4.29] | 0.970 [0.964, 0.975] | True | False |
| confirmatory | ausgrid | TFN | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.01 [-0.02, +0.05] | -1.54 [-1.70, -1.39] | 0.985 [0.981, 0.988] | True | False |
| confirmatory | london | AV-P6 | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.09 [-0.06, +0.11] | -2.92 [-3.64, -2.03] | 0.985 [0.982, 0.986] | True | False |
| confirmatory | london | C2N | S-fitd+B vs M03 | fitted scale with d vs global + B | +0.00 [-0.01, +0.03] | +0.29 [+0.18, +0.41] | 1.000 [1.000, 1.000] | False | False |
| confirmatory | london | F03 | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.20 [-0.17, +0.05] | -4.09 [-4.88, -3.01] | 0.973 [0.967, 0.977] | True | False |
| confirmatory | london | F07a | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.17 [-0.20, +0.06] | -3.70 [-4.14, -3.31] | 0.986 [0.984, 0.988] | True | False |
| confirmatory | london | TFN | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.04 [-0.06, -0.02] | -0.89 [-0.96, -0.81] | 0.996 [0.995, 0.996] | False | False |
| SSEN | ssen | AV-P6 | L-d+B vs L-u+B | d instead of scale | +0.04 [+0.02, +0.08] | -0.91 [-1.07, -0.84] | 1.005 [1.004, 1.005] | False | True |
| SSEN | ssen | C2N | L-d+B vs L-u+B | d instead of scale | -0.01 [-0.03, +0.00] | +0.01 [-0.08, +0.08] | 1.000 [1.000, 1.001] | False | True |
| SSEN | ssen | F03 | L-d+B vs L-u+B | d instead of scale | -0.09 [-0.19, -0.05] | -3.47 [-3.71, -3.33] | 1.001 [1.000, 1.001] | True | False |
| SSEN | ssen | F07a | L-d+B vs L-u+B | d instead of scale | -0.07 [-0.14, -0.07] | -0.90 [-1.06, -0.76] | 1.003 [1.003, 1.004] | False | True |
| SSEN | ssen | TFN | L-d+B vs L-u+B | d instead of scale | +0.09 [+0.08, +0.15] | -0.63 [-0.86, -0.57] | 1.001 [1.000, 1.001] | False | True |
| SSEN | ssen | AV-P6 | L-yd+B vs A1+B | add d to level | -0.01 [-0.02, +0.01] | -0.15 [-0.20, +0.04] | 1.001 [1.000, 1.001] | False | True |
| SSEN | ssen | C2N | L-yd+B vs A1+B | add d to level | +0.02 [+0.02, +0.04] | -0.03 [-0.15, +0.08] | 0.999 [0.999, 0.999] | False | False |
| SSEN | ssen | F03 | L-yd+B vs A1+B | add d to level | +0.00 [-0.04, +0.08] | -2.16 [-2.41, -1.95] | 0.997 [0.996, 0.998] | True | False |
| SSEN | ssen | F07a | L-yd+B vs A1+B | add d to level | +0.04 [+0.03, +0.11] | -0.16 [-0.50, -0.11] | 0.999 [0.998, 0.999] | False | False |
| SSEN | ssen | TFN | L-yd+B vs A1+B | add d to level | +0.02 [+0.00, +0.06] | -0.80 [-1.10, -0.75] | 1.000 [0.999, 1.000] | False | False |
| SSEN | ssen | AV-P6 | L-yud+B vs L-yu+B | add d to (level, scale) | -0.04 [-0.06, -0.01] | -0.67 [-1.04, -0.45] | 1.003 [1.002, 1.003] | False | True |
| SSEN | ssen | C2N | L-yud+B vs L-yu+B | add d to (level, scale) | +0.01 [-0.00, +0.02] | +0.04 [-0.02, +0.14] | 1.000 [1.000, 1.000] | False | False |
| SSEN | ssen | F03 | L-yud+B vs L-yu+B | add d to (level, scale) | +0.19 [+0.21, +0.35] | -2.41 [-2.65, -2.18] | 0.999 [0.998, 1.000] | True | False |
| SSEN | ssen | F07a | L-yud+B vs L-yu+B | add d to (level, scale) | -0.01 [-0.03, +0.02] | -0.49 [-0.95, -0.38] | 1.003 [1.002, 1.003] | False | True |
| SSEN | ssen | TFN | L-yud+B vs L-yu+B | add d to (level, scale) | -0.11 [-0.14, -0.09] | -0.43 [-0.70, -0.39] | 1.001 [1.000, 1.001] | False | True |
| SSEN | ssen | C2N | L-nud+B vs L-nu+B | add d to native width | +0.02 [-0.00, +0.03] | -0.18 [-0.47, -0.12] | 0.999 [0.998, 0.999] | False | False |
| SSEN | ssen | F07a | L-nud+B vs L-nu+B | add d to native width | +0.05 [+0.04, +0.09] | +0.11 [+0.04, +0.25] | 1.000 [0.999, 1.000] | False | False |
| SSEN | ssen | TFN | L-nud+B vs L-nu+B | add d to native width | +0.01 [-0.00, +0.03] | -0.66 [-0.82, -0.63] | 0.999 [0.999, 0.999] | False | False |
| SSEN | ssen | C2N | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.02 [-0.04, -0.01] | +0.04 [-0.03, +0.16] | 1.000 [1.000, 1.000] | False | False |
| SSEN | ssen | F07a | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | -0.03 [-0.07, -0.01] | -0.40 [-0.83, -0.36] | 1.006 [1.005, 1.006] | False | True |
| SSEN | ssen | TFN | L-yunud+B vs L-yunu+B | add d to (level, scale, native width) | +0.00 [-0.00, +0.04] | -0.57 [-0.87, -0.51] | 1.001 [1.000, 1.001] | False | True |
| SSEN | ssen | AV-P6 | L-yud vs L-yu | add d, no Layer B | -0.19 [-0.25, -0.19] | -0.96 [-1.04, -0.81] | 1.002 [1.001, 1.002] | False | True |
| SSEN | ssen | C2N | L-yud vs L-yu | add d, no Layer B | +0.00 [-0.01, +0.01] | +0.04 [+0.01, +0.17] | 1.000 [1.000, 1.000] | False | False |
| SSEN | ssen | F03 | L-yud vs L-yu | add d, no Layer B | -0.38 [-0.52, -0.35] | -3.26 [-3.99, -3.12] | 0.999 [0.998, 1.000] | True | False |
| SSEN | ssen | F07a | L-yud vs L-yu | add d, no Layer B | -0.14 [-0.19, -0.12] | -0.82 [-0.94, -0.74] | 1.002 [1.002, 1.003] | False | True |
| SSEN | ssen | TFN | L-yud vs L-yu | add d, no Layer B | -0.04 [-0.08, -0.02] | -0.44 [-0.71, -0.34] | 1.001 [1.000, 1.001] | False | True |
| SSEN | ssen | AV-P6 | L-yd vs A1 | add d to level, no Layer B | -0.04 [-0.07, -0.01] | -0.28 [-0.45, -0.22] | 1.000 [1.000, 1.000] | False | True |
| SSEN | ssen | C2N | L-yd vs A1 | add d to level, no Layer B | -0.01 [-0.03, -0.01] | -0.13 [-0.33, -0.05] | 0.999 [0.999, 0.999] | False | False |
| SSEN | ssen | F03 | L-yd vs A1 | add d to level, no Layer B | -0.00 [-0.03, +0.08] | -2.66 [-3.47, -2.47] | 0.997 [0.996, 0.997] | True | False |
| SSEN | ssen | F07a | L-yd vs A1 | add d to level, no Layer B | +0.01 [-0.01, +0.05] | -0.12 [-0.49, -0.02] | 0.999 [0.999, 0.999] | False | False |
| SSEN | ssen | TFN | L-yd vs A1 | add d to level, no Layer B | -0.02 [-0.05, +0.02] | -0.91 [-1.18, -0.82] | 0.999 [0.999, 1.000] | False | False |
| SSEN | ssen | AV-P6 | S-fitd+B vs M03 | fitted scale with d vs global + B | +0.10 [+0.11, +0.25] | -0.49 [-1.34, -0.09] | 0.993 [0.993, 0.994] | False | False |
| SSEN | ssen | C2N | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.02 [-0.04, -0.00] | -0.05 [-0.12, -0.04] | 1.000 [1.000, 1.001] | False | True |
| SSEN | ssen | F03 | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.12 [-0.13, +0.03] | -3.47 [-4.59, -2.69] | 0.979 [0.978, 0.980] | True | False |
| SSEN | ssen | F07a | S-fitd+B vs M03 | fitted scale with d vs global + B | +0.09 [+0.10, +0.18] | -0.48 [-0.91, -0.16] | 0.995 [0.994, 0.995] | False | False |
| SSEN | ssen | TFN | S-fitd+B vs M03 | fitted scale with d vs global + B | -0.03 [-0.05, -0.01] | -0.40 [-0.60, -0.36] | 1.000 [1.000, 1.000] | False | False |
