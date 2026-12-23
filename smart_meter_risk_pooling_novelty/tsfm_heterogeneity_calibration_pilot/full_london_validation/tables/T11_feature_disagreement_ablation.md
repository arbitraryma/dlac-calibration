### T11. Feature and disagreement ablations (90 %)

y = forecast level, u = historical residual scale, d = disagreement (SD of the 7 P6 point forecasts), nu = native FM width. Ablation backbones fixed in the design (F03, F07a, AV-P6, C2N, TFN).

| source | backbone | contrast | meaning | dRMSCE pp | dSCE_max pp | IS ratio | IS CI | met | IS harm |
|---|---|---|---|---|---|---|---|---|---|
| full London, Config A (primary) | C2N | L-yud+B vs L-yu+B | adds d to (level, scale), with B | +0.03 | +0.01 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.02 | -1.36 | 0.996 | [0.995, 0.996] | yes | no |
| full London, Config A (primary) | F03 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.02 | -2.24 | 0.999 | [0.998, 0.999] | yes | no |
| full London, Config A (primary) | F07a | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.03 | -1.46 | 0.998 | [0.998, 0.999] | yes | no |
| full London, Config A (primary) | AV-P6 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.06 | -2.03 | 0.997 | [0.997, 0.997] | yes | no |
| full London, Config A (primary) | C2N | L-yd+B vs A1+B | adds d to level, with B | +0.00 | -0.28 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -1.16 | 0.995 | [0.995, 0.996] | yes | no |
| full London, Config A (primary) | F03 | L-yd+B vs A1+B | adds d to level, with B | +0.01 | -2.36 | 0.992 | [0.991, 0.993] | yes | no |
| full London, Config A (primary) | F07a | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.85 | 0.999 | [0.998, 1.000] | no | no |
| full London, Config A (primary) | AV-P6 | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.69 | 1.001 | [1.001, 1.001] | no | yes |
| full London, Config A (primary) | C2N | L-d+B vs L-u+B | d vs scale alone, with B | -0.02 | -0.02 | 1.000 | [1.000, 1.001] | no | no |
| full London, Config A (primary) | TFN | L-d+B vs L-u+B | d vs scale alone, with B | +0.01 | -2.15 | 0.997 | [0.996, 0.998] | yes | no |
| full London, Config A (primary) | F03 | L-d+B vs L-u+B | d vs scale alone, with B | -0.11 | -4.99 | 1.006 | [1.004, 1.007] | yes | yes |
| full London, Config A (primary) | F07a | L-d+B vs L-u+B | d vs scale alone, with B | -0.01 | -2.95 | 1.000 | [1.000, 1.002] | yes | no |
| full London, Config A (primary) | AV-P6 | L-d+B vs L-u+B | d vs scale alone, with B | -0.06 | -2.93 | 1.006 | [1.005, 1.008] | yes | yes |
| full London, Config A (primary) | C2N | L-nud+B vs L-nu+B | adds d to native width, with B | -0.00 | -0.17 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-nud+B vs L-nu+B | adds d to native width, with B | +0.04 | -1.93 | 0.995 | [0.994, 0.997] | yes | no |
| full London, Config A (primary) | F07a | L-nud+B vs L-nu+B | adds d to native width, with B | -0.00 | -0.53 | 1.000 | [1.000, 1.001] | no | no |
| full London, Config A (primary) | C2N | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.00 | -0.08 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.02 | -1.35 | 0.997 | [0.996, 0.997] | yes | no |
| full London, Config A (primary) | F07a | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.01 | -0.85 | 0.993 | [0.992, 0.993] | no | no |
| full London, Config A (primary) | C2N | L-yud vs L-yu | adds d, without B | +0.01 | -0.07 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yud vs L-yu | adds d, without B | -0.03 | -1.33 | 0.995 | [0.995, 0.996] | yes | no |
| full London, Config A (primary) | F03 | L-yud vs L-yu | adds d, without B | -0.35 | -1.91 | 0.999 | [0.999, 1.000] | yes | no |
| full London, Config A (primary) | F07a | L-yud vs L-yu | adds d, without B | -0.14 | -1.31 | 0.997 | [0.997, 0.998] | yes | no |
| full London, Config A (primary) | AV-P6 | L-yud vs L-yu | adds d, without B | -0.15 | -1.64 | 0.997 | [0.997, 0.998] | yes | no |
| full London, Config A (primary) | C2N | L-yd vs A1 | adds d to level, without B | -0.00 | -0.29 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yd vs A1 | adds d to level, without B | +0.00 | -1.14 | 0.995 | [0.995, 0.996] | yes | no |
| full London, Config A (primary) | F03 | L-yd vs A1 | adds d to level, without B | -0.07 | -2.24 | 0.994 | [0.994, 0.995] | yes | no |
| full London, Config A (primary) | F07a | L-yd vs A1 | adds d to level, without B | -0.02 | -0.82 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | AV-P6 | L-yd vs A1 | adds d to level, without B | -0.13 | -0.69 | 1.001 | [1.000, 1.002] | no | yes |
| full London, Config A (primary) | C2N | L-nud vs L-nu | adds d to native width, without B | -0.02 | -0.22 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-nud vs L-nu | adds d to native width, without B | -0.00 | -2.03 | 0.995 | [0.994, 0.997] | yes | no |
| full London, Config A (primary) | F07a | L-nud vs L-nu | adds d to native width, without B | -0.06 | -0.54 | 1.000 | [1.000, 1.001] | no | no |
| full London, Config A (primary) | C2N | L-yunud vs L-yunu | adds d to all, without B | +0.03 | -0.03 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config A (primary) | TFN | L-yunud vs L-yunu | adds d to all, without B | -0.05 | -1.14 | 0.997 | [0.996, 0.997] | yes | no |
| full London, Config A (primary) | F07a | L-yunud vs L-yunu | adds d to all, without B | +0.00 | -0.82 | 0.992 | [0.992, 0.993] | no | no |
| full London, Config A (primary) | C2N | M12 vs L-yunu+B | M12 vs full state without d | +0.13 | -0.03 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config A (primary) | TFN | M12 vs L-yunu+B | M12 vs full state without d | +0.01 | -1.66 | 1.001 | [1.000, 1.003] | yes | no |
| full London, Config A (primary) | F07a | M12 vs L-yunu+B | M12 vs full state without d | -0.25 | -1.33 | 0.936 | [0.935, 0.937] | yes | no |
| full London, Config A (primary) | C2N | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.12 | +0.03 | 0.999 | [0.999, 0.999] | no | no |
| full London, Config A (primary) | TFN | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.00 | -1.48 | 0.998 | [0.997, 1.000] | yes | no |
| full London, Config A (primary) | F03 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.16 | -3.42 | 1.004 | [1.002, 1.008] | yes | yes |
| full London, Config A (primary) | F07a | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.35 | -1.99 | 0.931 | [0.930, 0.932] | yes | no |
| full London, Config A (primary) | AV-P6 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.13 | -2.14 | 1.017 | [1.015, 1.020] | no | yes |
| full London, Config A (primary) | C2N | M12 vs A1+B | kernel state vs level-only + B | +0.14 | -0.33 | 0.998 | [0.998, 0.999] | no | no |
| full London, Config A (primary) | TFN | M12 vs A1+B | kernel state vs level-only + B | +0.03 | -1.35 | 0.992 | [0.991, 0.994] | yes | no |
| full London, Config A (primary) | F01 | M12 vs A1+B | kernel state vs level-only + B | -0.02 | -3.19 | 0.971 | [0.968, 0.977] | yes | no |
| full London, Config A (primary) | F03 | M12 vs A1+B | kernel state vs level-only + B | -0.12 | -2.18 | 0.983 | [0.981, 0.986] | yes | no |
| full London, Config A (primary) | F05 | M12 vs A1+B | kernel state vs level-only + B | +0.52 | -0.74 | 1.209 | [1.156, 1.282] | no | yes |
| full London, Config A (primary) | F07a | M12 vs A1+B | kernel state vs level-only + B | -0.46 | -1.40 | 0.908 | [0.907, 0.910] | yes | no |
| full London, Config A (primary) | F07m | M12 vs A1+B | kernel state vs level-only + B | -0.37 | -0.08 | 0.904 | [0.903, 0.907] | yes | no |
| full London, Config A (primary) | F08 | M12 vs A1+B | kernel state vs level-only + B | -0.34 | -1.33 | 0.941 | [0.939, 0.943] | yes | no |
| full London, Config A (primary) | AV-P0 | M12 vs A1+B | kernel state vs level-only + B | -0.24 | -2.53 | 0.998 | [0.995, 1.004] | yes | no |
| full London, Config A (primary) | AV-P3 | M12 vs A1+B | kernel state vs level-only + B | -0.22 | -0.64 | 0.983 | [0.982, 0.985] | yes | no |
| full London, Config A (primary) | AV-P6 | M12 vs A1+B | kernel state vs level-only + B | -0.22 | -1.43 | 0.986 | [0.984, 0.989] | yes | no |
| full London, Config A (primary) | C2N | M12 vs CC+B | kernel vs linear conditional + B | +0.09 | -0.22 | 0.997 | [0.997, 0.998] | no | no |
| full London, Config A (primary) | TFN | M12 vs CC+B | kernel vs linear conditional + B | +0.04 | -0.96 | 0.992 | [0.990, 0.993] | no | no |
| full London, Config A (primary) | F01 | M12 vs CC+B | kernel vs linear conditional + B | -0.04 | -1.17 | 0.967 | [0.963, 0.971] | yes | no |
| full London, Config A (primary) | F03 | M12 vs CC+B | kernel vs linear conditional + B | -0.13 | -0.01 | 0.984 | [0.982, 0.987] | yes | no |
| full London, Config A (primary) | F05 | M12 vs CC+B | kernel vs linear conditional + B | +0.52 | +0.84 | 1.212 | [1.158, 1.286] | no | yes |
| full London, Config A (primary) | F07a | M12 vs CC+B | kernel vs linear conditional + B | -0.46 | +0.10 | 0.912 | [0.909, 0.914] | yes | no |
| full London, Config A (primary) | F07m | M12 vs CC+B | kernel vs linear conditional + B | -0.21 | +0.39 | 0.906 | [0.902, 0.909] | yes | no |
| full London, Config A (primary) | F08 | M12 vs CC+B | kernel vs linear conditional + B | -0.40 | -0.74 | 0.937 | [0.934, 0.940] | yes | no |
| full London, Config A (primary) | AV-P0 | M12 vs CC+B | kernel vs linear conditional + B | -0.21 | +0.04 | 1.000 | [0.997, 1.005] | no | no |
| full London, Config A (primary) | AV-P3 | M12 vs CC+B | kernel vs linear conditional + B | -0.22 | -0.38 | 0.981 | [0.980, 0.982] | yes | no |
| full London, Config A (primary) | AV-P6 | M12 vs CC+B | kernel vs linear conditional + B | -0.23 | -0.32 | 0.983 | [0.982, 0.986] | yes | no |
| full London, Config A (primary) | C2N | S-fitd+B vs M03 | scale fit on d + B vs global + B | +0.00 | +0.17 | 1.000 | [1.000, 1.001] | no | yes |
| full London, Config A (primary) | TFN | S-fitd+B vs M03 | scale fit on d + B vs global + B | +0.05 | -0.81 | 0.998 | [0.997, 0.999] | no | no |
| full London, Config A (primary) | F03 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.16 | -3.77 | 0.987 | [0.985, 0.992] | yes | no |
| full London, Config A (primary) | F07a | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.06 | -3.56 | 0.993 | [0.992, 0.995] | yes | no |
| full London, Config A (primary) | AV-P6 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.10 | -3.53 | 0.990 | [0.989, 0.993] | yes | no |
| full London, Config B (oracle temperature) | C2N | L-yud+B vs L-yu+B | adds d to (level, scale), with B | +0.03 | -0.01 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.02 | -1.40 | 0.995 | [0.995, 0.996] | yes | no |
| full London, Config B (oracle temperature) | F03 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.02 | -1.99 | 0.999 | [0.998, 0.999] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.03 | -1.49 | 0.998 | [0.998, 0.999] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.06 | -2.02 | 0.997 | [0.997, 0.997] | yes | no |
| full London, Config B (oracle temperature) | C2N | L-yd+B vs A1+B | adds d to level, with B | +0.00 | -0.26 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yd+B vs A1+B | adds d to level, with B | +0.00 | -1.47 | 0.999 | [0.998, 1.000] | yes | no |
| full London, Config B (oracle temperature) | F03 | L-yd+B vs A1+B | adds d to level, with B | -0.03 | -2.37 | 0.992 | [0.992, 0.993] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.85 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | AV-P6 | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.81 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config B (oracle temperature) | C2N | L-d+B vs L-u+B | d vs scale alone, with B | -0.02 | -0.09 | 1.000 | [1.000, 1.001] | no | no |
| full London, Config B (oracle temperature) | TFN | L-d+B vs L-u+B | d vs scale alone, with B | +0.01 | -2.19 | 0.997 | [0.996, 0.998] | yes | no |
| full London, Config B (oracle temperature) | F03 | L-d+B vs L-u+B | d vs scale alone, with B | -0.06 | -4.92 | 1.005 | [1.004, 1.007] | yes | yes |
| full London, Config B (oracle temperature) | F07a | L-d+B vs L-u+B | d vs scale alone, with B | -0.03 | -2.98 | 1.000 | [1.000, 1.002] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | L-d+B vs L-u+B | d vs scale alone, with B | -0.06 | -2.95 | 1.006 | [1.005, 1.007] | yes | yes |
| full London, Config B (oracle temperature) | C2N | L-nud+B vs L-nu+B | adds d to native width, with B | -0.00 | -0.17 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-nud+B vs L-nu+B | adds d to native width, with B | +0.04 | -1.98 | 0.995 | [0.994, 0.996] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-nud+B vs L-nu+B | adds d to native width, with B | -0.03 | -0.70 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | C2N | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | +0.03 | -0.06 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.03 | -1.26 | 0.998 | [0.997, 0.998] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.00 | -0.86 | 0.994 | [0.993, 0.994] | no | no |
| full London, Config B (oracle temperature) | C2N | L-yud vs L-yu | adds d, without B | +0.04 | -0.02 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yud vs L-yu | adds d, without B | -0.03 | -1.38 | 0.995 | [0.995, 0.996] | yes | no |
| full London, Config B (oracle temperature) | F03 | L-yud vs L-yu | adds d, without B | -0.26 | -1.79 | 0.999 | [0.998, 0.999] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yud vs L-yu | adds d, without B | -0.14 | -1.32 | 0.997 | [0.997, 0.998] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | L-yud vs L-yu | adds d, without B | -0.15 | -1.64 | 0.997 | [0.997, 0.998] | yes | no |
| full London, Config B (oracle temperature) | C2N | L-yd vs A1 | adds d to level, without B | -0.00 | -0.27 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yd vs A1 | adds d to level, without B | +0.07 | -1.32 | 0.999 | [0.998, 1.000] | yes | no |
| full London, Config B (oracle temperature) | F03 | L-yd vs A1 | adds d to level, without B | -0.08 | -2.20 | 0.994 | [0.994, 0.995] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yd vs A1 | adds d to level, without B | -0.02 | -0.81 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | AV-P6 | L-yd vs A1 | adds d to level, without B | -0.08 | -0.86 | 1.000 | [1.000, 1.001] | no | no |
| full London, Config B (oracle temperature) | C2N | L-nud vs L-nu | adds d to native width, without B | -0.02 | -0.21 | 0.999 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-nud vs L-nu | adds d to native width, without B | -0.01 | -2.08 | 0.995 | [0.994, 0.996] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-nud vs L-nu | adds d to native width, without B | -0.01 | -0.74 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | C2N | L-yunud vs L-yunu | adds d to all, without B | -0.00 | -0.09 | 1.000 | [1.000, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | L-yunud vs L-yunu | adds d to all, without B | -0.07 | -1.17 | 0.998 | [0.997, 0.998] | yes | no |
| full London, Config B (oracle temperature) | F07a | L-yunud vs L-yunu | adds d to all, without B | +0.01 | -0.85 | 0.993 | [0.993, 0.994] | no | no |
| full London, Config B (oracle temperature) | C2N | M12 vs L-yunu+B | M12 vs full state without d | +0.09 | -0.05 | 1.000 | [0.999, 1.000] | no | no |
| full London, Config B (oracle temperature) | TFN | M12 vs L-yunu+B | M12 vs full state without d | +0.02 | -1.69 | 1.001 | [1.000, 1.003] | yes | no |
| full London, Config B (oracle temperature) | F07a | M12 vs L-yunu+B | M12 vs full state without d | -0.25 | -1.37 | 0.936 | [0.935, 0.937] | yes | no |
| full London, Config B (oracle temperature) | C2N | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.09 | +0.04 | 0.999 | [0.998, 0.999] | no | no |
| full London, Config B (oracle temperature) | TFN | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.00 | -1.51 | 0.998 | [0.997, 1.000] | yes | no |
| full London, Config B (oracle temperature) | F03 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.18 | -3.77 | 0.997 | [0.995, 1.001] | yes | no |
| full London, Config B (oracle temperature) | F07a | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.35 | -2.01 | 0.931 | [0.930, 0.932] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.13 | -2.13 | 1.017 | [1.015, 1.020] | no | yes |
| full London, Config B (oracle temperature) | C2N | M12 vs A1+B | kernel state vs level-only + B | +0.11 | -0.32 | 0.998 | [0.998, 0.998] | no | no |
| full London, Config B (oracle temperature) | TFN | M12 vs A1+B | kernel state vs level-only + B | +0.03 | -1.39 | 0.992 | [0.991, 0.994] | yes | no |
| full London, Config B (oracle temperature) | F01 | M12 vs A1+B | kernel state vs level-only + B | -0.05 | -2.90 | 0.971 | [0.968, 0.977] | yes | no |
| full London, Config B (oracle temperature) | F03 | M12 vs A1+B | kernel state vs level-only + B | -0.18 | -2.38 | 0.980 | [0.979, 0.984] | yes | no |
| full London, Config B (oracle temperature) | F05 | M12 vs A1+B | kernel state vs level-only + B | +0.43 | -1.21 | 1.168 | [1.138, 1.222] | no | yes |
| full London, Config B (oracle temperature) | F06 | M12 vs A1+B | kernel state vs level-only + B | +0.09 | -1.24 | 0.974 | [0.972, 0.976] | yes | no |
| full London, Config B (oracle temperature) | F07a | M12 vs A1+B | kernel state vs level-only + B | -0.46 | -1.44 | 0.908 | [0.907, 0.910] | yes | no |
| full London, Config B (oracle temperature) | F08 | M12 vs A1+B | kernel state vs level-only + B | -0.33 | -1.33 | 0.942 | [0.940, 0.944] | yes | no |
| full London, Config B (oracle temperature) | AV-P0 | M12 vs A1+B | kernel state vs level-only + B | -0.24 | -2.56 | 0.997 | [0.995, 1.003] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | M12 vs A1+B | kernel state vs level-only + B | -0.22 | -1.43 | 0.986 | [0.985, 0.989] | yes | no |
| full London, Config B (oracle temperature) | AV-P2 | M12 vs A1+B | kernel state vs level-only + B | +0.04 | -2.83 | 1.000 | [0.996, 1.008] | yes | no |
| full London, Config B (oracle temperature) | AV-P7 | M12 vs A1+B | kernel state vs level-only + B | -0.22 | -1.39 | 0.986 | [0.985, 0.989] | yes | no |
| full London, Config B (oracle temperature) | C2N | M12 vs CC+B | kernel vs linear conditional + B | +0.06 | -0.23 | 0.997 | [0.997, 0.997] | no | no |
| full London, Config B (oracle temperature) | TFN | M12 vs CC+B | kernel vs linear conditional + B | +0.04 | -0.97 | 0.992 | [0.990, 0.993] | no | no |
| full London, Config B (oracle temperature) | F01 | M12 vs CC+B | kernel vs linear conditional + B | -0.00 | -1.16 | 0.966 | [0.963, 0.971] | yes | no |
| full London, Config B (oracle temperature) | F03 | M12 vs CC+B | kernel vs linear conditional + B | -0.09 | -0.13 | 0.981 | [0.979, 0.984] | yes | no |
| full London, Config B (oracle temperature) | F05 | M12 vs CC+B | kernel vs linear conditional + B | +0.43 | +0.46 | 1.171 | [1.140, 1.225] | no | yes |
| full London, Config B (oracle temperature) | F06 | M12 vs CC+B | kernel vs linear conditional + B | +0.16 | -0.55 | 0.980 | [0.978, 0.982] | yes | no |
| full London, Config B (oracle temperature) | F07a | M12 vs CC+B | kernel vs linear conditional + B | -0.46 | +0.09 | 0.912 | [0.909, 0.914] | yes | no |
| full London, Config B (oracle temperature) | F08 | M12 vs CC+B | kernel vs linear conditional + B | -0.40 | -0.73 | 0.938 | [0.936, 0.941] | yes | no |
| full London, Config B (oracle temperature) | AV-P0 | M12 vs CC+B | kernel vs linear conditional + B | -0.25 | +0.02 | 0.999 | [0.996, 1.004] | no | no |
| full London, Config B (oracle temperature) | AV-P6 | M12 vs CC+B | kernel vs linear conditional + B | -0.26 | -0.31 | 0.983 | [0.982, 0.986] | yes | no |
| full London, Config B (oracle temperature) | AV-P2 | M12 vs CC+B | kernel vs linear conditional + B | +0.06 | -0.66 | 1.001 | [0.997, 1.008] | no | no |
| full London, Config B (oracle temperature) | AV-P7 | M12 vs CC+B | kernel vs linear conditional + B | -0.26 | -0.28 | 0.983 | [0.982, 0.986] | yes | no |
| full London, Config B (oracle temperature) | C2N | S-fitd+B vs M03 | scale fit on d + B vs global + B | +0.00 | +0.18 | 1.000 | [1.000, 1.001] | no | yes |
| full London, Config B (oracle temperature) | TFN | S-fitd+B vs M03 | scale fit on d + B vs global + B | +0.05 | -0.82 | 0.998 | [0.997, 0.999] | no | no |
| full London, Config B (oracle temperature) | F03 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.16 | -3.89 | 0.986 | [0.984, 0.990] | yes | no |
| full London, Config B (oracle temperature) | F07a | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.02 | -3.64 | 0.995 | [0.993, 0.998] | yes | no |
| full London, Config B (oracle temperature) | AV-P6 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.07 | -3.48 | 0.992 | [0.991, 0.996] | yes | no |
| original 200 (Config B) | C2N | L-yud+B vs L-yu+B | adds d to (level, scale), with B | +0.01 | -0.05 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.01 | -1.02 | 0.999 | [0.998, 1.000] | yes | no |
| original 200 (Config B) | F03 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.04 | -2.13 | 0.997 | [0.996, 0.997] | yes | no |
| original 200 (Config B) | F07a | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.05 | -1.35 | 1.003 | [1.003, 1.004] | yes | yes |
| original 200 (Config B) | AV-P6 | L-yud+B vs L-yu+B | adds d to (level, scale), with B | -0.07 | -1.86 | 1.002 | [1.001, 1.002] | yes | yes |
| original 200 (Config B) | C2N | L-yd+B vs A1+B | adds d to level, with B | +0.10 | -0.19 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.97 | 0.996 | [0.996, 0.998] | no | no |
| original 200 (Config B) | F03 | L-yd+B vs A1+B | adds d to level, with B | -0.03 | -1.04 | 0.999 | [0.999, 1.000] | yes | no |
| original 200 (Config B) | F07a | L-yd+B vs A1+B | adds d to level, with B | -0.01 | -0.26 | 1.003 | [1.002, 1.003] | no | yes |
| original 200 (Config B) | AV-P6 | L-yd+B vs A1+B | adds d to level, with B | -0.04 | -0.61 | 1.001 | [1.000, 1.001] | no | yes |
| original 200 (Config B) | C2N | L-d+B vs L-u+B | d vs scale alone, with B | -0.12 | +0.05 | 1.000 | [1.000, 1.001] | no | yes |
| original 200 (Config B) | TFN | L-d+B vs L-u+B | d vs scale alone, with B | +0.07 | -1.80 | 0.997 | [0.996, 0.998] | yes | no |
| original 200 (Config B) | F03 | L-d+B vs L-u+B | d vs scale alone, with B | -0.09 | -4.88 | 1.001 | [0.999, 1.003] | yes | no |
| original 200 (Config B) | F07a | L-d+B vs L-u+B | d vs scale alone, with B | -0.01 | -2.55 | 0.999 | [0.998, 1.000] | yes | no |
| original 200 (Config B) | AV-P6 | L-d+B vs L-u+B | d vs scale alone, with B | -0.04 | -2.91 | 1.005 | [1.003, 1.007] | yes | yes |
| original 200 (Config B) | C2N | L-nud+B vs L-nu+B | adds d to native width, with B | +0.06 | -0.01 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-nud+B vs L-nu+B | adds d to native width, with B | +0.01 | -1.49 | 0.997 | [0.996, 0.998] | yes | no |
| original 200 (Config B) | F07a | L-nud+B vs L-nu+B | adds d to native width, with B | +0.00 | -0.52 | 1.001 | [1.001, 1.001] | no | yes |
| original 200 (Config B) | C2N | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.01 | +0.03 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.02 | -0.90 | 0.999 | [0.998, 0.999] | no | no |
| original 200 (Config B) | F07a | L-yunud+B vs L-yunu+B | adds d to (level, scale, native width), with B | -0.06 | -1.20 | 0.991 | [0.991, 0.992] | yes | no |
| original 200 (Config B) | C2N | L-yud vs L-yu | adds d, without B | +0.02 | +0.00 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yud vs L-yu | adds d, without B | -0.15 | -1.18 | 0.998 | [0.998, 0.999] | yes | no |
| original 200 (Config B) | F03 | L-yud vs L-yu | adds d, without B | -0.23 | -1.70 | 0.997 | [0.997, 0.998] | yes | no |
| original 200 (Config B) | F07a | L-yud vs L-yu | adds d, without B | -0.27 | -1.08 | 1.002 | [1.002, 1.003] | yes | yes |
| original 200 (Config B) | AV-P6 | L-yud vs L-yu | adds d, without B | -0.19 | -1.41 | 1.001 | [1.000, 1.002] | yes | yes |
| original 200 (Config B) | C2N | L-yd vs A1 | adds d to level, without B | +0.01 | -0.11 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yd vs A1 | adds d to level, without B | -0.30 | -1.37 | 0.996 | [0.995, 0.998] | yes | no |
| original 200 (Config B) | F03 | L-yd vs A1 | adds d to level, without B | -0.41 | -1.40 | 0.998 | [0.998, 0.999] | yes | no |
| original 200 (Config B) | F07a | L-yd vs A1 | adds d to level, without B | -0.20 | -0.52 | 1.001 | [1.001, 1.002] | no | yes |
| original 200 (Config B) | AV-P6 | L-yd vs A1 | adds d to level, without B | -0.17 | -0.62 | 1.000 | [1.000, 1.001] | no | no |
| original 200 (Config B) | C2N | L-nud vs L-nu | adds d to native width, without B | +0.00 | +0.09 | 1.000 | [0.999, 1.000] | no | no |
| original 200 (Config B) | TFN | L-nud vs L-nu | adds d to native width, without B | -0.01 | -1.57 | 0.996 | [0.996, 0.997] | yes | no |
| original 200 (Config B) | F07a | L-nud vs L-nu | adds d to native width, without B | -0.06 | -0.47 | 1.001 | [1.000, 1.001] | no | yes |
| original 200 (Config B) | C2N | L-yunud vs L-yunu | adds d to all, without B | +0.01 | -0.01 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | L-yunud vs L-yunu | adds d to all, without B | -0.12 | -0.88 | 0.998 | [0.998, 0.999] | no | no |
| original 200 (Config B) | F07a | L-yunud vs L-yunu | adds d to all, without B | -0.03 | -0.86 | 0.992 | [0.991, 0.992] | no | no |
| original 200 (Config B) | C2N | M12 vs L-yunu+B | M12 vs full state without d | +0.13 | +0.08 | 1.000 | [1.000, 1.000] | no | yes |
| original 200 (Config B) | TFN | M12 vs L-yunu+B | M12 vs full state without d | -0.01 | -1.42 | 0.996 | [0.994, 0.997] | yes | no |
| original 200 (Config B) | F07a | M12 vs L-yunu+B | M12 vs full state without d | -0.45 | -2.09 | 0.920 | [0.918, 0.923] | yes | no |
| original 200 (Config B) | C2N | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.08 | +0.01 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | M12 vs L-yu+B | M12 vs (level, scale) + B | +0.01 | -1.20 | 0.996 | [0.995, 0.997] | yes | no |
| original 200 (Config B) | F03 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.21 | -3.61 | 0.986 | [0.981, 0.989] | yes | no |
| original 200 (Config B) | F07a | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.43 | -2.16 | 0.931 | [0.929, 0.934] | yes | no |
| original 200 (Config B) | AV-P6 | M12 vs L-yu+B | M12 vs (level, scale) + B | -0.15 | -1.95 | 1.004 | [1.001, 1.006] | yes | yes |
| original 200 (Config B) | C2N | M12 vs A1+B | kernel state vs level-only + B | +0.19 | -0.13 | 1.000 | [0.999, 1.000] | no | no |
| original 200 (Config B) | TFN | M12 vs A1+B | kernel state vs level-only + B | +0.01 | -0.89 | 0.993 | [0.991, 0.994] | no | no |
| original 200 (Config B) | F01 | M12 vs A1+B | kernel state vs level-only + B | -0.04 | -2.75 | 0.963 | [0.958, 0.966] | yes | no |
| original 200 (Config B) | F03 | M12 vs A1+B | kernel state vs level-only + B | -0.25 | -1.90 | 0.974 | [0.970, 0.977] | yes | no |
| original 200 (Config B) | F05 | M12 vs A1+B | kernel state vs level-only + B | +0.04 | -0.78 | 0.993 | [0.988, 0.996] | no | no |
| original 200 (Config B) | F06 | M12 vs A1+B | kernel state vs level-only + B | -0.23 | -0.48 | 0.967 | [0.965, 0.969] | yes | no |
| original 200 (Config B) | F07a | M12 vs A1+B | kernel state vs level-only + B | -0.48 | -1.14 | 0.911 | [0.910, 0.915] | yes | no |
| original 200 (Config B) | F07m | M12 vs A1+B | kernel state vs level-only + B | -0.28 | +0.19 | 0.905 | [0.902, 0.911] | yes | no |
| original 200 (Config B) | F08 | M12 vs A1+B | kernel state vs level-only + B | -0.43 | -1.18 | 0.940 | [0.937, 0.942] | yes | no |
| original 200 (Config B) | AV-P0 | M12 vs A1+B | kernel state vs level-only + B | -0.21 | -1.84 | 0.977 | [0.972, 0.979] | yes | no |
| original 200 (Config B) | AV-P3 | M12 vs A1+B | kernel state vs level-only + B | -0.21 | +0.05 | 0.980 | [0.978, 0.981] | yes | no |
| original 200 (Config B) | AV-P6 | M12 vs A1+B | kernel state vs level-only + B | -0.23 | -1.14 | 0.979 | [0.976, 0.980] | yes | no |
| original 200 (Config B) | AV-P2 | M12 vs A1+B | kernel state vs level-only + B | -0.31 | -2.72 | 0.980 | [0.977, 0.982] | yes | no |
| original 200 (Config B) | AV-P7 | M12 vs A1+B | kernel state vs level-only + B | -0.27 | -1.10 | 0.979 | [0.977, 0.980] | yes | no |
| original 200 (Config B) | C2N | M12 vs CC+B | kernel vs linear conditional + B | +0.08 | -0.10 | 0.999 | [0.999, 0.999] | no | no |
| original 200 (Config B) | TFN | M12 vs CC+B | kernel vs linear conditional + B | -0.02 | -0.65 | 0.995 | [0.993, 0.996] | no | no |
| original 200 (Config B) | F01 | M12 vs CC+B | kernel vs linear conditional + B | -0.12 | -0.85 | 0.963 | [0.959, 0.965] | yes | no |
| original 200 (Config B) | F03 | M12 vs CC+B | kernel vs linear conditional + B | -0.14 | +0.13 | 0.977 | [0.973, 0.980] | yes | no |
| original 200 (Config B) | F05 | M12 vs CC+B | kernel vs linear conditional + B | +0.07 | +0.94 | 0.999 | [0.994, 1.002] | no | no |
| original 200 (Config B) | F06 | M12 vs CC+B | kernel vs linear conditional + B | -0.21 | -0.19 | 0.968 | [0.965, 0.969] | yes | no |
| original 200 (Config B) | F07a | M12 vs CC+B | kernel vs linear conditional + B | -0.36 | -0.10 | 0.920 | [0.918, 0.923] | yes | no |
| original 200 (Config B) | F07m | M12 vs CC+B | kernel vs linear conditional + B | -0.28 | +0.11 | 0.912 | [0.907, 0.919] | yes | no |
| original 200 (Config B) | F08 | M12 vs CC+B | kernel vs linear conditional + B | -0.46 | -0.29 | 0.945 | [0.940, 0.947] | yes | no |
| original 200 (Config B) | AV-P0 | M12 vs CC+B | kernel vs linear conditional + B | -0.20 | -0.02 | 0.977 | [0.973, 0.979] | yes | no |
| original 200 (Config B) | AV-P3 | M12 vs CC+B | kernel vs linear conditional + B | -0.27 | +0.24 | 0.981 | [0.979, 0.982] | yes | no |
| original 200 (Config B) | AV-P6 | M12 vs CC+B | kernel vs linear conditional + B | -0.18 | -0.15 | 0.979 | [0.978, 0.981] | yes | no |
| original 200 (Config B) | AV-P2 | M12 vs CC+B | kernel vs linear conditional + B | -0.31 | -0.76 | 0.983 | [0.980, 0.985] | yes | no |
| original 200 (Config B) | AV-P7 | M12 vs CC+B | kernel vs linear conditional + B | -0.30 | -0.16 | 0.980 | [0.978, 0.981] | yes | no |
| original 200 (Config B) | C2N | S-fitd+B vs M03 | scale fit on d + B vs global + B | +0.00 | +0.29 | 1.000 | [1.000, 1.000] | no | no |
| original 200 (Config B) | TFN | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.04 | -0.89 | 0.996 | [0.995, 0.996] | no | no |
| original 200 (Config B) | F03 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.20 | -4.09 | 0.973 | [0.967, 0.977] | yes | no |
| original 200 (Config B) | F07a | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.17 | -3.70 | 0.986 | [0.984, 0.988] | yes | no |
| original 200 (Config B) | AV-P6 | S-fitd+B vs M03 | scale fit on d + B vs global + B | -0.09 | -2.92 | 0.985 | [0.982, 0.986] | yes | no |
