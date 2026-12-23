### T07. Layer A ablation

M09 vs M01 = Layer A alone; M12 vs M03 = Layer A after online correction; M12 vs A1+B = full state vs forecast-level-only localisation; M12 vs CC+B = kernel localisation vs a linear conditional-conformal class.

| set | level | contrast | backbone-groups | met | IS harm | RMSCE harm | IS ratio median | IS ratio min-max | dRMSCE pp median | dSCE_max pp median |
|---|---|---|---|---|---|---|---|---|---|---|
| confirmatory Track I | 0.900 | M09 vs M01 | 18 | 18 | 0 | 17 | 0.945 | 0.872-0.971 | +0.40 | -4.28 |
| confirmatory Track II | 0.900 | M09 vs M01 | 4 | 2 | 0 | 3 | 0.988 | 0.966-0.999 | +0.19 | -1.49 |
| SSEN Track I | 0.900 | M09 vs M01 | 10 | 10 | 0 | 7 | 0.969 | 0.956-0.985 | +0.22 | -0.71 |
| SSEN Track II | 0.900 | M09 vs M01 | 2 | 1 | 0 | 1 | 0.997 | 0.994-1.000 | +0.10 | -0.79 |
| confirmatory Track I | 0.900 | M12 vs M03 | 18 | 18 | 0 | 0 | 0.939 | 0.869-0.969 | -0.32 | -4.82 |
| confirmatory Track II | 0.900 | M12 vs M03 | 4 | 2 | 0 | 4 | 0.987 | 0.966-1.000 | +0.14 | -1.38 |
| SSEN Track I | 0.900 | M12 vs M03 | 10 | 10 | 0 | 0 | 0.966 | 0.949-0.983 | -0.24 | -0.86 |
| SSEN Track II | 0.900 | M12 vs M03 | 2 | 1 | 0 | 1 | 0.997 | 0.994-1.000 | +0.01 | -0.72 |
| confirmatory Track I | 0.900 | M12 vs A1+B | 18 | 17 | 0 | 1 | 0.959 | 0.891-0.993 | -0.22 | -1.65 |
| confirmatory Track II | 0.900 | M12 vs A1+B | 4 | 1 | 0 | 3 | 0.992 | 0.981-1.000 | +0.17 | -0.65 |
| SSEN Track I | 0.900 | M12 vs A1+B | 10 | 8 | 0 | 2 | 0.976 | 0.968-0.991 | -0.09 | -0.08 |
| SSEN Track II | 0.900 | M12 vs A1+B | 2 | 0 | 2 | 2 | 1.001 | 1.000-1.001 | +0.04 | -0.45 |
| confirmatory Track I | 0.900 | M12 vs CC+B | 18 | 17 | 0 | 2 | 0.955 | 0.883-0.999 | -0.16 | -0.56 |
| confirmatory Track II | 0.900 | M12 vs CC+B | 4 | 2 | 0 | 2 | 0.995 | 0.982-0.999 | +0.07 | -0.85 |
| SSEN Track I | 0.900 | M12 vs CC+B | 10 | 8 | 0 | 2 | 0.978 | 0.969-0.992 | -0.06 | -0.09 |
| SSEN Track II | 0.900 | M12 vs CC+B | 2 | 0 | 1 | 2 | 1.001 | 1.000-1.002 | +0.06 | -0.41 |
| confirmatory Track I | 0.800 | M09 vs M01 | 18 | 17 | 0 | 18 | 0.953 | 0.896-0.982 | +1.20 | -4.64 |
| confirmatory Track II | 0.800 | M09 vs M01 | 4 | 2 | 0 | 1 | 0.992 | 0.975-0.999 | -0.12 | -2.05 |
| SSEN Track I | 0.800 | M09 vs M01 | 10 | 10 | 0 | 9 | 0.978 | 0.964-0.990 | +0.44 | -1.32 |
| SSEN Track II | 0.800 | M09 vs M01 | 2 | 1 | 0 | 1 | 0.996 | 0.993-0.999 | +0.07 | -1.36 |
| confirmatory Track I | 0.800 | M12 vs M03 | 18 | 18 | 0 | 3 | 0.949 | 0.894-0.980 | -0.20 | -5.64 |
| confirmatory Track II | 0.800 | M12 vs M03 | 4 | 2 | 0 | 3 | 0.992 | 0.976-0.999 | +0.19 | -1.93 |
| SSEN Track I | 0.800 | M12 vs M03 | 10 | 10 | 0 | 0 | 0.977 | 0.959-0.989 | -0.21 | -1.41 |
| SSEN Track II | 0.800 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.995 | 0.992-0.998 | +0.12 | -1.15 |
| confirmatory Track I | 0.800 | M12 vs A1+B | 18 | 16 | 0 | 6 | 0.969 | 0.910-0.992 | -0.16 | -1.85 |
| confirmatory Track II | 0.800 | M12 vs A1+B | 4 | 2 | 0 | 4 | 0.995 | 0.987-0.999 | +0.22 | -1.18 |
| SSEN Track I | 0.800 | M12 vs A1+B | 10 | 7 | 0 | 4 | 0.985 | 0.977-0.994 | -0.08 | -0.57 |
| SSEN Track II | 0.800 | M12 vs A1+B | 2 | 1 | 0 | 1 | 0.997 | 0.995-0.998 | +0.05 | -0.99 |
| confirmatory Track I | 0.800 | M12 vs CC+B | 18 | 15 | 0 | 4 | 0.974 | 0.909-1.000 | -0.26 | -0.34 |
| confirmatory Track II | 0.800 | M12 vs CC+B | 4 | 1 | 0 | 3 | 0.995 | 0.990-0.999 | +0.16 | -0.98 |
| SSEN Track I | 0.800 | M12 vs CC+B | 10 | 7 | 0 | 5 | 0.985 | 0.978-0.995 | -0.06 | -0.08 |
| SSEN Track II | 0.800 | M12 vs CC+B | 2 | 0 | 0 | 1 | 0.997 | 0.997-0.998 | +0.06 | -0.50 |
