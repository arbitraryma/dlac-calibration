### T10. M12 versus M03, M01 and the advanced baselines

Same rule as T09. M07 (CQR) uses an oracle-temperature LightGBM quantile base in both configurations.

| set | level | contrast | backbone-groups | met | IS harm | RMSCE harm | IS ratio median | IS ratio min-max | dRMSCE pp median | dSCE_max pp median |
|---|---|---|---|---|---|---|---|---|---|---|
| full London, Config A (primary); Track I primary | 0.9 | M12 vs M03 | 7 | 6 | 1 | 1 | 0.967 | 0.892-1.167 | -0.27 | -4.37 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs M01 | 7 | 6 | 1 | 0 | 0.960 | 0.889-1.149 | -1.11 | -4.08 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs M05 | 7 | 6 | 1 | 0 | 0.960 | 0.889-1.150 | -0.83 | -4.11 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs AgACI | 7 | 6 | 1 | 1 | 0.959 | 0.885-1.147 | -0.42 | -3.96 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs M06 | 7 | 7 | 0 | 1 | 0.922 | 0.639-0.952 | -0.23 | -3.17 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs PID-SC | 7 | 6 | 0 | 5 | 0.841 | 0.568-1.030 | -0.04 | -4.33 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs M07 | 7 | 6 | 1 | 0 | 0.954 | 0.838-1.227 | -4.11 | -3.97 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs CC | 7 | 6 | 1 | 0 | 0.968 | 0.901-1.179 | -2.26 | -0.25 |
| full London, Config A (primary); Track I primary | 0.9 | M12 vs CC+B | 7 | 5 | 1 | 1 | 0.983 | 0.912-1.212 | -0.21 | -0.01 |
| full London, Config A (primary); Track II | 0.9 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.990 | 0.982-0.998 | +0.12 | -1.65 |
| full London, Config A (primary); Track II | 0.9 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.988 | 0.979-0.998 | -0.72 | -1.68 |
| full London, Config A (primary); Track II | 0.9 | M12 vs M05 | 2 | 1 | 0 | 0 | 0.989 | 0.979-0.998 | -0.31 | -1.62 |
| full London, Config A (primary); Track II | 0.9 | M12 vs AgACI | 2 | 1 | 0 | 1 | 0.988 | 0.979-0.996 | +0.07 | -1.59 |
| full London, Config A (primary); Track II | 0.9 | M12 vs M06 | 2 | 2 | 0 | 1 | 0.740 | 0.739-0.741 | +0.04 | -2.04 |
| full London, Config A (primary); Track II | 0.9 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.709 | 0.687-0.731 | +0.62 | -1.00 |
| full London, Config A (primary); Track II | 0.9 | M12 vs M07 | 2 | 2 | 0 | 0 | 0.978 | 0.956-0.999 | -1.07 | -2.59 |
| full London, Config A (primary); Track II | 0.9 | M12 vs CC | 2 | 1 | 0 | 0 | 0.992 | 0.986-0.997 | -1.25 | -0.81 |
| full London, Config A (primary); Track II | 0.9 | M12 vs CC+B | 2 | 0 | 0 | 2 | 0.994 | 0.992-0.997 | +0.06 | -0.59 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs M03 | 7 | 6 | 0 | 0 | 0.973 | 0.908-1.009 | -0.34 | -5.47 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs M01 | 7 | 7 | 0 | 0 | 0.963 | 0.908-0.988 | -1.31 | -5.41 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs M05 | 7 | 7 | 0 | 0 | 0.963 | 0.907-0.989 | -0.89 | -5.31 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs AgACI | 7 | 6 | 0 | 0 | 0.965 | 0.908-0.992 | -0.65 | -5.32 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs M06 | 7 | 7 | 0 | 3 | 0.902 | 0.629-0.960 | -0.22 | -4.49 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs PID-SC | 7 | 7 | 0 | 4 | 0.809 | 0.617-0.884 | +0.23 | -5.77 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs M07 | 7 | 6 | 1 | 0 | 0.971 | 0.856-1.081 | -5.49 | -4.83 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs CC | 7 | 6 | 1 | 0 | 0.971 | 0.920-1.013 | -3.29 | -0.15 |
| full London, Config A (primary); Track I primary | 0.8 | M12 vs CC+B | 7 | 4 | 1 | 1 | 0.987 | 0.927-1.048 | -0.16 | +0.09 |
| full London, Config A (primary); Track II | 0.8 | M12 vs M03 | 2 | 2 | 0 | 2 | 0.992 | 0.986-0.998 | +0.21 | -2.62 |
| full London, Config A (primary); Track II | 0.8 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.992 | 0.985-0.998 | -1.54 | -2.90 |
| full London, Config A (primary); Track II | 0.8 | M12 vs M05 | 2 | 2 | 0 | 0 | 0.992 | 0.985-0.998 | -0.22 | -2.66 |
| full London, Config A (primary); Track II | 0.8 | M12 vs AgACI | 2 | 2 | 0 | 1 | 0.992 | 0.986-0.998 | +0.16 | -2.65 |
| full London, Config A (primary); Track II | 0.8 | M12 vs M06 | 2 | 2 | 0 | 2 | 0.616 | 0.592-0.641 | +0.83 | -3.91 |
| full London, Config A (primary); Track II | 0.8 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.560 | 0.547-0.574 | +1.02 | -0.93 |
| full London, Config A (primary); Track II | 0.8 | M12 vs M07 | 2 | 2 | 0 | 0 | 0.991 | 0.982-0.999 | -2.17 | -2.15 |
| full London, Config A (primary); Track II | 0.8 | M12 vs CC | 2 | 1 | 0 | 0 | 0.995 | 0.992-0.998 | -1.67 | -1.45 |
| full London, Config A (primary); Track II | 0.8 | M12 vs CC+B | 2 | 1 | 0 | 2 | 0.996 | 0.995-0.998 | +0.19 | -1.15 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs M03 | 5 | 5 | 0 | 2 | 0.975 | 0.941-0.988 | -0.22 | -3.61 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs M01 | 5 | 5 | 0 | 0 | 0.963 | 0.940-0.986 | -2.96 | -3.46 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs M05 | 5 | 5 | 0 | 2 | 0.968 | 0.942-0.988 | -0.41 | -3.53 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs AgACI | 5 | 5 | 0 | 0 | 0.969 | 0.942-0.989 | -0.88 | -3.58 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs M06 | 5 | 5 | 0 | 3 | 0.766 | 0.528-0.966 | +0.51 | -2.52 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs PID-SC | 5 | 5 | 0 | 5 | 0.763 | 0.628-0.951 | +0.92 | -4.06 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs CC | 5 | 5 | 0 | 0 | 0.973 | 0.950-0.992 | -4.11 | +0.09 |
| full London, Config A (primary); Track I primary | 0.6 | M12 vs CC+B | 5 | 4 | 0 | 3 | 0.986 | 0.954-0.996 | -0.12 | +0.43 |
| full London, Config A (primary); Track II | 0.6 | M12 vs M03 | 2 | 2 | 0 | 2 | 0.997 | 0.994-0.999 | +0.44 | -2.80 |
| full London, Config A (primary); Track II | 0.6 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.996 | 0.994-0.999 | -1.05 | -3.05 |
| full London, Config A (primary); Track II | 0.6 | M12 vs M05 | 2 | 2 | 0 | 2 | 0.996 | 0.994-0.999 | +0.34 | -2.90 |
| full London, Config A (primary); Track II | 0.6 | M12 vs AgACI | 2 | 2 | 0 | 2 | 0.997 | 0.994-0.999 | +0.77 | -2.86 |
| full London, Config A (primary); Track II | 0.6 | M12 vs M06 | 2 | 2 | 0 | 2 | 0.620 | 0.605-0.635 | +1.41 | -4.18 |
| full London, Config A (primary); Track II | 0.6 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.638 | 0.620-0.655 | +1.55 | -0.82 |
| full London, Config A (primary); Track II | 0.6 | M12 vs M07 | 2 | 1 | 0 | 0 | 0.996 | 0.993-1.000 | -1.54 | -1.60 |
| full London, Config A (primary); Track II | 0.6 | M12 vs CC | 2 | 1 | 0 | 0 | 0.998 | 0.997-0.999 | -1.47 | -1.38 |
| full London, Config A (primary); Track II | 0.6 | M12 vs CC+B | 2 | 2 | 0 | 2 | 0.998 | 0.998-0.999 | +0.36 | -1.10 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs M03 | 7 | 6 | 1 | 1 | 0.963 | 0.892-1.127 | -0.27 | -4.60 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs M01 | 7 | 6 | 1 | 0 | 0.957 | 0.889-1.111 | -1.11 | -4.31 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs M05 | 7 | 6 | 1 | 0 | 0.957 | 0.889-1.113 | -0.83 | -4.33 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs AgACI | 7 | 6 | 1 | 1 | 0.957 | 0.885-1.108 | -0.42 | -4.19 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs M06 | 7 | 6 | 1 | 1 | 0.895 | 0.639-1.062 | -0.25 | -3.19 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs PID-SC | 7 | 6 | 0 | 5 | 0.839 | 0.569-0.991 | -0.04 | -4.70 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs M07 | 7 | 6 | 1 | 0 | 0.953 | 0.838-1.186 | -4.12 | -4.01 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs CC | 7 | 6 | 1 | 0 | 0.966 | 0.901-1.141 | -2.22 | -0.23 |
| full London, Config B (oracle temperature); Track I primary | 0.9 | M12 vs CC+B | 7 | 5 | 1 | 2 | 0.981 | 0.912-1.171 | -0.25 | -0.13 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.990 | 0.982-0.998 | +0.10 | -1.67 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.989 | 0.979-0.998 | -0.73 | -1.71 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs M05 | 2 | 1 | 0 | 0 | 0.989 | 0.980-0.998 | -0.33 | -1.65 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs AgACI | 2 | 1 | 0 | 1 | 0.988 | 0.979-0.996 | +0.05 | -1.61 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs M06 | 2 | 2 | 0 | 1 | 0.740 | 0.738-0.742 | +0.02 | -2.03 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.709 | 0.687-0.731 | +0.60 | -0.99 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs M07 | 2 | 2 | 0 | 0 | 0.978 | 0.957-0.999 | -1.09 | -2.63 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs CC | 2 | 2 | 0 | 0 | 0.992 | 0.986-0.997 | -1.26 | -0.81 |
| full London, Config B (oracle temperature); Track II | 0.9 | M12 vs CC+B | 2 | 0 | 0 | 2 | 0.995 | 0.992-0.997 | +0.05 | -0.60 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs M03 | 7 | 6 | 0 | 0 | 0.976 | 0.908-1.016 | -0.28 | -5.67 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs M01 | 7 | 6 | 0 | 0 | 0.967 | 0.908-0.995 | -1.27 | -5.65 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs M05 | 7 | 6 | 0 | 0 | 0.967 | 0.907-0.996 | -0.86 | -5.54 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs AgACI | 7 | 6 | 0 | 0 | 0.968 | 0.908-0.998 | -0.60 | -5.55 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs M06 | 7 | 7 | 0 | 4 | 0.941 | 0.630-0.964 | +0.04 | -4.65 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs PID-SC | 7 | 7 | 0 | 4 | 0.831 | 0.620-0.915 | +0.23 | -5.85 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs M07 | 7 | 6 | 1 | 0 | 0.971 | 0.856-1.088 | -5.58 | -4.83 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs CC | 7 | 6 | 1 | 0 | 0.976 | 0.920-1.020 | -3.26 | -0.09 |
| full London, Config B (oracle temperature); Track I primary | 0.8 | M12 vs CC+B | 7 | 3 | 1 | 1 | 0.990 | 0.926-1.054 | -0.16 | +0.09 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.992 | 0.986-0.999 | +0.22 | -2.51 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.992 | 0.985-0.999 | -1.53 | -2.79 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs M05 | 2 | 1 | 0 | 0 | 0.992 | 0.985-0.999 | -0.20 | -2.55 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs AgACI | 2 | 1 | 0 | 1 | 0.992 | 0.986-0.999 | +0.17 | -2.55 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs M06 | 2 | 2 | 0 | 2 | 0.616 | 0.592-0.641 | +0.84 | -3.75 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.561 | 0.547-0.574 | +1.03 | -0.81 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs M07 | 2 | 2 | 0 | 0 | 0.991 | 0.982-0.999 | -2.15 | -2.07 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs CC | 2 | 1 | 0 | 0 | 0.995 | 0.992-0.998 | -1.66 | -1.27 |
| full London, Config B (oracle temperature); Track II | 0.8 | M12 vs CC+B | 2 | 1 | 0 | 2 | 0.996 | 0.995-0.998 | +0.20 | -0.98 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs M03 | 7 | 7 | 0 | 0 | 0.954 | 0.892-0.967 | -0.26 | -4.54 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs M01 | 7 | 7 | 0 | 0 | 0.942 | 0.887-0.964 | -1.32 | -4.14 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs M05 | 7 | 7 | 0 | 0 | 0.942 | 0.887-0.962 | -0.77 | -4.11 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs AgACI | 7 | 7 | 0 | 0 | 0.948 | 0.892-0.966 | -0.49 | -4.06 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs M06 | 7 | 7 | 0 | 0 | 0.949 | 0.889-0.963 | -0.34 | -3.39 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs PID-SC | 7 | 7 | 0 | 0 | 0.874 | 0.835-0.921 | -0.29 | -4.65 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs M07 | 7 | 6 | 1 | 0 | 0.974 | 0.876-1.039 | -4.17 | -3.49 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs CC | 7 | 7 | 0 | 0 | 0.968 | 0.910-0.976 | -2.33 | -0.18 |
| original 200 (Config B); Track I primary | 0.9 | M12 vs CC+B | 7 | 6 | 0 | 0 | 0.977 | 0.920-0.999 | -0.18 | -0.10 |
| original 200 (Config B); Track II | 0.9 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.991 | 0.983-1.000 | +0.11 | -1.35 |
| original 200 (Config B); Track II | 0.9 | M12 vs M01 | 2 | 1 | 0 | 0 | 0.990 | 0.980-0.999 | -0.79 | -1.34 |
| original 200 (Config B); Track II | 0.9 | M12 vs M05 | 2 | 1 | 0 | 0 | 0.990 | 0.981-0.999 | -0.23 | -1.28 |
| original 200 (Config B); Track II | 0.9 | M12 vs AgACI | 2 | 1 | 0 | 1 | 0.991 | 0.983-0.999 | +0.04 | -1.31 |
| original 200 (Config B); Track II | 0.9 | M12 vs M06 | 2 | 2 | 0 | 1 | 0.987 | 0.977-0.998 | -0.03 | -1.74 |
| original 200 (Config B); Track II | 0.9 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.915 | 0.910-0.920 | +0.48 | -0.72 |
| original 200 (Config B); Track II | 0.9 | M12 vs M07 | 2 | 1 | 0 | 0 | 0.979 | 0.958-1.000 | -1.00 | -2.37 |
| original 200 (Config B); Track II | 0.9 | M12 vs CC | 2 | 1 | 0 | 0 | 0.994 | 0.989-0.999 | -1.28 | -0.68 |
| original 200 (Config B); Track II | 0.9 | M12 vs CC+B | 2 | 0 | 0 | 1 | 0.997 | 0.995-0.999 | +0.03 | -0.37 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs M03 | 7 | 7 | 0 | 1 | 0.959 | 0.909-0.980 | -0.20 | -5.51 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs M01 | 7 | 7 | 0 | 0 | 0.951 | 0.907-0.978 | -1.33 | -5.39 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs M05 | 7 | 7 | 0 | 0 | 0.952 | 0.907-0.978 | -0.79 | -5.42 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs AgACI | 7 | 7 | 0 | 0 | 0.953 | 0.908-0.979 | -0.56 | -5.36 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs M06 | 7 | 7 | 0 | 3 | 0.956 | 0.901-0.970 | +0.06 | -4.60 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs PID-SC | 7 | 7 | 0 | 4 | 0.906 | 0.834-0.927 | +0.27 | -5.34 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs M07 | 7 | 4 | 3 | 0 | 0.987 | 0.881-1.051 | -5.26 | -3.77 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs CC | 7 | 7 | 0 | 0 | 0.979 | 0.925-0.988 | -3.18 | +0.67 |
| original 200 (Config B); Track I primary | 0.8 | M12 vs CC+B | 7 | 5 | 0 | 2 | 0.989 | 0.929-1.000 | -0.31 | +0.75 |
| original 200 (Config B); Track II | 0.8 | M12 vs M03 | 2 | 1 | 0 | 2 | 0.994 | 0.988-0.999 | +0.30 | -1.93 |
| original 200 (Config B); Track II | 0.8 | M12 vs M01 | 2 | 1 | 0 | 0 | 0.993 | 0.986-0.999 | -1.44 | -2.23 |
| original 200 (Config B); Track II | 0.8 | M12 vs M05 | 2 | 1 | 0 | 1 | 0.993 | 0.987-0.999 | -0.21 | -1.88 |
| original 200 (Config B); Track II | 0.8 | M12 vs AgACI | 2 | 1 | 0 | 1 | 0.994 | 0.988-0.999 | +0.10 | -2.01 |
| original 200 (Config B); Track II | 0.8 | M12 vs M06 | 2 | 2 | 0 | 2 | 0.987 | 0.978-0.997 | +0.72 | -3.10 |
| original 200 (Config B); Track II | 0.8 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.940 | 0.938-0.942 | +1.14 | -0.32 |
| original 200 (Config B); Track II | 0.8 | M12 vs M07 | 2 | 1 | 0 | 0 | 0.992 | 0.984-1.000 | -1.60 | -1.57 |
| original 200 (Config B); Track II | 0.8 | M12 vs CC | 2 | 1 | 0 | 0 | 0.997 | 0.994-0.999 | -1.74 | -0.80 |
| original 200 (Config B); Track II | 0.8 | M12 vs CC+B | 2 | 0 | 0 | 2 | 0.998 | 0.997-0.999 | +0.16 | -0.43 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs M03 | 5 | 5 | 0 | 3 | 0.967 | 0.941-0.988 | -0.05 | -2.56 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs M01 | 5 | 5 | 0 | 0 | 0.964 | 0.939-0.986 | -2.24 | -2.55 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs M05 | 5 | 5 | 0 | 2 | 0.966 | 0.942-0.988 | -0.06 | -2.49 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs AgACI | 5 | 5 | 0 | 1 | 0.967 | 0.942-0.988 | -0.30 | -2.54 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs M06 | 5 | 5 | 0 | 4 | 0.962 | 0.930-0.976 | +0.51 | -1.74 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs PID-SC | 5 | 5 | 0 | 5 | 0.936 | 0.892-0.952 | +0.99 | -3.06 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs CC | 5 | 5 | 0 | 0 | 0.975 | 0.953-0.993 | -3.97 | +0.81 |
| original 200 (Config B); Track I primary | 0.6 | M12 vs CC+B | 5 | 4 | 0 | 2 | 0.981 | 0.956-0.996 | -0.01 | +1.18 |
| original 200 (Config B); Track II | 0.6 | M12 vs M03 | 2 | 2 | 0 | 1 | 0.996 | 0.994-0.999 | +0.25 | -2.68 |
| original 200 (Config B); Track II | 0.6 | M12 vs M01 | 2 | 2 | 0 | 0 | 0.996 | 0.993-0.999 | -1.14 | -2.94 |
| original 200 (Config B); Track II | 0.6 | M12 vs M05 | 2 | 2 | 0 | 1 | 0.996 | 0.993-0.999 | +0.39 | -2.61 |
| original 200 (Config B); Track II | 0.6 | M12 vs AgACI | 2 | 2 | 0 | 2 | 0.996 | 0.993-0.999 | +0.65 | -2.80 |
| original 200 (Config B); Track II | 0.6 | M12 vs M06 | 2 | 2 | 0 | 2 | 0.990 | 0.985-0.996 | +1.63 | -3.79 |
| original 200 (Config B); Track II | 0.6 | M12 vs PID-SC | 2 | 2 | 0 | 2 | 0.975 | 0.971-0.979 | +1.79 | -0.68 |
| original 200 (Config B); Track II | 0.6 | M12 vs M07 | 2 | 2 | 0 | 0 | 0.996 | 0.993-1.000 | -1.21 | -1.56 |
| original 200 (Config B); Track II | 0.6 | M12 vs CC | 2 | 1 | 0 | 0 | 0.998 | 0.997-0.999 | -1.59 | -1.25 |
| original 200 (Config B); Track II | 0.6 | M12 vs CC+B | 2 | 1 | 0 | 2 | 0.998 | 0.998-0.999 | +0.31 | -0.96 |
