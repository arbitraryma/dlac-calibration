### T06. M12 versus M03 and the advanced baselines (Track I)

A backbone-group = one backbone in one dataset (London, Ausgrid: 6 windows each; SSEN: 5). "met" = preregistered threshold rule (RMSCE -0.5 pp, SCE_max -1 pp or IS ratio <= 0.99, CI excluding 0, Holm within backbone, guardrails). Harm = basic 95 % CI entirely on the wrong side.

| level | baseline | set | backbone-groups | met | IS harm | RMSCE harm | IS ratio median | IS ratio min-max | dRMSCE pp median | dSCE_max pp median |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.900 | M03 (global + B) | confirmatory primary | 14 | 14 | 0 | 0 | 0.939 | 0.873-0.967 | -0.32 | -5.60 |
| 0.900 | M03 (global + B) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.918 | 0.869-0.969 | -0.33 | -3.06 |
| 0.900 | M03 (global + B) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.954 | 0.931-0.967 | -0.31 | -4.49 |
| 0.900 | M03 (global + B) | SSEN primary | 8 | 8 | 0 | 0 | 0.966 | 0.949-0.983 | -0.28 | -1.87 |
| 0.900 | M01 (global conformal) | confirmatory primary | 14 | 14 | 0 | 0 | 0.932 | 0.872-0.964 | -1.14 | -5.55 |
| 0.900 | M01 (global conformal) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.912 | 0.864-0.966 | -1.18 | -3.16 |
| 0.900 | M01 (global conformal) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.948 | 0.923-0.964 | -1.40 | -4.04 |
| 0.900 | M01 (global conformal) | SSEN primary | 8 | 8 | 0 | 0 | 0.964 | 0.940-0.982 | -0.66 | -1.59 |
| 0.900 | M05 (ACI) | confirmatory primary | 14 | 14 | 0 | 0 | 0.932 | 0.871-0.962 | -0.73 | -5.45 |
| 0.900 | M05 (ACI) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.911 | 0.863-0.966 | -0.85 | -3.14 |
| 0.900 | M05 (ACI) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.947 | 0.922-0.962 | -0.83 | -4.06 |
| 0.900 | M05 (ACI) | SSEN primary | 8 | 8 | 0 | 0 | 0.964 | 0.941-0.982 | -0.29 | -1.79 |
| 0.900 | AgACI (AgACI) | confirmatory primary | 14 | 14 | 0 | 0 | 0.932 | 0.866-0.966 | -0.49 | -5.20 |
| 0.900 | AgACI (AgACI) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.912 | 0.860-0.968 | -0.47 | -2.93 |
| 0.900 | AgACI (AgACI) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.949 | 0.923-0.966 | -0.54 | -3.96 |
| 0.900 | AgACI (AgACI) | SSEN primary | 8 | 8 | 0 | 0 | 0.965 | 0.943-0.982 | -0.24 | -1.69 |
| 0.900 | M06 (Conformal PID (P+I)) | confirmatory primary | 14 | 14 | 0 | 0 | 0.927 | 0.792-0.963 | -0.27 | -4.42 |
| 0.900 | M06 (Conformal PID (P+I)) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.879 | 0.872-0.962 | -0.10 | -2.18 |
| 0.900 | M06 (Conformal PID (P+I)) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.947 | 0.927-0.962 | -0.22 | -3.33 |
| 0.900 | M06 (Conformal PID (P+I)) | SSEN primary | 8 | 8 | 0 | 0 | 0.963 | 0.938-0.979 | -0.32 | -1.64 |
| 0.900 | PID-SC (Conformal PID + scorecaster) | confirmatory primary | 14 | 14 | 0 | 3 | 0.844 | 0.735-0.921 | -0.14 | -4.63 |
| 0.900 | PID-SC (Conformal PID + scorecaster) | confirmatory secondary | 4 | 4 | 0 | 4 | 0.796 | 0.716-0.859 | +0.04 | -2.50 |
| 0.900 | PID-SC (Conformal PID + scorecaster) | N-HiTS held-out | 6 | 6 | 0 | 2 | 0.842 | 0.792-0.908 | -0.14 | -3.85 |
| 0.900 | PID-SC (Conformal PID + scorecaster) | SSEN primary | 8 | 8 | 0 | 0 | 0.919 | 0.904-0.926 | -0.18 | -1.74 |
| 0.900 | M07 (CQR) | confirmatory primary | 14 | 11 | 2 | 0 | 0.972 | 0.876-1.039 | -4.46 | -4.05 |
| 0.900 | M07 (CQR) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.927 | 0.891-0.957 | -4.43 | -4.54 |
| 0.900 | M07 (CQR) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.962 | 0.950-0.975 | -4.36 | -4.35 |
| 0.900 | M07 (CQR) | SSEN primary | 8 | 8 | 0 | 0 | 0.912 | 0.860-0.948 | -4.67 | -8.44 |
| 0.900 | CC (conditional conformal) | confirmatory primary | 14 | 14 | 0 | 0 | 0.948 | 0.878-0.976 | -2.24 | -0.33 |
| 0.900 | CC (conditional conformal) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.924 | 0.873-0.975 | -2.35 | -0.08 |
| 0.900 | CC (conditional conformal) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.952 | 0.929-0.972 | -2.23 | -0.35 |
| 0.900 | CC (conditional conformal) | SSEN primary | 8 | 8 | 0 | 0 | 0.973 | 0.960-0.987 | -1.04 | -0.01 |
| 0.900 | CC+B (conditional conformal + B) | confirmatory primary | 14 | 13 | 0 | 2 | 0.956 | 0.885-0.999 | -0.14 | -0.57 |
| 0.900 | CC+B (conditional conformal + B) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.933 | 0.883-0.981 | -0.25 | -0.35 |
| 0.900 | CC+B (conditional conformal + B) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.962 | 0.942-0.983 | -0.21 | -0.71 |
| 0.900 | CC+B (conditional conformal + B) | SSEN primary | 8 | 7 | 0 | 2 | 0.978 | 0.969-0.991 | -0.05 | -0.14 |
| 0.900 | A1+B (level-only localisation + B) | confirmatory primary | 14 | 13 | 0 | 1 | 0.961 | 0.892-0.993 | -0.22 | -1.87 |
| 0.900 | A1+B (level-only localisation + B) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.932 | 0.891-0.980 | -0.23 | -0.53 |
| 0.900 | A1+B (level-only localisation + B) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.965 | 0.948-0.980 | -0.26 | -1.85 |
| 0.900 | A1+B (level-only localisation + B) | SSEN primary | 8 | 7 | 0 | 2 | 0.976 | 0.968-0.991 | -0.09 | -0.41 |
| 0.800 | M03 (global + B) | confirmatory primary | 14 | 14 | 0 | 3 | 0.949 | 0.894-0.980 | -0.20 | -6.71 |
| 0.800 | M03 (global + B) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.941 | 0.901-0.979 | -0.25 | -3.92 |
| 0.800 | M03 (global + B) | N-HiTS held-out | 6 | 6 | 0 | 1 | 0.970 | 0.958-0.982 | -0.14 | -4.39 |
| 0.800 | M03 (global + B) | SSEN primary | 8 | 8 | 0 | 0 | 0.977 | 0.959-0.989 | -0.21 | -2.79 |
| 0.800 | M01 (global conformal) | confirmatory primary | 14 | 14 | 0 | 0 | 0.943 | 0.894-0.978 | -1.24 | -6.68 |
| 0.800 | M01 (global conformal) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.937 | 0.896-0.977 | -1.50 | -3.80 |
| 0.800 | M01 (global conformal) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.966 | 0.952-0.980 | -1.23 | -4.04 |
| 0.800 | M01 (global conformal) | SSEN primary | 8 | 8 | 0 | 0 | 0.977 | 0.949-0.988 | -0.64 | -2.67 |
| 0.800 | M05 (ACI) | confirmatory primary | 14 | 14 | 0 | 0 | 0.943 | 0.893-0.978 | -0.78 | -6.57 |
| 0.800 | M05 (ACI) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.937 | 0.895-0.977 | -1.02 | -3.80 |
| 0.800 | M05 (ACI) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.965 | 0.951-0.980 | -0.71 | -4.07 |
| 0.800 | M05 (ACI) | SSEN primary | 8 | 8 | 0 | 0 | 0.977 | 0.949-0.988 | -0.45 | -2.90 |
| 0.800 | AgACI (AgACI) | confirmatory primary | 14 | 14 | 0 | 1 | 0.945 | 0.893-0.979 | -0.46 | -6.51 |
| 0.800 | AgACI (AgACI) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.938 | 0.896-0.978 | -0.60 | -3.69 |
| 0.800 | AgACI (AgACI) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.967 | 0.953-0.981 | -0.42 | -4.01 |
| 0.800 | AgACI (AgACI) | SSEN primary | 8 | 8 | 0 | 2 | 0.977 | 0.951-0.988 | -0.16 | -2.82 |
| 0.800 | M06 (Conformal PID (P+I)) | confirmatory primary | 14 | 14 | 0 | 6 | 0.945 | 0.872-0.970 | +0.01 | -5.76 |
| 0.800 | M06 (Conformal PID (P+I)) | confirmatory secondary | 4 | 4 | 0 | 3 | 0.926 | 0.877-0.968 | +0.15 | -2.87 |
| 0.800 | M06 (Conformal PID (P+I)) | N-HiTS held-out | 6 | 6 | 0 | 4 | 0.960 | 0.937-0.973 | +0.23 | -3.52 |
| 0.800 | M06 (Conformal PID (P+I)) | SSEN primary | 8 | 8 | 0 | 1 | 0.972 | 0.949-0.985 | -0.08 | -2.57 |
| 0.800 | PID-SC (Conformal PID + scorecaster) | confirmatory primary | 14 | 14 | 0 | 10 | 0.853 | 0.764-0.927 | +0.35 | -5.51 |
| 0.800 | PID-SC (Conformal PID + scorecaster) | confirmatory secondary | 4 | 4 | 0 | 4 | 0.832 | 0.778-0.894 | +0.38 | -3.35 |
| 0.800 | PID-SC (Conformal PID + scorecaster) | N-HiTS held-out | 6 | 6 | 0 | 6 | 0.857 | 0.798-0.915 | +0.46 | -3.77 |
| 0.800 | PID-SC (Conformal PID + scorecaster) | SSEN primary | 8 | 8 | 0 | 5 | 0.939 | 0.925-0.944 | +0.01 | -2.26 |
| 0.800 | M07 (CQR) | confirmatory primary | 14 | 8 | 6 | 0 | 0.987 | 0.881-1.051 | -5.49 | -4.43 |
| 0.800 | M07 (CQR) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.926 | 0.894-0.962 | -5.36 | -5.89 |
| 0.800 | M07 (CQR) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.975 | 0.951-0.992 | -5.42 | -4.81 |
| 0.800 | M07 (CQR) | SSEN primary | 8 | 8 | 0 | 0 | 0.931 | 0.876-0.975 | -5.91 | -10.80 |
| 0.800 | CC (conditional conformal) | confirmatory primary | 14 | 14 | 0 | 0 | 0.961 | 0.904-0.988 | -3.14 | +0.16 |
| 0.800 | CC (conditional conformal) | confirmatory secondary | 4 | 4 | 0 | 0 | 0.951 | 0.910-0.987 | -2.96 | +0.34 |
| 0.800 | CC (conditional conformal) | N-HiTS held-out | 6 | 6 | 0 | 0 | 0.971 | 0.958-0.989 | -2.64 | +0.67 |
| 0.800 | CC (conditional conformal) | SSEN primary | 8 | 8 | 0 | 0 | 0.983 | 0.967-0.993 | -1.33 | -0.14 |
| 0.800 | CC+B (conditional conformal + B) | confirmatory primary | 14 | 12 | 0 | 4 | 0.974 | 0.909-1.000 | -0.20 | -0.36 |
| 0.800 | CC+B (conditional conformal + B) | confirmatory secondary | 4 | 3 | 0 | 0 | 0.957 | 0.917-0.990 | -0.36 | -0.06 |
| 0.800 | CC+B (conditional conformal + B) | N-HiTS held-out | 6 | 4 | 0 | 0 | 0.978 | 0.967-0.993 | -0.19 | +0.06 |
| 0.800 | CC+B (conditional conformal + B) | SSEN primary | 8 | 6 | 0 | 4 | 0.985 | 0.978-0.994 | -0.06 | -0.15 |
| 0.800 | A1+B (level-only localisation + B) | confirmatory primary | 14 | 13 | 0 | 6 | 0.969 | 0.910-0.992 | -0.13 | -2.33 |
| 0.800 | A1+B (level-only localisation + B) | confirmatory secondary | 4 | 3 | 0 | 0 | 0.954 | 0.918-0.990 | -0.27 | -0.63 |
| 0.800 | A1+B (level-only localisation + B) | N-HiTS held-out | 6 | 5 | 0 | 1 | 0.979 | 0.969-0.994 | -0.14 | -0.99 |
| 0.800 | A1+B (level-only localisation + B) | SSEN primary | 8 | 6 | 0 | 3 | 0.985 | 0.977-0.994 | -0.08 | -0.91 |
| 0.600 | M03 (global + B) | confirmatory primary | 10 | 10 | 0 | 3 | 0.962 | 0.930-0.988 | -0.25 | -5.86 |
| 0.600 | M01 (global conformal) | confirmatory primary | 10 | 10 | 0 | 0 | 0.957 | 0.929-0.986 | -2.46 | -6.07 |
| 0.600 | M05 (ACI) | confirmatory primary | 10 | 10 | 0 | 3 | 0.960 | 0.930-0.988 | -0.30 | -5.80 |
| 0.600 | AgACI (AgACI) | confirmatory primary | 10 | 10 | 0 | 2 | 0.960 | 0.930-0.988 | -0.53 | -5.92 |
| 0.600 | M06 (Conformal PID (P+I)) | confirmatory primary | 10 | 10 | 0 | 8 | 0.956 | 0.910-0.976 | +0.51 | -5.18 |
| 0.600 | PID-SC (Conformal PID + scorecaster) | confirmatory primary | 10 | 10 | 0 | 10 | 0.915 | 0.861-0.952 | +1.05 | -5.67 |
| 0.600 | CC (conditional conformal) | confirmatory primary | 10 | 10 | 0 | 0 | 0.967 | 0.939-0.993 | -4.02 | +0.56 |
| 0.600 | CC+B (conditional conformal + B) | confirmatory primary | 10 | 9 | 0 | 2 | 0.975 | 0.942-0.996 | -0.11 | -0.06 |
| 0.600 | A1+B (level-only localisation + B) | confirmatory primary | 10 | 8 | 0 | 4 | 0.974 | 0.942-0.996 | -0.21 | -1.52 |
