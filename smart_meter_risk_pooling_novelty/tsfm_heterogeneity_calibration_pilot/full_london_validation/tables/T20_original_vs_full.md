### T20. Original 200-household results vs full London (90 %), separating effects

orig 200 (B) -> full B on 200: calibration population (and AdaptV / FM inference population) changes, evaluation population fixed. full B on 200 -> full B: evaluation population changes. nested 200 (A) -> full A on 200: calibration population effect under Config A. Restricted results have no SCE (stratum arrays are household-aggregated). Global models are not retrained, so a retraining effect is zero by construction.

| contrast | backbone | IS orig 200 (B) | met orig 200 (B) | IS full B on 200 | met full B on 200 | IS full B | met full B | IS nested 200 (A) | met nested 200 (A) | IS full A on 200 | met full A on 200 | IS full A | met full A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M12 vs M03 | F01 | 0.942 | yes | 0.935 | yes | 0.950 | yes |  |  | 0.935 | yes | 0.950 | yes |
| M12 vs M03 | F03 | 0.955 | yes | 0.947 | yes | 0.963 | yes | 0.955 | yes | 0.950 | yes | 0.967 | yes |
| M12 vs M03 | F05 | 0.954 | yes | 0.943 | yes | 1.127 | no |  |  | 0.950 | yes | 1.167 | no |
| M12 vs M03 | F07a | 0.892 | yes | 0.888 | yes | 0.892 | yes | 0.892 | yes | 0.888 | yes | 0.892 | yes |
| M12 vs M03 | F08 | 0.927 | yes | 0.918 | yes | 0.930 | yes |  |  | 0.918 | yes | 0.929 | yes |
| M12 vs M03 | AV-P0 | 0.962 | yes | 0.964 | yes | 0.984 | yes |  |  | 0.964 | yes | 0.984 | yes |
| M12 vs M03 | AV-P6 | 0.967 | yes | 0.966 | yes | 0.974 | yes | 0.968 | yes | 0.966 | yes | 0.974 | yes |
| M12 vs M03 | C2N | 1.000 | no | 0.998 | no | 0.998 | no | 1.000 | no | 0.998 | no | 0.998 | no |
| M12 vs M03 | TFN | 0.983 | yes | 0.975 | yes | 0.982 | yes |  |  | 0.975 | yes | 0.982 | yes |
| M12 vs M03 | F06 | 0.960 | yes | 0.958 | yes | 0.965 | yes |  |  |  |  |  |  |
| M12 vs M03 | AV-P2 | 0.965 | yes | 0.963 | yes | 0.988 | yes |  |  |  |  |  |  |
| M12 vs M03 | AV-P7 | 0.967 | yes | 0.966 | yes | 0.974 | yes |  |  |  |  |  |  |
| M12 vs M01 | F01 | 0.938 | yes | 0.932 | yes | 0.946 | yes |  |  | 0.932 | yes | 0.945 | yes |
| M12 vs M01 | F03 | 0.952 | yes | 0.946 | yes | 0.957 | yes | 0.952 | yes | 0.948 | yes | 0.960 | yes |
| M12 vs M01 | F05 | 0.942 | yes | 0.935 | yes | 1.111 | no |  |  | 0.941 | yes | 1.149 | no |
| M12 vs M01 | F07a | 0.887 | yes | 0.884 | yes | 0.889 | yes | 0.887 | yes | 0.884 | yes | 0.889 | yes |
| M12 vs M01 | F08 | 0.922 | yes | 0.915 | yes | 0.928 | yes |  |  | 0.915 | yes | 0.927 | yes |
| M12 vs M01 | AV-P0 | 0.958 | yes | 0.959 | yes | 0.979 | yes |  |  | 0.959 | yes | 0.979 | yes |
| M12 vs M01 | AV-P6 | 0.964 | yes | 0.963 | yes | 0.972 | yes | 0.964 | yes | 0.963 | yes | 0.971 | yes |
| M12 vs M01 | C2N | 0.999 | no | 0.998 | yes | 0.998 | yes | 0.999 | no | 0.998 | yes | 0.998 | yes |
| M12 vs M01 | TFN | 0.980 | yes | 0.972 | yes | 0.979 | yes |  |  | 0.972 | yes | 0.979 | yes |
| M12 vs M01 | F06 | 0.950 | yes | 0.949 | yes | 0.956 | yes |  |  |  |  |  |  |
| M12 vs M01 | AV-P2 | 0.958 | yes | 0.958 | yes | 0.984 | yes |  |  |  |  |  |  |
| M12 vs M01 | AV-P7 | 0.964 | yes | 0.962 | yes | 0.971 | yes |  |  |  |  |  |  |
| M09 vs M01 | F01 | 0.949 | yes | 0.941 | yes | 0.974 | yes |  |  | 0.941 | yes | 0.975 | yes |
| M09 vs M01 | F03 | 0.962 | yes | 0.954 | yes | 0.988 | yes | 0.963 | yes | 0.956 | yes | 0.998 | yes |
| M09 vs M01 | F05 | 0.960 | yes | 0.945 | yes | 1.140 | no |  |  | 0.952 | yes | 1.178 | no |
| M09 vs M01 | F07a | 0.893 | yes | 0.890 | yes | 0.895 | yes | 0.893 | yes | 0.890 | yes | 0.895 | yes |
| M09 vs M01 | F08 | 0.930 | yes | 0.923 | yes | 0.943 | yes |  |  | 0.923 | yes | 0.944 | yes |
| M09 vs M01 | AV-P0 | 0.967 | yes | 0.966 | yes | 1.020 | no |  |  | 0.966 | yes | 1.020 | no |
| M09 vs M01 | AV-P6 | 0.971 | yes | 0.968 | yes | 0.987 | yes | 0.971 | yes | 0.967 | yes | 0.987 | yes |
| M09 vs M01 | C2N | 0.999 | no | 0.998 | no | 0.998 | no | 0.999 | no | 0.998 | no | 0.998 | no |
| M09 vs M01 | TFN | 0.985 | yes | 0.977 | yes | 0.984 | yes |  |  | 0.977 | yes | 0.984 | yes |
| M09 vs M01 | F06 | 0.963 | yes | 0.960 | yes | 0.967 | yes |  |  |  |  |  |  |
| M09 vs M01 | AV-P2 | 0.968 | yes | 0.964 | yes | 0.993 | yes |  |  |  |  |  |  |
| M09 vs M01 | AV-P7 | 0.970 | yes | 0.967 | yes | 0.987 | yes |  |  |  |  |  |  |
| M03 vs M01 | F01 | 0.996 | yes | 0.997 | yes | 0.995 | yes |  |  | 0.997 | yes | 0.995 | yes |
| M03 vs M01 | F03 | 0.997 | yes | 0.998 | yes | 0.993 | yes | 0.997 | yes | 0.998 | yes | 0.993 | yes |
| M03 vs M01 | F05 | 0.987 | yes | 0.991 | yes | 0.985 | yes |  |  | 0.991 | yes | 0.984 | yes |
| M03 vs M01 | F07a | 0.995 | yes | 0.996 | yes | 0.996 | yes | 0.995 | yes | 0.996 | yes | 0.996 | yes |
| M03 vs M01 | F08 | 0.994 | yes | 0.996 | yes | 0.997 | yes |  |  | 0.996 | yes | 0.997 | yes |
| M03 vs M01 | AV-P0 | 0.996 | yes | 0.995 | yes | 0.995 | yes |  |  | 0.995 | yes | 0.994 | yes |
| M03 vs M01 | AV-P6 | 0.996 | yes | 0.997 | yes | 0.997 | yes | 0.997 | yes | 0.997 | yes | 0.997 | yes |
| M03 vs M01 | C2N | 1.000 | yes | 1.000 | yes | 1.000 | yes | 1.000 | yes | 1.000 | yes | 1.000 | yes |
| M03 vs M01 | TFN | 0.996 | yes | 0.997 | yes | 0.997 | yes |  |  | 0.997 | yes | 0.997 | yes |
| M03 vs M01 | F06 | 0.990 | yes | 0.990 | yes | 0.991 | yes |  |  |  |  |  |  |
| M03 vs M01 | AV-P2 | 0.993 | yes | 0.995 | yes | 0.996 | yes |  |  |  |  |  |  |
| M03 vs M01 | AV-P7 | 0.996 | yes | 0.997 | yes | 0.997 | yes |  |  |  |  |  |  |
| M12 vs M09 | F01 | 0.989 | yes | 0.990 | yes | 0.971 | yes |  |  | 0.991 | yes | 0.970 | yes |
| M12 vs M09 | F03 | 0.990 | yes | 0.991 | yes | 0.968 | yes | 0.989 | yes | 0.991 | yes | 0.962 | yes |
| M12 vs M09 | F05 | 0.981 | yes | 0.989 | yes | 0.975 | yes |  |  | 0.989 | yes | 0.975 | yes |
| M12 vs M09 | F07a | 0.993 | yes | 0.994 | yes | 0.993 | yes | 0.994 | yes | 0.994 | yes | 0.993 | yes |
| M12 vs M09 | F08 | 0.991 | yes | 0.992 | yes | 0.983 | yes |  |  | 0.992 | yes | 0.982 | yes |
| M12 vs M09 | AV-P0 | 0.991 | yes | 0.992 | yes | 0.960 | yes |  |  | 0.992 | yes | 0.960 | yes |
| M12 vs M09 | AV-P6 | 0.993 | yes | 0.995 | yes | 0.984 | yes | 0.993 | yes | 0.995 | yes | 0.984 | yes |
| M12 vs M09 | C2N | 1.000 | yes | 1.000 | yes | 1.000 | yes | 1.000 | no | 1.000 | yes | 1.000 | yes |
| M12 vs M09 | TFN | 0.995 | yes | 0.995 | yes | 0.995 | yes |  |  | 0.995 | yes | 0.995 | yes |
| M12 vs M09 | F06 | 0.986 | yes | 0.989 | yes | 0.988 | yes |  |  |  |  |  |  |
| M12 vs M09 | AV-P2 | 0.990 | yes | 0.993 | yes | 0.991 | yes |  |  |  |  |  |  |
| M12 vs M09 | AV-P7 | 0.993 | yes | 0.995 | yes | 0.984 | yes |  |  |  |  |  |  |
| M12 vs AgACI | F01 | 0.940 | yes | 0.932 | yes | 0.946 | yes |  |  | 0.933 | yes | 0.946 | yes |
| M12 vs AgACI | F03 | 0.954 | yes | 0.946 | yes | 0.957 | yes | 0.954 | yes | 0.947 | yes | 0.959 | yes |
| M12 vs AgACI | F05 | 0.948 | yes | 0.934 | yes | 1.108 | no |  |  | 0.943 | yes | 1.147 | no |
| M12 vs AgACI | F07a | 0.892 | yes | 0.884 | yes | 0.885 | yes | 0.892 | yes | 0.884 | yes | 0.885 | yes |
| M12 vs AgACI | F08 | 0.926 | yes | 0.909 | yes | 0.920 | yes |  |  | 0.909 | yes | 0.919 | yes |
| M12 vs AgACI | AV-P0 | 0.960 | yes | 0.958 | yes | 0.978 | yes |  |  | 0.959 | yes | 0.977 | yes |
| M12 vs AgACI | AV-P6 | 0.966 | yes | 0.958 | yes | 0.966 | yes | 0.967 | yes | 0.962 | yes | 0.966 | yes |
| M12 vs AgACI | C2N | 0.999 | no | 0.996 | no | 0.996 | no | 0.999 | no | 0.996 | no | 0.996 | no |
| M12 vs AgACI | TFN | 0.983 | yes | 0.974 | yes | 0.979 | yes |  |  | 0.974 | yes | 0.979 | yes |
| M12 vs AgACI | F06 | 0.953 | yes | 0.941 | yes | 0.949 | yes |  |  |  |  |  |  |
| M12 vs AgACI | AV-P2 | 0.964 | yes | 0.957 | yes | 0.981 | yes |  |  |  |  |  |  |
| M12 vs AgACI | AV-P7 | 0.966 | yes | 0.957 | yes | 0.966 | yes |  |  |  |  |  |  |
| M12 vs CC+B | F01 | 0.963 | yes | 0.954 | yes | 0.966 | yes |  |  | 0.956 | yes | 0.967 | yes |
| M12 vs CC+B | F03 | 0.977 | yes | 0.967 | yes | 0.981 | yes | 0.977 | yes | 0.969 | yes | 0.984 | yes |
| M12 vs CC+B | F05 | 0.999 | no | 0.983 | yes | 1.171 | no |  |  | 0.990 | yes | 1.212 | no |
| M12 vs CC+B | F07a | 0.920 | yes | 0.912 | yes | 0.912 | yes | 0.920 | yes | 0.912 | yes | 0.912 | yes |
| M12 vs CC+B | F08 | 0.945 | yes | 0.929 | yes | 0.938 | yes |  |  | 0.929 | yes | 0.937 | yes |
| M12 vs CC+B | AV-P0 | 0.977 | yes | 0.982 | yes | 0.999 | no |  |  | 0.982 | yes | 1.000 | no |
| M12 vs CC+B | AV-P6 | 0.979 | yes | 0.977 | yes | 0.983 | yes | 0.981 | yes | 0.976 | yes | 0.983 | yes |
| M12 vs CC+B | C2N | 0.999 | no | 0.997 | no | 0.997 | no | 0.999 | no | 0.997 | no | 0.997 | no |
| M12 vs CC+B | TFN | 0.995 | no | 0.986 | yes | 0.992 | no |  |  | 0.987 | yes | 0.992 | no |
| M12 vs CC+B | F06 | 0.968 | yes | 0.975 | yes | 0.980 | yes |  |  |  |  |  |  |
| M12 vs CC+B | AV-P2 | 0.983 | yes | 0.978 | yes | 1.001 | no |  |  |  |  |  |  |
| M12 vs CC+B | AV-P7 | 0.980 | yes | 0.976 | yes | 0.983 | yes |  |  |  |  |  |  |
| M14 vs M12 | F01 | 0.996 | no | 0.995 | no | 0.994 | no |  |  | 0.995 | no | 0.994 | no |
| M14 vs M12 | F03 | 0.994 | no | 0.996 | no | 0.995 | no | 0.994 | no | 0.995 | no | 0.995 | no |
| M14 vs M12 | F05 | 0.992 | no | 0.991 | yes | 0.939 | yes |  |  | 0.991 | no | 0.925 | yes |
| M14 vs M12 | F07a | 0.996 | no | 0.997 | no | 0.998 | no | 0.996 | no | 0.997 | no | 0.998 | no |
| M14 vs M12 | F08 | 0.992 | no | 0.996 | no | 0.997 | no |  |  | 0.995 | no | 0.996 | no |
| M14 vs M12 | AV-P0 | 0.997 | no | 0.996 | no | 0.995 | no |  |  | 0.996 | no | 0.995 | no |
| M14 vs M12 | AV-P6 | 0.999 | no | 0.998 | no | 0.998 | no | 0.999 | no | 0.997 | no | 0.998 | no |
| M14 vs M12 | C2N | 0.999 | no | 1.000 | no | 1.000 | no | 0.999 | no | 1.000 | no | 1.000 | no |
| M14 vs M12 | TFN | 0.992 | no | 0.996 | no | 0.996 | no |  |  | 0.996 | no | 0.997 | no |
| M14 vs M12 | F06 | 0.998 | no | 0.998 | no | 0.998 | no |  |  |  |  |  |  |
| M14 vs M12 | AV-P2 | 0.996 | no | 0.997 | no | 0.996 | no |  |  |  |  |  |  |
| M14 vs M12 | AV-P7 | 0.999 | no | 0.998 | no | 0.998 | no |  |  |  |  |  |  |
