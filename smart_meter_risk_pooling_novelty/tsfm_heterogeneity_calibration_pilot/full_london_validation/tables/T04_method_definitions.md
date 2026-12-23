### T04. Calibration methods (definitions unchanged; see final_validation/FINAL_METHODS.md)

Hyper-parameter grids, selection rule and tuning days identical to the 200-household study.

| ID | method |
|---|---|
| M00 | native FM interval |
| M01 | global split conformal |
| M03 | global + B |
| M04 | native + B |
| M05 | ACI |
| AgACI | AgACI |
| M06 | PID |
| PID-SC | PID-SC |
| M07 | CQR (LightGBM quantiles) |
| CC | conditional conformal |
| CC+B | conditional conformal + B |
| M09 | Layer A |
| M12 | M12 = A + B |
| M14 | M14 = A + pooling + B |
| A1+B | level-only localisation + B |
| M11 | A + pooling |
| M12-lag2 | M12 with one extra day of feedback delay |
| L-* | Layer A with state subsets: y level, u residual scale, d disagreement, nu native width |
| S-fit* | scale-fit variant (linear in d or nu) |
