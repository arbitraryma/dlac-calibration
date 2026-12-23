### T06. AdaptV pairwise comparisons (ratio of mean household nMSE, A / B)

Geometric mean over windows; paired moving-block bootstrap over test days (L = 7, B = 2000); Holm over the main comparison list. HINDSIGHT candidates are oracle and descriptive only.

| config | comparison | nMSE ratio | 95 % basic CI | Holm p | household win rate | date win rate |
|---|---|---|---|---|---|---|
| A | (1) AdaptV(P0) vs best conventional single (val-selected) | 0.8677 | [0.8653, 0.8711] | 0.0045 | 0.881 | 1.000 |
| A | (3) AdaptV(P6) vs AdaptV(P0) | 0.8993 | [0.8977, 0.9022] | 0.0045 | 0.915 | 1.000 |
| A | (6a) AdaptV(P3) vs Chronos-2 median | 0.9494 | [0.9486, 0.9516] | 0.0045 | 0.919 | 1.000 |
| A | (6b) AdaptV(P3) vs TimesFM-2.5 | 0.9987 | [0.9980, 0.9995] | 0.0045 | 0.352 | 0.631 |
| A | (6c) AdaptV(P3) vs Chronos-2 quantile-average | 1.0165 | [1.0147, 1.0172] | 0.0045 | 0.206 | 0.018 |
| A | (7a) AdaptV(P6) vs Chronos-2 quantile-average | 1.0142 | [1.0129, 1.0154] | 0.0045 | 0.265 | 0.030 |
| A | (8a) AdaptV(P6) vs TimesFM-2.5 | 0.9965 | [0.9956, 0.9981] | 0.0045 | 0.509 | 0.786 |
| A | (9a) AdaptV(P6) vs val-selected candidate of P6 | 0.9965 | [0.9956, 0.9981] | 0.0045 | 0.509 | 0.786 |
| A | (10a) AdaptV(P6) vs hindsight-best candidate of P6 [ORACLE] | 0.9965 | [0.9956, 0.9981] | 0.0045 | 0.509 | 0.786 |
| A | (x) Chronos-2 quantile-average vs TimesFM-2.5 | 0.9825 | [0.9818, 0.9843] |  | 0.730 | 0.970 |
| A | (x) Chronos-2 quantile-average vs Chronos-2 median | 0.9340 | [0.9328, 0.9375] |  | 0.968 | 1.000 |
| A | (x) AdaptV(P6) vs LightGBM Global | 0.8175 | [0.8159, 0.8214] |  | 0.973 | 1.000 |
| B | (1) AdaptV(P0) vs best conventional single (val-selected) | 0.8642 | [0.8615, 0.8686] | 0.0080 | 0.884 | 1.000 |
| B | (2) AdaptV(P2) vs AdaptV(P0) | 0.9446 | [0.9435, 0.9479] | 0.0080 | 0.652 | 0.994 |
| B | (3) AdaptV(P6) vs AdaptV(P0) | 0.9031 | [0.9023, 0.9067] | 0.0080 | 0.913 | 1.000 |
| B | (4) AdaptV(P7) vs AdaptV(P2) | 0.9567 | [0.9554, 0.9586] | 0.0080 | 0.901 | 0.988 |
| B | (5) AdaptV(P7) vs AdaptV(P6) | 1.0007 | [1.0006, 1.0008] | 0.0080 | 0.424 | 0.268 |
| B | (6a) AdaptV(P3) vs Chronos-2 median | 0.9494 | [0.9486, 0.9516] | 0.0080 | 0.919 | 1.000 |
| B | (6b) AdaptV(P3) vs TimesFM-2.5 | 0.9987 | [0.9980, 0.9995] | 0.0080 | 0.352 | 0.631 |
| B | (6c) AdaptV(P3) vs Chronos-2 quantile-average | 1.0165 | [1.0147, 1.0172] | 0.0080 | 0.206 | 0.018 |
| B | (7a) AdaptV(P6) vs Chronos-2 quantile-average | 1.0134 | [1.0122, 1.0148] | 0.0080 | 0.273 | 0.042 |
| B | (7b) AdaptV(P7) vs Chronos-2 quantile-average | 1.0141 | [1.0129, 1.0155] | 0.0080 | 0.264 | 0.030 |
| B | (8a) AdaptV(P6) vs TimesFM-2.5 | 0.9957 | [0.9949, 0.9974] | 0.0080 | 0.519 | 0.815 |
| B | (8b) AdaptV(P7) vs TimesFM-2.5 | 0.9964 | [0.9956, 0.9981] | 0.0080 | 0.505 | 0.774 |
| B | (9a) AdaptV(P6) vs val-selected candidate of P6 | 0.9957 | [0.9949, 0.9974] | 0.0080 | 0.519 | 0.815 |
| B | (9b) AdaptV(P7) vs val-selected candidate of P7 | 0.9964 | [0.9956, 0.9981] | 0.0080 | 0.505 | 0.774 |
| B | (10a) AdaptV(P6) vs hindsight-best candidate of P6 [ORACLE] | 0.9957 | [0.9949, 0.9974] | 0.0080 | 0.519 | 0.815 |
| B | (10b) AdaptV(P7) vs hindsight-best candidate of P7 [ORACLE] | 0.9964 | [0.9956, 0.9981] | 0.0080 | 0.505 | 0.774 |
| B | (x) Chronos-2 quantile-average vs TimesFM-2.5 | 0.9825 | [0.9818, 0.9843] |  | 0.730 | 0.970 |
| B | (x) Chronos-2 quantile-average vs Chronos-2 median | 0.9340 | [0.9328, 0.9375] |  | 0.968 | 1.000 |
| B | (x) AdaptV(P6) vs LightGBM Global | 0.8218 | [0.8208, 0.8266] |  | 0.975 | 1.000 |
