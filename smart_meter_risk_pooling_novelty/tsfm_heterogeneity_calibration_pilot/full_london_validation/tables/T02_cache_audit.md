### T02. Cache audit (details and checksums: CACHE_REUSE_AUDIT.md, results/manifest_pre.csv)

| cache | windows | households cached | action | status |
|---|---|---|---|---|
| Ridge/LightGBM G/K/L, realised temperature | w0-w7 | all eligible | yes | Config B |
| Ridge/LightGBM G/K/L, persistence temperature | w0,w1,w3,w4,w5,w7 | all eligible | yes | Config A |
| LightGBM pooled quantiles (CQR base) | w0-w7 | all eligible | yes (oracle temperature in both configs) | labelled |
| Chronos-2 / TimesFM-2.5 full panel, dev | w2, w6 | all eligible | yes | reused |
| Chronos-2 / TimesFM-2.5, confirmatory | w0,w1,w3,w4,w5,w7 | 200 cached | generated for all (12 GPU jobs) | new |
| N-HiTS G (frozen) + L-ft | w0,w1,w3,w4,w5,w7 | 200 cached; G trained on all | G retrained with the original script; L-ft per household (seed 0) | new, Config B |
| AdaptV pools P0/P6 (A,B), P3 (B), P2/P7 (B) | all | 200 cached | rebuilt on the full population with unchanged rpool | new |
| 200-household calibration outputs | all | 200 | reference only, checksummed | read only |
