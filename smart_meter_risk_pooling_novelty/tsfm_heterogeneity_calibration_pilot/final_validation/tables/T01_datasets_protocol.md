### T01. Datasets and forecasting protocol

| dataset | role | households | windows | resolution | unit | pretraining_overlap | protocol |
|---|---|---|---|---|---|---|---|
| london | confirmatory (+ dev windows) | 200 | 6 confirmatory, 2 dev | 30 min | household kWh / half-hour | London: documented overlap (Chronos/TimesFM corpora include LCL) | 56 calendar days per window: days 0-7 burn-in, 8-27 calibration/tuning (tuning 14-27), 28-55 test; day-ahead, 48 half-hours; 84-day FM context |
| ausgrid | confirmatory (+ dev windows) | 299 | 6 confirmatory, 2 dev | 30 min | household kWh / half-hour | Ausgrid: no documented overlap (not verified absent) | 56 calendar days per window: days 0-7 burn-in, 8-27 calibration/tuning (tuning 14-27), 28-55 test; day-ahead, 48 half-hours; 84-day FM context |
| ssen | external validation (frozen protocol, amendment A1) | 300 | 5 (w0, w1, w3, w4, w5; w2 excluded by A1) | 30 min | LV-feeder kWh per meter / half-hour | observations 2025-11-01..2026-08-31, after both checkpoints were published | 56 calendar days per window: days 0-7 burn-in, 8-27 calibration/tuning (tuning 14-27), 28-55 test; day-ahead, 48 half-hours; 84-day FM context |
