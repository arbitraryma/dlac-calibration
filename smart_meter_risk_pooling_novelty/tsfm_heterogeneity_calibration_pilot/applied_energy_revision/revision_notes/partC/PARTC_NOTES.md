# Part C: extra analyses (review 2). All exploratory and post hoc; none changes a conclusion of the paper.

Sources are read-only stored outputs of the main checkout; nothing was re-tuned. CSVs in this folder.

## C1. Worst-group coverage error over partitions Layer 1 does not use (90 %, Interface-I backbones)

`C1_worst_group_error.csv` (per backbone), `C1_worst_group_error_medians.csv`. Metric: max over groups of
|coverage - 90| in pp, test days, pooled over unit-windows. Source: `applied_energy_revision/results/figdata/strata_{base,ptst,full}.csv`
(families `slot` = 8 time-of-day slots, `weekend`; `d` = disagreement deciles shown for reference). Full London has
no N-HiTS/PatchTST runs.

Medians over backbones (pp):

| data set | partition | Global-CP | + L1 | + L2 | DLAC |
|---|---|---|---|---|---|
| London | 8 slots | 0.32 | 0.81 | 0.45 | 0.37 |
| London | weekday/weekend | 1.60 | 1.12 | 2.15 | 1.29 |
| Full London | 8 slots | 0.06 | 0.57 | 0.25 | 0.27 |
| Full London | weekday/weekend | 1.69 | 0.82 | 2.11 | 1.12 |
| Ausgrid | 8 slots | 0.36 | 0.72 | 0.51 | 0.48 |
| Ausgrid | weekday/weekend | 2.20 | 0.94 | 2.49 | 1.08 |
| SSEN | 8 slots | 0.43 | 0.35 | 0.34 | 0.31 |
| SSEN | weekday/weekend | 0.95 | 0.42 | 1.12 | 0.40 |
| (ref.) London | disagreement deciles | 4.29 | 1.80 | 4.25 | 1.19 |

Reading: slot coverage is already within 0.5 pp under Global-CP (the score grid is slot-specific), and Layer 1 makes it
slightly worse (0.3-0.5 pp) in the household data, not on SSEN. Weekday/weekend error falls by about a third to a half
with DLAC (Layer 1 conditions on calendar-correlated states). No partition shows an error near the disagreement-decile
error of Global-CP. Suggested supplement sentence: "On partitions that Layer 1 does not use, DLAC's worst-group error
is at most 0.5 pp across the eight time-of-day slots and 0.4-1.3 pp between weekdays and weekends (medians), against
0.1-0.4 pp and 1.0-2.2 pp for Global-CP."

**Temperature deciles: not done.** The stored outputs reduce hits per (day, unit) and per stored stratum; temperature
is not a stored stratum, so this needs a re-evaluation pass on IBEX (same frozen eta and settings, only an extra
stratum in `fvlib.compact2`). Not run: user decision.

## C2. Seasonal-naive benchmark for Table 3

Script `scripts/c2_seasonal_naive.py` (forecast = same half-hour 7 days earlier). Done on IBEX (job 57794665): London nMSE 1.570, Ausgrid 1.870, SSEN 0.667; MAE 0.122, 0.212, 0.051 kWh. Added to Table 3.

## C3. Pooled vs median per-unit IS ratio (Table 4 last column)

`C3_robust_is_ratio.csv`: pooled ratio (Table 4) and median over unit-windows of IS_DLAC / IS_ref, with IQR and win rate,
at 80 % and 90 % against Global-CP + L2 and Global-CP. Source: `results/analysis/{contrasts,hetero}_{base,ptst,full}.csv`.

At 90 % vs Global-CP + L2, medians over backbones: pooled / median-unit = London 0.954 / 0.955, Ausgrid 0.926 / 0.923,
SSEN 0.962 / 0.965, full London 0.950 / 0.941. The two agree within 0.01 for every backbone except Local LightGBM in full
London: pooled 1.167 vs median-unit 0.947 (87 % of unit-windows better), the near-zero-meter case of Section 7.3.

## C4. Persistence-temperature alternative (prepared; not swapped in)

`C4_persistence_temperature.csv`, from `final_validation/tables/T15b_temperature_sensitivity.csv` (stage-1 Ridge and
LightGBM models refitted with the temperature 24 h earlier; disagreement set rebuilt accordingly; same eta grid, rule
and code). Scope: 90 %, London-200 and Ausgrid, backbones Global Ridge, Global and Local LightGBM, Chronos-2 (point,
affected through the disagreement state), Chronos-2 native. N-HiTS, PatchTST and TimesFM were not rerun.

Differences (DLAC vs Global-CP + L2, Global-CP, CC, AgACI): |dIS ratio| <= 0.008, |dRMSCE| <= 0.19 pp,
|dSCE| <= 0.79 pp. All Table-4 rows keep their sign and significance decision. One decision flip in an exploratory
comparator row: Ausgrid, Chronos-2 native, DLAC vs AgACI (met -> not met; IS 0.990 -> 0.995). Largest shifts: Ausgrid
Chronos-2 point (IS 0.873 -> 0.880 vs Global-CP + L2; SCE -5.4 -> -4.7 pp) and London Local LightGBM (SCE -6.3 -> -7.1 pp).
Recommendation: keep the oracle-temperature tables as primary (preregistered) and report this as a sensitivity table;
swapping would make Tables 4/5 mix two temperature inputs, because the other backbones were not rerun.
