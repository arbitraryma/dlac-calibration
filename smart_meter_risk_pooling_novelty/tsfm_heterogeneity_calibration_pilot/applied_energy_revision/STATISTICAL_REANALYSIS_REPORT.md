# Statistical reanalysis report

The analyses here use the stored prediction-level outputs of the original runs. No model and no calibration run was
re-executed for these numbers, except PatchTST (see TRANSFORMER_VALIDATION_REPORT.md).

## 1. Unified database

`scripts/ae_extract.py` reads every stored compact evaluation file and writes long tables. Sources:

- `results/fv/<cell>/<bb>_<lev>.npz`: London-200, Ausgrid and SSEN.
- `full_london_validation/results/cfgA/fv`: full London.
- `applied_energy_revision/results/hcal/fv`: PatchTST. Analyses with root `ptst` are merged into the base data sets
  for all tables and figures.

| Table | Content |
|---|---|
| `day_<root>.parquet` | per test day: sums over units and half-hours of the misses, interval score, width, pinball losses, decision loss, shortage count, shortage and surplus |
| `unit_<root>.parquet` | per unit-window: the same quantities, with unit id, training mean and SD |
| `strata_<root>.parquet` | per test day and stratum: coverage counts and interval score; strata are disagreement decile, level, ramp, volatility, slot, weekend, realised load |
| `miss_<root>.npz` | per unit, day and half-hour miss indicators for the four core arms (full London) |

Validation against the committed tables:

- The extracted pooled metrics reproduce final_validation T04 exactly (coverage, RMSCE, SCE_max and IS). For example,
  London Global Ridge at 90 %: Global-CP 90.17 / 2.17 / 7.85 / 3.736; DLAC 90.08 / 1.16 / 1.54 / 3.506.
- They also reproduce full_london_validation T20b/T21 exactly. For example, full-London Local LightGBM, DLAC vs
  Global-CP + L2: 1.1666; excluding one household-window: 0.9637.

## 2. Inference

`scripts/ae_analysis.py` uses a paired moving-block bootstrap over test days, run within each window and vectorised
with day-weight matrices:

- block length L = 7, B = 2000, seed 20261213;
- windows are resampled independently;
- units are kept together within a day, so cross-sectional dependence is preserved.

It reports basic and percentile 95 % intervals. RMSCE is a root of a mean square, so its bootstrap distribution is
biased upwards. Its basic intervals can therefore exclude the point estimate, and claims are not based on them.
Figures use percentile intervals.

## 3. Four-arm factorial and interaction

Output: `results/analysis/interaction_<root>.csv`.

Interaction = L(DLAC) − L(Global-CP + L1) − L(Global-CP + L2) + L(Global-CP), computed per bootstrap replicate from
matched outputs. IS and decision loss are expressed as % of Global-CP; RMSCE and SCE in pp.

Results at 90 %, Interface-I backbones (seven, including PatchTST; full London has no PatchTST, so five):

| Data | IS interaction median (range) | CI < 0 | RMSCE | SCE |
|---|---|---|---|---|
| London | −0.34 % (−0.71 to −0.05) | 6/7 | −0.54 | −0.68 |
| Ausgrid | −0.40 % (−0.70 to −0.31) | 7/7 | −0.78 | −1.00 |
| SSEN | −0.26 % (−0.68 to −0.08) | 7/7 | −0.62 | −0.19 |
| Full London | −1.48 % (−3.11 to −0.27) | 5/5 | −0.69 | −0.61 |

Interpretation: the layers are complementary with a small super-additive efficiency gain. The SCE interaction is
mixed in sign by backbone. **No strong synergy is claimed.**

Main effects at 90 % against Global-CP, Interface-I backbones over all three data sets (21 pairs):

| Arm | IS change | RMSCE change | SCE_max change |
|---|---|---|---|
| Layer 1 alone | −2 to −12 % | up to +1.5 pp; higher for 17 of 21 pairs (lower only for the FM point backbones in London and SSEN) | down to −6.5 pp |
| Layer 2 alone | −0.1 to −1.3 % | −0.28 to −1.31 pp | −1.2 to +0.4 pp |
| DLAC | −2 to −13 % | lower, for all pairs | lower, for all pairs |

## 4. State information

Matched decomposition: historical scale + global quantile (Global-CP) → conditional scale + global quantile (S-fitd)
→ conditional scale + localised quantile (Global-CP + L1); the same with Layer 2 (Global-CP + L2 → S-fitd+B → DLAC).

- For Track I, S-fitd uses exactly the scale of Global-CP + L1, so the triple is exact.
- For native intervals, S-fitd uses [uh, d] while Global-CP + L1 uses [uh, nat, d], so the triple is approximate.
- The decomposition is available for Global LightGBM, Chronos-2, combination P6, Chronos-2 native and TimesFM-2.5
  native.

Medians (Global LightGBM, Chronos-2, P6), 90 %:

| Data | Scale only: ΔIS / ΔSCE | + localisation: ΔIS / ΔSCE |
|---|---|---|
| London | −1.4 % / −2.8 pp | −1.7 % / −0.1 pp |
| Ausgrid | −2.9 % / −5.0 pp | −3.2 % / +0.1 pp |
| SSEN | −0.5 % / −0.5 pp | −1.6 % / −0.1 pp |

Scaling delivers state calibration and localisation delivers efficiency.

The disagreement ablation (preregistered, final_validation T08, at 90 %) compares L-yud+B with L-yu+B. Adding
disagreement lowers SCE_max for 11 of 12 backbone-data set pairs (by up to 3.1 pp), with IS changes within ±1.2 %.
TimesFM-2.5 native rows are excluded because they have no matched 90 % base.

## 5. Heterogeneity

`hetero_<root>.csv`, `hetero_quintiles_<root>.csv` and `hetero_worst_<root>.csv` give, per unit-window:

- the relative IS change, floored at 5 % of the median reference IS;
- the median, 5th/25th/75th/95th/99th percentiles and maximum;
- win rates by unit-window and by unit;
- the share made more than 5 % or 20 % worse;
- the cost win rate;
- quintiles by mean load, CV, reference IS and reference coverage error (ex post);
- the 5 worst units.

DLAC vs Global-CP + L2 at 90 %, Interface I:

- Median unit-window change: −2 % (SSEN, PatchTST) to −12 % (Ausgrid, Chronos-2).
- Win rate: 83–98 %; at most 3 % of unit-windows are more than 5 % worse.
- The gain grows with CV: the top CV quintile gains 4.5–10 %, the bottom 2.6–5 %. It does not depend on mean load.
- Weakest case: Local LightGBM in London, 17 % of unit-windows not improved.

## 6. Matched foundation-model comparisons

TimesFM-2.5 emits deciles only. Its Interface-II rows at 90 % use an unmatched base and are **excluded** from every
main and supplementary table, figure and economic summary (filter `unmatched()` in ae_tables / ae_figures /
ae_economics). TimesFM native is evaluated at 80 % (0.1/0.9) and 60 % (0.2/0.8). Chronos-2 native is evaluated at
90/80/60 %.

## 7. Outputs

- `results/analysis/*`
- `manuscript/table_data/*.csv` (all main and supplementary tables)
- `manuscript/figure_data/*.csv` (all plotted values)
