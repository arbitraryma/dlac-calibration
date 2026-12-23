# Economic value report

## Design

**Cost model.** C(a, y) = c_u (y − a)+ + c_o (a − y)+, with c_o = 1 (normalised). The expected cost is minimised at
q* = c_u / (c_u + c_o).

**Scenarios.** A calibrated (1 − α) interval supplies q* through its upper bound (τ = 1 − α/2) or lower bound
(τ = α/2):

| c_u : c_o | q* | Provision | Source |
|---|---|---|---|
| 4 : 1 | 0.8 | upper bound of the 60 % interval | `dl` at level 0.6 |
| 9 : 1 | 0.9 | upper bound of the 80 % interval | `dl` at level 0.8 |
| 19 : 1 | 0.95 | upper bound of the 90 % interval | `dl` at level 0.9 |
| 1 : 19 (reverse) | 0.05 | lower bound of the 90 % interval | pinball loss `pl` at level 0.9 (standardised units; cost ratios are scale-free) |

**Stored per unit-day quantities** (`final_validation/fvlib.compact2`, in kWh after back-transformation):

- decision loss `dl` = c_u (y − a)+ + (a − y)+;
- shortage count `sh_n`, shortage `sh` = Σ (y − a)+, surplus `ex` = Σ (a − y)+;
- `pl`, the τ = α/2 pinball loss of the lower bound (standardised).

**Metrics** (`scripts/ae_economics.py` on the paired-bootstrap outputs of `ae_analysis.py`):

- expected cost, and DLAC/reference cost ratio with paired day-block 95 % CI;
- shortage frequency (pp), shortage and surplus (kWh per unit-half-hour);
- committed-energy change = Δsurplus − Δshortage, since a − y = (a − y)+ − (y − a)+;
- unit-window cost win rate.

**Units.** kWh per unit-half-hour; for SSEN, per active meter. Twice the energy per half-hour is the average power.

**Prices.** None. The data span 2012–2013 (London, Ausgrid) and 2025–2026 (SSEN) in three countries. No price or
network-cost series aligned with each window, location and decision could be verified, so the analysis is a
**normalised scenario analysis**. Costs are hypothetical decision costs, not realised savings.

**Aggregation.** Decisions are per unit. Household quantiles are **not** summed into feeder or system quantiles.

**Not independent evidence.** The cost is a scaled pinball loss, and pinball losses at the two bounds sum to half the
interval score. The cost results translate the probabilistic results into decision units.

## Results (Interface-I backbones, medians over backbones; Table 7 / `table_data/table_econ.csv`)

| Data | c_u:c_o | Δcost vs Global-CP | B/W/n | Δcost vs Global-CP + L2 | B/W/n | Δshortage freq (pp) | Δcommit (Wh) | Units with lower cost |
|---|---|---|---|---|---|---|---|---|
| London | 4:1 | −2.5 % | 4/0/4 | −2.0 % | 4/0/4 | −0.06 | +3.1 | 78 % |
| London | 9:1 | −2.4 % | 7/0/7 | −2.3 % | 7/0/7 | −0.06 | −0.9 | 75 % |
| London | 19:1 | −3.4 % | 6/0/7 | −2.9 % | 6/1/7 | −0.05 | −4.7 | 74 % |
| London | 1:19 | −14.1 % | 7/0/7 | −13.8 % | 7/0/7 |  |  |  |
| Ausgrid | 4:1 | −3.5 % | 4/0/4 | −2.9 % | 4/0/4 | −0.06 | +11.0 | 77 % |
| Ausgrid | 9:1 | −3.9 % | 7/0/7 | −3.7 % | 7/0/7 | −0.11 | −2.0 | 80 % |
| Ausgrid | 19:1 | −5.7 % | 7/0/7 | −5.6 % | 7/0/7 | −0.12 | −21.8 | 80 % |
| Ausgrid | 1:19 | −19.1 % | 7/0/7 | −18.8 % | 7/0/7 |  |  |  |
| SSEN | 9:1 | −0.8 % | 7/0/7 | −0.8 % | 7/0/7 | +0.01 | −0.5 | 68 % |
| SSEN | 19:1 | −1.1 % | 7/0/7 | −0.9 % | 7/0/7 | −0.01 | −0.6 | 68 % |
| SSEN | 1:19 | −8.3 % | 7/0/7 | −8.3 % | 7/0/7 |  |  |  |
| Full London | 4:1 | −2.8 % | 4/0/4 | −2.1 % | 4/0/4 | +0.02 | +3.0 | 77 % |
| Full London | 9:1 | −3.0 % | 5/0/5 | −2.5 % | 5/0/5 | +0.01 | −0.5 | 70 % |
| Full London | 19:1 | −3.9 % | 4/0/5 | −3.3 % | 4/1/5 | −0.02 | −6.4 | 75 % |
| Full London | 1:19 | −13.3 % | 4/1/5 | −12.9 % | 4/1/5 |  |  |  |

B/W/n = backbones with the paired CI of the cost ratio entirely below / above 1, out of n. The level-0.6 runs exist
only for a subset of backbones, and SSEN was not run at 60 %. PatchTST is included (seven backbones at 9:1, 19:1
and 1:19; it was not run at 60 %). Δshortage freq and Δcommit are against Global-CP + L2.

### Negative and qualifying findings (reported)

- **Where the cost gain comes from.** The gain over Global-CP + L2 is almost as large as over Global-CP, so it comes
  from Layer 1. Layer 2 contributes little to cost.
- **Full-London Local LightGBM.** At 19:1 and 1:19, DLAC is significantly worse than Global-CP + L2 (the "W" counts).
  This is the near-zero-meter failure (FAILURE_ANALYSIS_REPORT.md).
- **London Local LightGBM.** At 19:1 it is significantly costlier under DLAC than under Global-CP + L2 (+0.6 %).
  Only 43 % of its unit-windows have lower cost.
- **Shortage frequency.** It is essentially unchanged, by at most 0.12 pp. The gains come from reallocating the
  committed quantity, not from fewer shortages.
- **Magnitude.** The gains are small on SSEN (about 1 %).

**Versus point-forecast provisioning** (final_validation T14a, unchanged). Provisioning at the point forecast costs
1.5–1.8× DLAC's cost at 9:1 and 2.2–2.9× at 19:1 (medians over backbones). Calibration of any kind matters more than
the choice among calibrators.

## SSEN feeder case (per active meter, Global LightGBM, 19:1)

| Quantity | DLAC | Global-CP | Global-CP + L2 |
|---|---|---|---|
| Expected cost (kWh-equivalent per meter-half-hour) | 0.1335 | 0.1352 | 0.1346 |
| Shortage frequency | 5.07 % | 4.91 % | 5.09 % |
| Mean shortage (kWh, over all half-hours) | 0.00187 | 0.00190 | 0.00192 |
| Mean surplus (kWh) | 0.0979 | 0.0992 | 0.0981 |

- Average headroom per meter under DLAC: 0.196 kW.
- Change in committed energy vs Global-CP: −1.24 Wh per meter-half-hour, i.e. 2.5 W per meter, or about 0.25 kW per
  100-meter feeder.
- Cost ratio vs Global-CP: 0.987 [0.984, 0.988].
- Chronos-2: −1.8 Wh, cost ratio 0.989.

## Not claimed

No claims are made about OPF, congestion, battery scheduling, trading, reserves, realised company savings, or system
or feeder quantiles obtained by summing household quantiles.

## Files

- `scripts/ae_economics.py`
- `results/economics/econ_main.csv`, `econ_reverse.csv`, `econ_units.csv`, `econ_summary.csv`
- `manuscript/table_data/table_econ.csv`
- `manuscript/figure_data/figure_07_economics.csv`
