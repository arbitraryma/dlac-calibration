"""Across-pipeline comparison incl. native foundation-model intervals, and independent-state / tail calibration.

POST HOC re-tabulation of stored outputs only (no calibration is re-run):
  final_validation/results/main/fv_metrics_main.csv, ext/fv_metrics_ext.csv (London-200, Ausgrid, SSEN; fv source)
  final_validation/results/main/fv_strata_main.csv, ext/fv_strata_ext.csv (coverage by forecast-time strata)
  applied_energy_revision/results/analysis/arms_ptst.csv (PatchTST; IS, RMSCE, SCE only)
Outputs: final_revision/results/pipelines_<lev>.csv, state_tail_<lev>.csv
Units: IS and width in training-standardised units; coverage, miscoverage, RMSCE, SCE in percentage points.
State calibration error for stratum s = max over bins of |coverage - nominal| (pp).
  d      cross-model disagreement deciles            (Layer-1 INPUT: targeted dimension)
  level  forecast-level deciles                      (Layer-1 INPUT: state component)
  vol    historical-scale deciles                    (Layer-1 INPUT: regressor of the scale model)
  ramp   deciles of the forecast change vs the previous half-hour (forecast time; NOT a Layer-1 input)
  slot   eight three-hour slots, i.e. peak vs off-peak (calibrated separately by every method; NOT a state)
  weekend weekday vs weekend (NOT a Layer-1 input)
  realised deciles of the realised load (OUTCOME-BASED; descriptive only, not a forecast-time state)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, 'final_revision', 'results')
PIPE = [  # (label, bb, method, interface)
    ('Chronos-2 native', 'C2N', 'M00', 'II'),
    ('Chronos-2 native + Global-CP', 'C2N', 'M01', 'II'),
    ('Chronos-2 native + L1', 'C2N', 'M09', 'II'),
    ('Chronos-2 native + L2', 'C2N', 'M03', 'II'),
    ('Chronos-2 native + DLAC', 'C2N', 'M12', 'II'),
    ('Chronos-2 native + CQR', 'C2N', 'M07', 'II'),
    ('Chronos-2 native + CondCP + L2', 'C2N', 'CC+B', 'II'),
    ('TimesFM-2.5 native', 'TFN', 'M00', 'II'),
    ('TimesFM-2.5 native + Global-CP', 'TFN', 'M01', 'II'),
    ('TimesFM-2.5 native + L2', 'TFN', 'M03', 'II'),
    ('TimesFM-2.5 native + DLAC', 'TFN', 'M12', 'II'),
    ('Chronos-2 point + Global-CP', 'F07a', 'M01', 'I'),
    ('Chronos-2 point + L2', 'F07a', 'M03', 'I'),
    ('Chronos-2 point + DLAC', 'F07a', 'M12', 'I'),
    ('TimesFM-2.5 point + Global-CP', 'F08', 'M01', 'I'),
    ('TimesFM-2.5 point + DLAC', 'F08', 'M12', 'I'),
    ('Global LightGBM + Global-CP', 'F03', 'M01', 'I'),
    ('Global LightGBM + L2', 'F03', 'M03', 'I'),
    ('Global LightGBM + DLAC', 'F03', 'M12', 'I'),
    ('Global LightGBM + CondCP + L2', 'F03', 'CC+B', 'I'),
    ('LightGBM quantile regression + CQR', 'F03', 'M07', 'I'),
    ('LightGBM quantile regression + CQR + L2', 'F03', 'M07+B', 'I'),
    ('Chronos-2 native + CQR + L2', 'C2N', 'M07+B', 'II'),
    ('Global Ridge + DLAC', 'F01', 'M12', 'I'),
    ('N-HiTS + DLAC', 'F06', 'M12', 'I'),
]
STRATA = ['d', 'level', 'vol', 'ramp', 'slot', 'weekend', 'realised']


def load():
    m = pd.concat([pd.read_csv(os.path.join(HERE, 'final_validation/results/main/fv_metrics_main.csv')),
                   pd.read_csv(os.path.join(HERE, 'final_validation/results/ext/fv_metrics_ext.csv'))])
    m = m[m.source == 'fv']
    # CQR + Layer 2 (new arm, final_revision IBEX run; same metric code)
    f = os.path.join(OUT, 'fr_metrics_base.csv')
    if os.path.exists(f):
        x = pd.read_csv(f)
        m = pd.concat([m, x[x.method == 'M07+B']])
    s = pd.concat([pd.read_csv(os.path.join(HERE, 'final_validation/results/main/fv_strata_main.csv')),
                   pd.read_csv(os.path.join(HERE, 'final_validation/results/ext/fv_strata_ext.csv'))])
    return m, s


def main():
    os.makedirs(OUT, exist_ok=True)
    m, s = load()
    for lev in (0.9, 0.8):
        rows = []
        for ds in ('london', 'ausgrid', 'ssen'):
            for lab, bb, meth, itf in PIPE:
                r = m[(m.group == ds) & (m.bb == bb) & (m.level == lev) & (m.method == meth)]
                if r.empty:
                    continue
                r = r.iloc[0]
                compatible = not (bb == 'TFN' and meth == 'M00' and lev == 0.9)
                rows.append(dict(ds=ds, pipeline=lab, bb=bb, method=meth, interface=itf, compatible=compatible,
                                 IS=r.IS, cov=100 * r['cov'], miss_lo=100 * r.miss_lo, miss_hi=100 * r.miss_hi,
                                 width=r.width, rmsce=100 * r.rmsce, sce_d=100 * r.sce, pin_hi=r.pin_hi,
                                 pin_lo=r.pin_lo))
        p = pd.DataFrame(rows)
        best = p[p.compatible].groupby('ds').IS.transform('min')
        p['IS_vs_best_pct'] = 100 * (p.IS / best - 1)
        p.to_csv(os.path.join(OUT, f'pipelines_{lev}.csv'), index=False)
        # state and tail calibration by stratum
        srows = []
        for ds in ('london', 'ausgrid', 'ssen'):
            for lab, bb, meth, itf in PIPE:
                x = s[(s.group == ds) & (s.bb == bb) & (s.level == lev) & (s.method == meth)]
                if x.empty:
                    continue
                row = dict(ds=ds, pipeline=lab, bb=bb, method=meth)
                for st in STRATA:
                    y = x[x.stratum == st]
                    if y.empty:
                        continue
                    row[f'sce_{st}'] = 100 * (y['cov'] - lev).abs().max()
                    row[f'upmiss_max_{st}'] = 100 * y.miss_hi.max()
                    # upper-tail miss in the top decile (high-demand / high-disagreement state)
                    if st in ('d', 'level', 'realised', 'ramp', 'vol'):
                        row[f'upmiss_top_{st}'] = 100 * y[y.bin == y.bin.max()].miss_hi.iloc[0]
                srows.append(row)
        pd.DataFrame(srows).to_csv(os.path.join(OUT, f'state_tail_{lev}.csv'), index=False)
        print(lev, 'pipelines', len(p), 'state rows', len(srows))


if __name__ == '__main__':
    main()
