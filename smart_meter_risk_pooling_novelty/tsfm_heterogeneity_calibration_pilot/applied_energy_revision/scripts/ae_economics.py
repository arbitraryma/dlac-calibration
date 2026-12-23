"""Economic evaluation (asymmetric newsvendor cost) from the unified reanalysis outputs.

Inputs  : results/analysis/{arms,contrasts,hetero}_<root>.csv produced by ae_analysis.py (paired day-block bootstrap).
Outputs : results/economics/econ_main.csv   - DLAC vs comparators at cost ratios 4:1, 9:1, 19:1 (upper-bound provision)
          results/economics/econ_reverse.csv - reverse ratio 1:19 (lower bound of the 90% interval, standardised pinball)
          results/economics/econ_units.csv  - unit-level cost win rates
          results/economics/econ_summary.csv - median over backbones per dataset / ratio / comparator

Cost: C(a, y) = c_u (y - a)+ + c_o (a - y)+, c_o = 1, c_u = tau / (1 - tau), tau = 1 - alpha / 2; the optimal
provision is the tau-quantile, approximated by the upper bound of the (1 - alpha) interval: alpha = 0.4 / 0.2 / 0.1
-> tau = 0.8 / 0.9 / 0.95 -> c_u : c_o = 4 : 1, 9 : 1, 19 : 1. Units: kWh per unit-half-hour (SSEN: per active meter).
Committed-quantity change = change in surplus - change in shortage (since a - y = (a - y)+ - (y - a)+).
No prices are used (normalised scenario analysis): costs are in units of the over-provision cost per kWh.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / 'results' / 'analysis'
OUT = ROOT / 'results' / 'economics'
RATIO = {0.6: '4:1', 0.8: '9:1', 0.9: '19:1'}
REFS = ['M01', 'M03', 'M09']             # Global-CP, Global-CP + L2, Global-CP + L1
EXTRA = ['A1', 'AgACI', 'PID-SC', 'CC+B', 'M00', 'M04']


def load(name, roots):
    fs = [AN / f'{name}_{r}.csv' for r in roots if (AN / f'{name}_{r}.csv').exists()]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.assign(root=d['root'].replace({'ptst': 'base'}))       # PatchTST cells belong to the base data sets


def main(roots):
    OUT.mkdir(parents=True, exist_ok=True)
    arms, con = load('arms', roots), load('contrasts', roots)
    # TimesFM-2.5 has no matched native 90% pair (deciles only): its Interface-II 90% rows are excluded
    arms = arms[~((arms.bb == 'TFN') & (arms.lev == 0.9))]
    con = con[~((con.bb == 'TFN') & (con.lev == 0.9))]
    key = ['root', 'ds', 'bb', 'lev']
    m12 = arms[arms.arm == 'M12'].set_index(key)
    rows = []
    c = con[(con.arm == 'M12') & con.ref.isin(REFS + EXTRA)]
    for _, r in c.iterrows():
        k = (r.root, r.ds, r.bb, r.lev)
        if k not in m12.index:
            continue
        a = m12.loc[k]
        ref = arms[(arms.root == r.root) & (arms.ds == r.ds) & (arms.bb == r.bb) & (arms.lev == r.lev)
                   & (arms.arm == r.ref)]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        rows.append(dict(root=r.root, ds=r.ds, bb=r.bb, lev=r.lev, tau=1 - (1 - r.lev) / 2, ratio=RATIO[r.lev],
                         ref=r.ref, cost_dlac=a.dl, cost_ref=ref.dl,
                         cost_ratio=r.dl, cost_ratio_lo=r.dl_lo, cost_ratio_hi=r.dl_hi,
                         cost_red_pct=100 * (1 - r.dl), sig_better=bool(r.dl_hi < 1), sig_worse=bool(r.dl_lo > 1),
                         shortfreq_dlac=a.short_freq, shortfreq_ref=ref.short_freq,
                         d_shortfreq_pp=r.short_freq, d_shortfreq_lo=r.short_freq_lo, d_shortfreq_hi=r.short_freq_hi,
                         short_dlac=a.short, short_ref=ref.short, surplus_dlac=a.surplus, surplus_ref=ref.surplus,
                         d_commit=(a.surplus - ref.surplus) - (a.short - ref.short)))
    e = pd.DataFrame(rows)
    e.to_csv(OUT / 'econ_main.csv', index=False)
    # reverse ratio 1:19: lower bound of the 90% interval is the 0.05-quantile provision; pl is its pinball loss
    rv = con[(con.arm == 'M12') & con.ref.isin(REFS) & (con.lev == 0.9)][
        ['root', 'ds', 'bb', 'ref', 'pl', 'pl_lo', 'pl_hi']].rename(
        columns=dict(pl='cost_ratio', pl_lo='cost_ratio_lo', pl_hi='cost_ratio_hi'))
    rv['ratio'] = '1:19'
    rv.to_csv(OUT / 'econ_reverse.csv', index=False)
    het = load('hetero', roots)
    het = het[(het.arm == 'M12') & het.ref.isin(REFS) & ~((het.bb == 'TFN') & (het.lev == 0.9))][
        ['root', 'ds', 'bb', 'lev', 'ref', 'dl_win_rate']]
    het['ratio'] = het.lev.map(RATIO)
    het.to_csv(OUT / 'econ_units.csv', index=False)
    g = e.groupby(['root', 'ds', 'ratio', 'ref'])
    s = g.agg(n_bb=('bb', 'size'), cost_ratio_median=('cost_ratio', 'median'),
              cost_ratio_min=('cost_ratio', 'min'), cost_ratio_max=('cost_ratio', 'max'),
              n_sig_better=('sig_better', 'sum'), n_sig_worse=('sig_worse', 'sum'),
              d_shortfreq_median=('d_shortfreq_pp', 'median'), d_commit_median=('d_commit', 'median')).reset_index()
    s.to_csv(OUT / 'econ_summary.csv', index=False)
    print(s.to_string())


if __name__ == '__main__':
    main(sys.argv[1:] or ['base', 'full', 'ptst'])
