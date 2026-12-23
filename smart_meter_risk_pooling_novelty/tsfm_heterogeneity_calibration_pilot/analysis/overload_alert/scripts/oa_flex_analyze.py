"""DSO flexibility cost case (POST-CONFIRMATORY): prices applied to work/flex_day.csv.gz (from oa_flex.py).

Expected cost per feeder-year (GBP) = (p * F + pi * R) / observed feeder-days * 365; F, R in MWh.
  p  : flexibility price. 'util+avail' = 424 GBP/MWh (SSEN Distribution 2025/26 average utilisation 278 + availability
       146 GBP/MWh, Sept 2025 participation webinar, slide 9) - main; 'util' = 278 GBP/MWh - sensitivity.
  pi : penalty for unmitigated overload energy, an assumption (no published SSEN value): grid below.
Break-even penalty of method A vs B: pi* = -p * (F_A - F_B) / (R_A - R_B)  (A cheaper for pi > pi* when A buys more
flexibility and leaves less overload).
Inference: paired moving-block bootstrap over test days (L = 7, B = 2000, seed 20261213, windows resampled
independently, same index draws for all methods), basic 95 % intervals, as in the paper.
Methods: M01 Global-CP, M03 Global-CP + L2,
M09 Global-CP + L1, M12 DLAC.  Interface-I backbones only.
Output: results/flex_cost.csv, results/flex_contrasts.csv, results/flex_breakeven.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES = {'util+avail': 424.0, 'util': 278.0}
PIS = (1000.0, 3000.0, 6000.0, 10000.0, 17000.0)
IF1 = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
NAME = {'M01': 'Global-CP', 'M09': 'Global-CP + L1', 'M03': 'Global-CP + L2', 'M12': 'DLAC'}
REFS = ('M01', 'M03')
B, L, SEED = 2000, 7, 20261213


def main():
    d = pd.read_csv(os.path.join(HERE, 'work', 'flex_day.csv.gz'))
    d = d[d.bb.isin(IF1) & d.method.isin(NAME)]
    rng = np.random.default_rng(SEED)
    cost_rows, con_rows, be_rows = [], [], []
    for (bb, lev, q), g in d.groupby(['bb', 'lev', 'q']):
        cells = sorted(g.cell.unique()); nc = len(cells)
        piv = {v: g.pivot_table(index=['method', 'cell'], columns='day', values=v).sort_index()
               for v in ('F_kWh', 'R_kWh', 'R0_kWh', 'n')}
        A = {v: {m: piv[v].loc[m].loc[cells].values / (1e3 if v != 'n' else 1) for m in NAME} for v in piv}  # (nc,28)
        fdays = A['n']['M01'].sum() / 48.0
        # bootstrap day indices: (B, nc, 28)
        st = rng.integers(0, 28 - L + 1, (B, nc, 4))
        ix = (st[..., None] + np.arange(L)).reshape(B, nc, 28)
        def sums(x):                      # x: (nc,28) -> point sum, bootstrap sums (B,)
            return x.sum(), np.take_along_axis(np.broadcast_to(x, (B, nc, 28)), ix, 2).sum((1, 2))
        S = {(v, m): sums(A[v][m]) for v in ('F_kWh', 'R_kWh') for m in NAME}
        R0 = A['R0_kWh']['M01'].sum()
        for pn, p in PRICES.items():
            for pi in PIS:
                k = 365.0 / fdays
                cst = {m: (k * (p * S[('F_kWh', m)][0] + pi * S[('R_kWh', m)][0]),
                           k * (p * S[('F_kWh', m)][1] + pi * S[('R_kWh', m)][1])) for m in NAME}
                for m in NAME:
                    cost_rows.append(dict(bb=bb, lev=lev, q=q, price=pn, pi=pi, method=NAME[m],
                                          cost=cst[m][0], never_alert=k * pi * R0,
                                          flex_mwh_fy=k * S[('F_kWh', m)][0], resid_mwh_fy=k * S[('R_kWh', m)][0]))
                for ref in REFS:
                    est = cst['M12'][0] - cst[ref][0]; bs = cst['M12'][1] - cst[ref][1]
                    con_rows.append(dict(bb=bb, lev=lev, q=q, price=pn, pi=pi, ref=NAME[ref], diff=est,
                                         lo=2 * est - np.quantile(bs, 0.975), hi=2 * est - np.quantile(bs, 0.025),
                                         rel_pct=100 * est / cst[ref][0]))
            for ref in REFS:
                dF = S[('F_kWh', 'M12')][0] - S[('F_kWh', ref)][0]; dR = S[('R_kWh', 'M12')][0] - S[('R_kWh', ref)][0]
                be_rows.append(dict(bb=bb, lev=lev, q=q, price=pn, ref=NAME[ref], dF_mwh_fy=dF * 365 / fdays,
                                    dR_mwh_fy=dR * 365 / fdays,
                                    breakeven_pi=(-p * dF / dR) if dR != 0 else np.nan))
        print(bb, lev, q, flush=True)
    pd.DataFrame(cost_rows).to_csv(os.path.join(HERE, 'results', 'flex_cost.csv'), index=False)
    pd.DataFrame(con_rows).to_csv(os.path.join(HERE, 'results', 'flex_contrasts.csv'), index=False)
    pd.DataFrame(be_rows).to_csv(os.path.join(HERE, 'results', 'flex_breakeven.csv'), index=False)


if __name__ == '__main__':
    main()
