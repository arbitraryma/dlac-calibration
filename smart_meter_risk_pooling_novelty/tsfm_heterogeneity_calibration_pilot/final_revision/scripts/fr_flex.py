"""DSO flexibility case across ALL pipelines (POST HOC; extends analysis/overload_alert/oa_flex_analyze.py).

The original Section-6.5 comparison used Interface-I backbones and four arms only. This script re-prices the same
day-level energies (analysis/overload_alert/work/flex_day.csv.gz, unchanged decision rule: procure U - C when the
upper bound U exceeds the proxy threshold C) for every stored pipeline, including native Chronos-2 / TimesFM-2.5
intervals (M00), their calibrated versions, CQR and conditional CP + L2.
  policy A (fixed risk): U = upper bound of the central (lev) interval, i.e. the 1 - (1 - lev)/2 quantile.
  cost per feeder-year = (p F + pi R) / feeder-days * 365, F and R in MWh.
Optionally (--policy) also prices policy-B energies (final_revision/work/policy_flex_day.csv.gz, fr_policy_flex.py).
Inference: paired moving-block bootstrap over test days (L = 7, B = 2000, seed 20261213), all pipelines share the
same feeders and days, so cross-pipeline contrasts are paired.
Output: final_revision/results/flex_all_cost.csv, flex_all_contrasts.csv
--full 1 (POST HOC, 18 Dec): policy B for every priced pipeline from policy_flex_day_full.csv.gz, and policy A for
CQR + L2 (tau 0.95 runs, lev 0.9) added to the stored policy-A energies; same bootstrap. Output *_full.csv.
"""
import argparse, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HERE, 'final_revision', 'results')
PRICES = {'util+avail': 424.0, 'util': 278.0}
PIS = (1000.0, 3000.0, 6000.0, 10000.0, 17000.0)
B, L, SEED = 2000, 7, 20261213
LAB = {'M00': 'native', 'M04': 'native + L2', 'M01': 'Global-CP', 'M03': 'Global-CP + L2', 'M09': 'Global-CP + L1',
       'M12': 'DLAC', 'M07': 'CQR', 'CC+B': 'CondCP + L2', 'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'PID',
       'PID-SC': 'PID-SC', 'CC': 'CondCP'}
REF = ('C2N', 'M01')          # strongest simple pipeline on interval score: native Chronos-2 + Global-CP


def price(d, tag):
    d = d.copy()
    d['pp'] = d.bb + '|' + d.method
    rng = np.random.default_rng(SEED)
    cost_rows, con_rows = [], []
    for (lev, q), g in d.groupby(['lev', 'q']):
        cells = sorted(g.cell.unique()); nc = len(cells)
        pipes = sorted(g.pp.unique())
        piv = {v: g.pivot_table(index=['pp', 'cell'], columns='day', values=v).sort_index()
               for v in ('F_kWh', 'R_kWh', 'R0_kWh', 'n')}
        A = {v: {p: piv[v].loc[p].reindex(cells).values / (1e3 if v != 'n' else 1) for p in pipes} for v in piv}
        ref = '|'.join(REF)
        fdays = A['n'][ref].sum() / 48.0
        st = rng.integers(0, 28 - L + 1, (B, nc, 4))
        ix = (st[..., None] + np.arange(L)).reshape(B, nc, 28)
        bs = lambda x: np.take_along_axis(np.broadcast_to(x, (B, nc, 28)), ix, 2).sum((1, 2))
        S = {(v, p): (A[v][p].sum(), bs(A[v][p])) for v in ('F_kWh', 'R_kWh') for p in pipes}
        R0 = A['R0_kWh'][ref].sum()
        k = 365.0 / fdays
        for pn, pr in PRICES.items():
            for pi in PIS:
                cst = {p: (k * (pr * S[('F_kWh', p)][0] + pi * S[('R_kWh', p)][0]),
                           k * (pr * S[('F_kWh', p)][1] + pi * S[('R_kWh', p)][1])) for p in pipes}
                best = min(pipes, key=lambda p: cst[p][0])
                for p in pipes:
                    bb, m = p.split('|')
                    cost_rows.append(dict(policy=tag, lev=lev, q=q, price=pn, pi=pi, bb=bb, method=m,
                                          label=LAB.get(m, m), cost=cst[p][0], never_alert=k * pi * R0,
                                          flex_mwh_fy=k * S[('F_kWh', p)][0], resid_mwh_fy=k * S[('R_kWh', p)][0],
                                          is_cheapest=p == best))
                    refs = [('C2N native + Global-CP', ref), ('cheapest', best)]
                    if m == 'M12' and f'{bb}|M03' in pipes:
                        refs.append(('same backbone Global-CP + L2', f'{bb}|M03'))
                    if m == 'M12' and f'{bb}|M01' in pipes:
                        refs.append(('same backbone Global-CP', f'{bb}|M01'))
                    for rname, r in refs:
                        if p == r:
                            continue
                        est = cst[p][0] - cst[r][0]; b_ = cst[p][1] - cst[r][1]
                        con_rows.append(dict(policy=tag, lev=lev, q=q, price=pn, pi=pi, bb=bb, method=m, ref=rname,
                                             ref_pipe=r, diff=est, lo=2 * est - np.quantile(b_, 0.975),
                                             hi=2 * est - np.quantile(b_, 0.025), rel_pct=100 * est / cst[r][0]))
        print(tag, lev, q, len(pipes), 'pipelines', flush=True)
    return pd.DataFrame(cost_rows), pd.DataFrame(con_rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--policy', type=int, default=0)
    ap.add_argument('--full', type=int, default=0); a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    d = pd.read_csv(os.path.join(HERE, 'analysis', 'overload_alert', 'work', 'flex_day.csv.gz'))
    # TimesFM-2.5 has no native 0.05 / 0.95 quantiles: its 'native' 90 % arms use the 80 % pair -> incompatible
    d = d[~((d.bb == 'TFN') & (d.lev == 0.9) & d.method.isin(['M00', 'M04']))]
    if a.full:
        p = pd.read_csv(os.path.join(HERE, 'final_revision', 'work', 'policy_flex_day_full.csv.gz'))
        pa = p[(p.lev - 0.95).abs() < 1e-6].copy(); pa['lev'] = 0.9
        pa = pa[~pa.set_index(['bb', 'method']).index.isin(d[d.lev == 0.9].set_index(['bb', 'method']).index.unique())]
        d = pd.concat([d, pa[d.columns.intersection(pa.columns)]])
        p = p[((p.lev - 0.95).abs() > 1e-6) & ~((p.bb == 'TFN') & p.method.isin(['M00', 'M04']))]  # as policy A
        a.policy = 1
    c, k = price(d, 'A_fixed')
    if a.policy:
        if not a.full:
            p = pd.read_csv(os.path.join(HERE, 'final_revision', 'work', 'policy_flex_day.csv.gz'))
        c2, k2 = price(p, 'B_cost_sensitive')
        # each penalty uses its own optimal quantile tau = 1 - 424 / pi (policy B is computed at 424 GBP/MWh only)
        keep = lambda x: x[(x.price == 'util+avail') & ((x.lev - (1 - 424.0 / x.pi)).abs() < 1e-3)]
        c2, k2 = keep(c2), keep(k2)
        c, k = pd.concat([c, c2]), pd.concat([k, k2])
    suf = '_full' if a.full else ''
    c.to_csv(os.path.join(RES, f'flex_all_cost{suf}.csv'), index=False)
    k.to_csv(os.path.join(RES, f'flex_all_contrasts{suf}.csv'), index=False)


if __name__ == '__main__':
    main()
