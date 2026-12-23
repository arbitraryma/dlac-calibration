"""Final-validation aggregation: metrics, paired block bootstrap comparisons, strata and decision loss.

Reads <RES>/fv/<cell>/<bb>_<lev>.npz (fv_cell.py). Per (dataset group, backbone, level):
  * metrics per method (pooled over cells, households, test days): coverage, lower/upper miss, household RMSCE,
    share within +-5 pp, SCE_max over forecast-time d-deciles, interval (Winkler) score, width, tail pinball, decision
    loss (kWh, provisioning at the upper bound, c_u / c_o = tau_u / (1 - tau_u));
  * paired comparisons A vs B: day-block bootstrap (moving blocks of length L drawn without wrap within each cell's 28
    test days, shared by all households and methods of the cell; cells independent; statistics pooled), basic CIs,
    percentile CIs, centred two-sided p-values floored at 1/B, Holm within (group, backbone, level, metric).
    Decision rule (preregistered thresholds): RMSCE -0.5 pp, SCE_max -1 pp, IS ratio <= 0.99, each with Holm p < .05
    and the 95 % basic CI excluding 0 / 1; guardrails: IS ratio upper bound < 1.01 and coverage of A within +-1 pp.
  * strata (forecast-time: d, level, vol, ramp, slot, weekend, nu; realised: descriptive): coverage, IS, width, dl.

  python fv_aggregate.py --groups conf --B 1000 --L 7 --tag main
  python fv_aggregate.py --groups ssen --B 2000 --L 7 --tag ext
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
SH = 48
GROUPS = {'london': ['london_w0', 'london_w1', 'london_w3', 'london_w4', 'london_w5', 'london_w7'],
          'ausgrid': ['ausgrid_w0', 'ausgrid_w1', 'ausgrid_w2', 'ausgrid_w4', 'ausgrid_w5', 'ausgrid_w7'],
          'ssen': ['ssen_w0', 'ssen_w1', 'ssen_w3', 'ssen_w4', 'ssen_w5']}
COMPARE = [('M12', 'M03'), ('M12', 'M01'), ('M12', 'M05'), ('M12', 'AgACI'), ('M12', 'M06'), ('M12', 'PID-SC'),
           ('M12', 'M07'), ('M12', 'CC+B'), ('M12', 'CC'), ('M12', 'A1+B'), ('M14', 'M12'), ('M14', 'M03'),
           ('M03', 'M01'), ('M09', 'M01'), ('M12', 'M09'), ('M04', 'M00'), ('M12', 'M04'), ('M03', 'M04'),
           # disagreement / state ablation (with and without B)
           ('L-yud+B', 'L-yu+B'), ('L-yd+B', 'A1+B'), ('L-d+B', 'L-u+B'), ('L-nud+B', 'L-nu+B'),
           ('L-yunud+B', 'L-yunu+B'), ('L-yud', 'L-yu'), ('L-yd', 'A1'), ('L-nud', 'L-nu'), ('L-yunud', 'L-yunu'),
           ('M12', 'L-yunu+B'), ('M12', 'L-yu+B'), ('S-fitd+B', 'M03'),
           # latency (results/fv_lag)
           ('M12-lag2', 'M12-lag1'), ('M03-lag2', 'M03-lag1'), ('M12-lag2sel', 'M03-lag2sel'),
           ('M12-lag2', 'M03-lag2'), ('M04-lag2', 'M04-lag1')]
THR = dict(rmsce=-0.005, sce=-0.01)


def load(res, sub, cell, bb, lev):
    f = os.path.join(HERE, res, sub, cell, f'{bb}_{lev}.npz')
    if not os.path.exists(f):
        return None
    z = np.load(f)
    meth = sorted({k.split('|')[0] for k in z.files if '|' in k and not k.startswith('nstrat')})
    return z, meth


class CellData:
    """per-method arrays of one cell: miss (28, N), per-day sums of wk, wd, pl, ph, dl and d-decile coverage."""

    def __init__(self, z, methods):
        self.N = z[f'{methods[0]}|mlo'].shape[1]
        self.nd = z['nstrat|d'].astype(float) if 'nstrat|d' in z.files else None      # (28, 10)
        self.m = {}
        for m in methods:
            if f'{m}|mlo' not in z.files:
                continue
            mlo = z[f'{m}|mlo'].astype(float); mhi = z[f'{m}|mhi'].astype(float)
            r = dict(mlo=mlo, mhi=mhi, miss=mlo + mhi)
            for k in ('wk', 'wd', 'pl', 'ph', 'dl', 'sh', 'ex'):
                if f'{m}|{k}' in z.files:
                    r[k] = z[f'{m}|{k}'].astype(float).sum(1)                  # (28,)
            if f'{m}|s_d|cov' in z.files:
                r['dcov'] = z[f'{m}|s_d|cov'].astype(float)                     # (28, 10)
            for k in ('inf', 'cross'):
                if f'{m}|{k}' in z.files:
                    r[k] = float(z[f'{m}|{k}'])
            self.m[m] = r


def stats_from_counts(cells, m, C, lev):
    """C: list over cells of (Bn, 28) day-count matrices (rows sum to 28). Returns dict of (Bn,) statistics."""
    sq, n_hh, cov_num, den, w5 = 0, 0, 0, 0, 0
    agg = {k: 0 for k in ('wk', 'wd', 'pl', 'ph', 'dl', 'mlo', 'mhi')}
    dc, dn = 0, 0
    for cd, Cc in zip(cells, C):
        r = cd.m[m]
        miss_hh = Cc @ r['miss']                                               # (Bn, N)
        cov_hh = 1 - miss_hh / (28 * SH)
        sq = sq + ((cov_hh - lev) ** 2).sum(1)
        w5 = w5 + (np.abs(cov_hh - lev) <= 0.05).sum(1)
        n_hh += cd.N
        cov_num = cov_num + miss_hh.sum(1)
        den = den + 28 * SH * cd.N
        for k in ('wk', 'wd', 'pl', 'ph', 'dl'):
            if k in r:
                agg[k] = agg[k] + Cc @ r[k]
        agg['mlo'] = agg['mlo'] + Cc @ r['mlo'].sum(1)
        agg['mhi'] = agg['mhi'] + Cc @ r['mhi'].sum(1)
        if 'dcov' in r and cd.nd is not None:
            dc = dc + Cc @ r['dcov']; dn = dn + Cc @ cd.nd
    out = dict(rmsce=np.sqrt(sq / n_hh), within5=w5 / n_hh, cov=1 - cov_num / den,
               miss_lo=agg['mlo'] / den, miss_hi=agg['mhi'] / den)
    for k in ('wk', 'wd', 'pl', 'ph', 'dl'):
        out[{'wk': 'IS', 'wd': 'width', 'pl': 'pin_lo', 'ph': 'pin_hi', 'dl': 'dloss'}[k]] = agg[k] / den
    if not np.isscalar(dc):
        out['sce'] = np.abs(dc / np.maximum(dn, 1) - lev).max(1)
    return out


def block_counts(B, L, rng, nd=28):
    """(B, nd) counts of each day in a moving-block resample of nd days (blocks of L, no wrap)."""
    nb = int(np.ceil(nd / L))
    starts = rng.integers(0, nd - L + 1, (B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :nd]
    C = np.zeros((B, nd))
    np.add.at(C, (np.repeat(np.arange(B), nd), idx.ravel()), 1)
    return C


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def run_group(res, group, bb, lev, B, L, seed, sub_list=('fv',)):
    cells, cells_lag = [], []
    for c in GROUPS[group]:
        x = load(res, 'fv', c, bb, lev)
        if x is not None:
            cells.append((c, CellData(*x)))
        y = load(res, 'fv_lag', c, bb, lev)
        if y is not None:
            cells_lag.append((c, CellData(*y)))
    out_m, out_c = [], []
    for tag, cl in (('fv', cells), ('fv_lag', cells_lag)):
        if not cl:
            continue
        names = [c for c, _ in cl]
        cds = [d for _, d in cl]
        meths = sorted(set.intersection(*[set(d.m) for d in cds]))
        one = [np.ones((1, 28)) for _ in cds]
        point = {m: {k: float(v[0]) for k, v in stats_from_counts(cds, m, one, lev).items()} for m in meths}
        for m in meths:
            out_m.append(dict(group=group, bb=bb, level=lev, source=tag, method=m, n_cells=len(cds),
                              cells=' '.join(names), N=sum(d.N for d in cds),
                              inf=np.mean([d.m[m].get('inf', np.nan) for d in cds]),
                              cross=np.mean([d.m[m].get('cross', np.nan) for d in cds]), **point[m]))
        rng = np.random.default_rng(seed)
        C = [block_counts(B, L, rng) for _ in cds]
        bs = {}
        for a, b in COMPARE:
            if a not in meths or b not in meths:
                continue
            for m in (a, b):
                if m not in bs:
                    bs[m] = stats_from_counts(cds, m, C, lev)
            pa, pb = point[a], point[b]
            row = dict(group=group, bb=bb, level=lev, source=tag, A=a, B_=b, n_cells=len(cds), Bboot=B, L=L,
                       cov_A=pa['cov'], cov_B=pb['cov'])
            for met in ('rmsce', 'sce', 'IS', 'dloss', 'width', 'cov'):
                if met not in pa or met not in pb:
                    continue
                ratio = met in ('IS', 'dloss', 'width')
                est = pa[met] / pb[met] if ratio else pa[met] - pb[met]
                bsv = bs[a][met] / bs[b][met] if ratio else bs[a][met] - bs[b][met]
                null = 1.0 if ratio else 0.0
                q_lo, q_hi = np.quantile(bsv, [0.025, 0.975])
                cen = bsv - est
                p = max(float((np.abs(cen) >= abs(est - null)).mean()), 1 / B)
                row.update({f'{met}_A': pa[met], f'{met}_B': pb[met], f'{met}_est': est,
                            f'{met}_lo': 2 * est - q_hi, f'{met}_hi': 2 * est - q_lo,
                            f'{met}_plo': q_lo, f'{met}_phi': q_hi, f'{met}_bsmean': float(bsv.mean()),
                            f'{met}_p': p})
            out_c.append(row)
    return out_m, out_c


def decide(df):
    """Holm within (group, bb, level, source, metric) and the threshold rule."""
    if df.empty:
        return df
    for met in ('rmsce', 'sce', 'IS', 'dloss'):
        if f'{met}_p' not in df:
            continue
        df[f'{met}_p_holm'] = np.nan
        for _, g in df.groupby(['group', 'bb', 'level', 'source']):
            ok = g[f'{met}_p'].notna()
            df.loc[g.index[ok], f'{met}_p_holm'] = holm(g.loc[ok, f'{met}_p'].values)
    guard = (df.IS_hi < 1.01) & ((df.cov_A - df.level).abs() <= 0.01)
    df['guard'] = guard
    df['met_rmsce'] = (df.rmsce_est <= THR['rmsce']) & (df.rmsce_hi < 0) & (df.rmsce_p_holm < 0.05) & guard
    df['met_sce'] = (df.sce_est <= THR['sce']) & (df.sce_hi < 0) & (df.sce_p_holm < 0.05) & guard if 'sce_est' in df \
        else False
    df['met_IS'] = (df.IS_est <= 0.99) & (df.IS_hi < 1) & (df.IS_p_holm < 0.05) & ((df.cov_A - df.level).abs() <= 0.01)
    df['harm_IS'] = df.IS_lo > 1.0
    df['harm_rmsce'] = df.rmsce_lo > 0
    df['met_any'] = df.met_rmsce | df.met_sce | df.met_IS
    return df


def strata_table(res, group, bb, lev, methods=('M01', 'M03', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC+B', 'M09',
                                               'M12', 'M14', 'M00', 'M04', 'A1+B')):
    rows = []
    acc = {}
    for c in GROUPS[group]:
        x = load(res, 'fv', c, bb, lev)
        if x is None:
            continue
        z, meth = x
        for nm in [k.split('|')[1] for k in z.files if k.startswith('nstrat|')]:
            n = z[f'nstrat|{nm}'].astype(float).sum(0)
            for m in methods:
                if f'{m}|s_{nm}|cov' not in z.files:
                    continue
                for key in ('cov', 'mlo', 'mhi', 'wk', 'wd', 'dl'):
                    v = z[f'{m}|s_{nm}|{key}'].astype(float).sum(0)
                    k = (nm, m, key)
                    acc[k] = acc.get(k, 0) + v
                acc[(nm, m, 'n')] = acc.get((nm, m, 'n'), 0) + n
    for (nm, m, key), v in acc.items():
        if key != 'n':
            continue
        n = v
        for b in range(len(n)):
            rows.append(dict(group=group, bb=bb, level=lev, stratum=nm, bin=b, method=m, n=n[b],
                             cov=acc[(nm, m, 'cov')][b] / max(n[b], 1), miss_lo=acc[(nm, m, 'mlo')][b] / max(n[b], 1),
                             miss_hi=acc[(nm, m, 'mhi')][b] / max(n[b], 1), IS=acc[(nm, m, 'wk')][b] / max(n[b], 1),
                             width=acc[(nm, m, 'wd')][b] / max(n[b], 1), dloss=acc[(nm, m, 'dl')][b] / max(n[b], 1)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default='conf')
    ap.add_argument('--bbs', default='')
    ap.add_argument('--levels', default='0.9,0.8,0.6')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--L', type=int, default=7)
    ap.add_argument('--seed', type=int, default=20261210)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--res', default=os.environ.get('HCAL_RESULTS', 'results'))
    ap.add_argument('--strata', type=int, default=1)
    a = ap.parse_args()
    groups = {'conf': ['london', 'ausgrid'], 'ssen': ['ssen'], 'all': ['london', 'ausgrid', 'ssen']}.get(
        a.groups, a.groups.split(','))
    bbs = a.bbs.split(',') if a.bbs else ['C2N', 'TFN', 'F01', 'F03', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'AV-P0',
                                          'AV-P3', 'AV-P6', 'AV-P2', 'AV-P7']
    M, Cmp, St = [], [], []
    for g in groups:
        for bb in bbs:
            for lev in [float(x) for x in a.levels.split(',')]:
                m, c = run_group(a.res, g, bb, lev, a.B, a.L, a.seed)
                M += m; Cmp += c
                if a.strata and m:
                    St += strata_table(a.res, g, bb, lev)
                if m:
                    print(g, bb, lev, len(m), 'methods', len(c), 'comparisons', flush=True)
    od = os.path.join(HERE, a.res, 'tables')
    os.makedirs(od, exist_ok=True)
    pd.DataFrame(M).to_csv(os.path.join(od, f'fv_metrics_{a.tag}.csv'), index=False)
    decide(pd.DataFrame(Cmp)).to_csv(os.path.join(od, f'fv_compare_{a.tag}.csv'), index=False)
    if St:
        pd.DataFrame(St).to_csv(os.path.join(od, f'fv_strata_{a.tag}.csv'), index=False)
    print('wrote', od, a.tag, len(M), len(Cmp), len(St))


if __name__ == '__main__':
    sys.exit(main())
