"""Pool cells, paired moving-block bootstrap, preregistered decisions (EXPERIMENT_DESIGN.md §8-10).

  python scripts/aggregate.py --role confirmatory|dev [--B 1000] [--block 7]
-> results/tables/<role>_methods.csv           pooled summaries per (dataset, backbone, level, method)
   results/tables/<role>_methods_by_cell.csv
   results/tables/<role>_tests.csv             every preregistered comparison: effect, 95 % CI, p, Holm p, met
   results/tables/<role>_hypotheses.csv        H1-H8 classification
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal.cell import DEV, CONF

NHD = 48
TH = dict(rmsce=0.005, sce=0.01, wink=0.01)                # practical thresholds (abs pp / abs pp / relative)
GUARD_IS, GUARD_COV = 1.01, 0.01
FMBB = ['C2N', 'TFN']
H7BB = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
# (hypothesis, backbones, comparisons [(A, B)], metrics, combine): A is the proposed / treatment arm
HYP = [
    ('H1', FMBB, [('M04', 'M00')], ['rmsce'], 'all'),
    ('H2', FMBB, [('M09', 'M01')], ['sce', 'rmsce', 'wink'], 'any'),
    ('H3', FMBB, [('A7', 'A6')], ['sce', 'wink'], 'any'),
    ('H4', FMBB, [('M10', 'M01'), ('M10', 'M02')], ['rmsce'], 'all'),
    ('H5', FMBB, [('M11', 'M09')], ['rmsce'], 'all'),
    ('H6', FMBB, [('M14', 'M12'), ('M14', 'M04')], ['rmsce', 'sce', 'wink'], 'any'),
    ('H7', H7BB, [('M14', 'M01'), ('M12', 'M03')], ['rmsce', 'sce', 'wink'], 'any'),
    ('H8', FMBB, [('M15', 'M14')], ['rmsce', 'wink'], 'any'),
]
SECONDARY = [('M14', 'M05'), ('M14', 'M06'), ('M14', 'M16'), ('M14', 'M07'), ('M14', 'M02'), ('M11', 'M01'),
             ('M13', 'M03'), ('M15u', 'M01'), ('EBq', 'M14'), ('M15i', 'M14'), ('Q-nud', 'Q-nu'), ('M12', 'M04'),
             ('PPval', 'M01'), ('A8', 'A0x'), ('M03', 'M01'), ('M04', 'M01')]


def load(role):
    cells = [(ds, w) for ds in DEV for w in (DEV if role == 'dev' else CONF)[ds]]
    data = {}
    for ds, w in cells:
        for f in glob.glob(os.path.join(HERE, 'results/raw', f'{ds}_w{w}', '*.npz')):
            bb, lev = os.path.basename(f)[:-4].rsplit('_', 1)
            z = np.load(f)
            meth = {}
            for k in z.files:
                m, key = k.split('|', 1) if '|' in k else (None, k)
                if m and m not in ('nbin', 'theta') and key in ('mlo', 'mhi', 'wk', 'wd') or (m and key.startswith('b_') and m != 'nbin'):
                    meth.setdefault(m, {})[key] = z[k]
            nbin = {k.split('|')[1]: z[k] for k in z.files if k.startswith('nbin|')}
            for al, src in (('M04', 'M00+B'), ('M03', 'M01+B'), ('A0x', 'M01')):    # design names for "+B" variants
                if src in meth and al not in meth:
                    meth[al] = meth[src]
            if 'M04' not in meth and 'M03' in meth:                                 # Track I: M04 = M03 (design §7)
                meth['M04'] = meth['M03']
            data[(ds, bb, float(lev), w)] = (meth, nbin)
    return data


def stats(cells, m, idx=None, lev=0.9):
    """pooled statistics over cells for method m; idx {w: day index array} (bootstrap) or None."""
    dev, wk, n, bc, bn, cov_n, cov_c = [], 0.0, 0, 0, 0, 0, 0
    for w, (meth, nbin) in cells.items():
        r = meth[m]
        ii = slice(None) if idx is None else idx[w]
        mis = (r['mlo'][ii] + r['mhi'][ii]).astype(float)
        nd = mis.shape[0]
        ch = 1 - mis.sum(0) / (nd * NHD)
        dev.append(ch - lev)
        wk += r['wk'][ii].sum(); n += r['wk'][ii].size * NHD
        bc = bc + r['b_d'][ii].sum(0); bn = bn + nbin['d'][ii].sum(0)
        cov_n += mis.size * NHD; cov_c += mis.sum()
    dev = np.concatenate(dev)
    c = bc / np.maximum(bn, 1)
    return dict(rmsce=float(np.sqrt((dev ** 2).mean())), sce=float(np.abs(c - lev)[bn > 0].max()),
                wink=wk / n, cover=1 - cov_c / cov_n)


def boot_idx(cells, B, L, seed):
    rng = np.random.default_rng(seed)
    out = []
    for b in range(B):
        d = {}
        for w in cells:
            nb = int(np.ceil(28 / L))
            st = rng.integers(0, 28 - L + 1, nb)
            d[w] = (st[:, None] + np.arange(L)[None]).ravel()[:28]
        out.append(d)
    return out


def compare(cells, A, Bm, lev, idxs):
    """effects: rmsce / sce as A - B (negative = A better), wink as A / B."""
    def eff(ix):
        a, b = stats(cells, A, ix, lev), stats(cells, Bm, ix, lev)
        return dict(rmsce=a['rmsce'] - b['rmsce'], sce=a['sce'] - b['sce'], wink=a['wink'] / b['wink'],
                    covA=a['cover'])
    pt = eff(None)
    bs = pd.DataFrame([eff(ix) for ix in idxs])
    rows = []
    for met in ('rmsce', 'sce', 'wink'):
        null = 1.0 if met == 'wink' else 0.0
        x = bs[met].values
        p = min(1.0, 2 * min((x <= null).mean(), (x >= null).mean()))
        lo, hi = np.quantile(x, [0.025, 0.975])
        xb = 2 * pt[met] - x                                  # basic (reflected) bootstrap: corrects resampling bias
        pb = min(1.0, 2 * min((xb <= null).mean(), (xb >= null).mean()))
        rows.append(dict(metric=met, effect=pt[met], ci_lo=lo, ci_hi=hi, p=p, ci_lo_basic=2 * pt[met] - hi,
                         ci_hi_basic=2 * pt[met] - lo, p_basic=pb, boot_mean=float(x.mean())))
    wk = bs['wink'].values
    guard = dict(is_ratio=pt['wink'], is_ratio_hi=float(np.quantile(wk, 0.975)),
                 is_ratio_hi_basic=float(2 * pt['wink'] - np.quantile(wk, 0.025)), covA=pt['covA'])
    return rows, guard


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', default='confirmatory')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--block', type=int, default=7)
    ap.add_argument('--seed', type=int, default=20261209)
    ap.add_argument('--ci', default='basic', choices=['basic', 'percentile'])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    data = load(a.role)
    od = os.path.join(HERE, 'results/tables'); os.makedirs(od, exist_ok=True)
    groups = {}
    for (ds, bb, lev, w), v in data.items():
        groups.setdefault((ds, bb, lev), {})[w] = v
    # ---- pooled summaries
    rows, rows_c = [], []
    for (ds, bb, lev), cells in groups.items():
        methods = set.intersection(*[set(v[0]) for v in cells.values()])
        for m in sorted(methods):
            s = stats(cells, m, None, lev)
            rows.append(dict(dataset=ds, bb=bb, level=lev, method=m, n_cells=len(cells), **s))
            for w, v in cells.items():
                rows_c.append(dict(dataset=ds, bb=bb, level=lev, window=w, method=m, **stats({w: v}, m, None, lev)))
    pd.DataFrame(rows).to_csv(os.path.join(od, f'{a.role}_methods.csv'), index=False)
    pd.DataFrame(rows_c).to_csv(os.path.join(od, f'{a.role}_methods_by_cell.csv'), index=False)
    # ---- tests
    tests = []
    for (ds, bb, lev), cells in groups.items():
        idxs = boot_idx(cells, a.B, a.block, a.seed + hash((ds, bb, lev)) % 1000)
        methods = set.intersection(*[set(v[0]) for v in cells.values()])
        comps = [(h, A, Bm, mets) for h, bbs, cps, mets, _ in HYP if bb in bbs for A, Bm in cps
                 if not (h == 'H1' and bb == 'TFN' and lev == 0.9)]      # design §10: TimesFM H1 at 80 % only
        comps += [('sec', A, Bm, ['rmsce', 'sce', 'wink']) for A, Bm in SECONDARY]
        for h, A, Bm, mets in comps:
            if A not in methods or Bm not in methods:
                continue
            rr, g = compare(cells, A, Bm, lev, idxs)
            for r in rr:
                tests.append(dict(dataset=ds, bb=bb, level=lev, hyp=h, A=A, B=Bm, primary=r['metric'] in mets and h != 'sec',
                                  **r, **g))
        print(ds, bb, lev, 'tests done', flush=True)
    T = pd.DataFrame(tests)
    T['holm_p'] = np.nan; T['holm_p_basic'] = np.nan
    for key, g in T[T.primary].groupby(['dataset', 'bb', 'level']):
        T.loc[g.index, 'holm_p'] = holm(g.p.values)
        T.loc[g.index, 'holm_p_basic'] = holm(g.p_basic.values)
    thr = T.metric.map(TH)
    better = np.where(T.metric == 'wink', T.effect <= 1 - thr, T.effect <= -thr)
    clo = T.ci_lo_basic if a.ci == 'basic' else T.ci_lo
    worse = np.where(T.metric == 'wink', (T.effect >= 1 + thr) & (clo > 1), (T.effect >= thr) & (clo > 0))
    ish = T.is_ratio_hi_basic if a.ci == 'basic' else T.is_ratio_hi
    guard = (ish < GUARD_IS) & ((T.covA - T.level).abs() <= GUARD_COV)
    T['met_percentile'] = better & (T.holm_p < 0.05) & guard
    T['met'] = better & (T.holm_p_basic < 0.05) & guard if a.ci == 'basic' else T['met_percentile']
    T['met_unadj'] = better & (T.p < 0.05) & guard
    T['harm'] = worse
    T.to_csv(os.path.join(od, f'{a.role}{a.tag}_tests.csv'), index=False)
    # ---- hypothesis classification (90 % primary; 80 % secondary)
    H = []
    for lev in (0.9, 0.8):
        for h, bbs, cps, mets, comb in HYP:
            cellres = {}
            for ds in DEV:
                for bb in bbs:
                    if h == 'H1' and bb == 'TFN' and lev == 0.9:
                        continue
                    sub = T[(T.hyp == h) & (T.dataset == ds) & (T.bb == bb) & (T.level == lev) & T.primary]
                    if sub.empty:
                        cellres[(ds, bb)] = None
                        continue
                    per = [sub[(sub.A == A) & (sub.B == Bm)].met.any() for A, Bm in cps]
                    harm = sub.harm.any()
                    cellres[(ds, bb)] = (all(per), harm)
            avail = {k: v for k, v in cellres.items() if v is not None}
            if not avail:
                cls = 'insufficient evidence'
            elif len(avail) == len(cellres) and all(v[0] for v in avail.values()):
                cls = 'supported'
            elif any(v[0] for v in avail.values()) and not any(v[1] for v in avail.values()):
                cls = 'partially supported'
            else:
                cls = 'not supported'
            H.append(dict(level=lev, hyp=h, classification=cls,
                          met=';'.join(f'{d}:{b}' for (d, b), v in avail.items() if v[0]),
                          harm=';'.join(f'{d}:{b}' for (d, b), v in avail.items() if v[1]),
                          missing=';'.join(f'{d}:{b}' for (d, b), v in cellres.items() if v is None)))
    pd.DataFrame(H).to_csv(os.path.join(od, f'{a.role}{a.tag}_hypotheses.csv'), index=False)
    print(pd.DataFrame(H).to_string(index=False))


if __name__ == '__main__':
    main()
