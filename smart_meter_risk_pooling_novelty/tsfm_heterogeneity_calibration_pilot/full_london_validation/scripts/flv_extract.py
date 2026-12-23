"""Descriptive extracts for tables/figures (no new estimation):

1. AdaptV family weights (T07, Fig. 9): mean AdaptV weight per family by window, slot and household quantiles,
   from results/cfg<mode>/point/diag_raw/<pool>_london_w<k>.npz (W_adapt: (N, 28, 8, M)).
2. Household coverage distributions (Fig. 7): per-household test coverage and interval score of the core
   arms (M01, M09, M03, M12) and AgACI, from results/<root>/fv/<cell>/<bb>_<lev>.npz, for the full population and
   the original 200 subset (column subset of the full arrays).
3. F05 influential household-window diagnosis (post-hoc, labelled).
-> results/tables/{family_weights.csv, family_weights_hh.csv, hh_coverage.csv.gz, f05_influence.csv}
"""
import os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(FLV, 'results')
WIN = [0, 1, 3, 4, 5, 7]
SH = 48


def fam(n):
    n = str(n)
    if n.startswith('fm:'):
        return 'FM'
    if n.startswith('nhits:'):
        return 'DL'
    if n.startswith('lgbm:'):
        return 'LightGBM'
    if n.startswith('lin:'):
        return 'linear'
    return n


def weights():
    rows, hrows = [], []
    for mode, pools in (('A', ['P0', 'P6']), ('B', ['P0', 'P3', 'P6', 'P2', 'P7'])):
        for p in pools:
            for w in WIN:
                f = os.path.join(RES, f'cfg{mode}', 'point', 'diag_raw', f'{p}_london_w{w}.npz')
                if not os.path.exists(f):
                    continue
                z = np.load(f, allow_pickle=True)
                names = [str(x) for x in z['names']]
                W = z['W_adapt'].astype(np.float32)          # (N, 28, 8, M)
                for j, n in enumerate(names):
                    rows.append(dict(config=mode, pool=p, window=w, candidate=n, family=fam(n), slot='all',
                                     mean_w=float(W[..., j].mean()), share_dominant=float((W.argmax(-1) == j).mean())))
                    for s in range(8):
                        rows.append(dict(config=mode, pool=p, window=w, candidate=n, family=fam(n), slot=s,
                                         mean_w=float(W[:, :, s, j].mean()),
                                         share_dominant=float((W[:, :, s].argmax(-1) == j).mean())))
                fams = sorted({fam(n) for n in names})
                hw = W.mean((1, 2))                                # (N, M)
                for fm_ in fams:
                    idx = [j for j, n in enumerate(names) if fam(n) == fm_]
                    v = hw[:, idx].sum(1)
                    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
                    hrows.append(dict(config=mode, pool=p, window=w, family=fm_, N=len(v), mean=float(v.mean()),
                                      q05=q[0], q25=q[1], q50=q[2], q75=q[3], q95=q[4],
                                      share_hh_majority=float((v > 0.5).mean())))
                vc = z['V_choice']
                rows.append(dict(config=mode, pool=p, window=w, candidate='V_choice', family='meta', slot='all',
                                 mean_w=float(vc.mean()), share_dominant=np.nan))
                print('weights', mode, p, w, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'tables', 'family_weights.csv'), index=False)
    pd.DataFrame(hrows).to_csv(os.path.join(RES, 'tables', 'family_weights_hh.csv'), index=False)


def hh_coverage():
    out = []
    for root, bbs in (('cfgA', ['F03', 'F07a', 'AV-P6', 'C2N', 'TFN', 'F05']), ('cfgB', ['F03', 'F07a', 'AV-P6', 'C2N'])):
        for bb in bbs:
            for lev in (0.9, 0.8):
                for w in WIN:
                    f = os.path.join(RES, root, 'fv', f'london_w{w}', f'{bb}_{lev}.npz')
                    if not os.path.exists(f):
                        continue
                    z = np.load(f)
                    sg = np.load(os.path.join(RES, root, 'cache_pools', f'singles_london_w{w}.npz'), allow_pickle=True)
                    ids = np.array([str(x) for x in sg['ids']])
                    sub = set(pd.read_csv(os.path.join(FLV, 'configs', 'nested', f'london_w{w}_n200.csv')).id.astype(str))
                    in200 = np.array([i in sub for i in ids])
                    for m in ('M01', 'M09', 'M03', 'M12', 'AgACI'):
                        if f'{m}|mlo' not in z.files:
                            continue
                        miss = (z[f'{m}|mlo'].astype(float) + z[f'{m}|mhi'].astype(float)).sum(0)
                        cov = 1 - miss / (28 * SH)
                        isc = z[f'{m}|wk'].astype(float).sum(0) / (28 * SH)
                        out.append(pd.DataFrame(dict(config=root[-1], bb=bb, level=lev, window=w, method=m, id=ids,
                                                     in200=in200, cov=cov.astype(np.float32), IS=isc.astype(np.float32))))
                print('hhcov', root, bb, lev, flush=True)
    pd.concat(out).to_csv(os.path.join(RES, 'tables', 'hh_coverage.csv.gz'), index=False)


def f05():
    rows = []
    for root in ('cfgA', 'cfgB'):
        for lev in (0.9, 0.8):
            A, B, I, Wn = [], [], [], []
            for w in WIN:
                z = np.load(os.path.join(RES, root, 'fv', f'london_w{w}', f'F05_{lev}.npz'))
                sg = np.load(os.path.join(RES, root, 'cache_pools', f'singles_london_w{w}.npz'), allow_pickle=True)
                A.append(z['M12|wk'].astype(float).sum(0)); B.append(z['M03|wk'].astype(float).sum(0))
                I += [str(x) for x in sg['ids']]; Wn += [w] * len(sg['ids'])
            a, b = np.concatenate(A), np.concatenate(B)
            d = a - b
            o = np.argsort(-d)
            for k in (0, 1, 2, 5, 10):
                keep = np.ones(len(a), bool); keep[o[:k]] = False
                rows.append(dict(config=root[-1], level=lev, excluded_top_k=k, IS_ratio_M12_M03=a[keep].sum() / b[keep].sum(),
                                 excluded=';'.join(f'{I[j]}@w{Wn[j]}' for j in o[:k]),
                                 share_hh_M12_better=float((a < b).mean()), median_hh_ratio=float(np.median(a / b))))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'tables', 'f05_influence.csv'), index=False)


if __name__ == '__main__':
    os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
    f05()
    weights()
    hh_coverage()
