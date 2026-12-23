"""Protocol §5 point comparisons (1)-(10) that fm_summarize.py does not produce, on the full population.

Inputs: singles caches (all candidates incl. the Chronos-2 quantile average F07a) and the AdaptV test errors written
by fm_summarize (point/diag_raw/<pool>_london_w<k>.npz: e_adapt). Statistic: mean household nMSE (test MSE / test
variance), its ratio A/B per window, geometric mean over the 6 windows; paired moving-block bootstrap over test days
(L = 7, B = 2000, blocks shared by all households and arms of a window, windows independent; percentile CI of the
geometric-mean ratio, as fm_summarize); household and date win rates; Holm over the comparison list per config.
Selection rules: validation-selected = candidate with the lowest pooled validation MSE (days 0-27) in the window
(deployable); hindsight-best = lowest test nMSE in the window (ORACLE, labelled).
  FLV_MODE=A python full_london_validation/scripts/flv_point_extra.py -> results/cfg<mode>/point/{extra_comparisons.csv,
          singles_extra.csv, household_quantiles.csv}
"""
import os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mode = os.environ.get('FLV_MODE', 'A')
root = os.path.join(FLV, 'results', f'cfg{mode}')
CONF = [0, 1, 3, 4, 5, 7]
DAY, NT, NV, B, L = 48, 28, 28, 2000, 7
P0 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']
C2, C2Q, TF = 'fm:Chronos-2', 'fm:Chronos-2 (quantile-average proxy)', 'fm:TimesFM-2.5'
NH = ['nhits:Global#s0', 'nhits:L-ft#s0']
POOLS = {'P0': P0, 'P2': P0 + NH, 'P3': [C2, TF], 'P6': P0 + [C2, TF], 'P7': P0 + NH + [C2, TF]}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]); out = np.empty(m); out[o] = np.minimum(adj, 1)
    return out


def main():
    rng = np.random.default_rng(20261211)
    arms_w, hh_rows, srows = {}, [], []
    for w in CONF:
        sg = np.load(os.path.join(root, 'cache_pools', f'singles_london_w{w}.npz'), allow_pickle=True)
        names = [str(x) for x in sg['names']]
        tvar = sg['tvar'].astype(float)
        N = len(tvar)
        E = sg['E']
        nf = os.path.join(root, 'cache_pools', f'nhits_london_w{w}.npz')
        cols = {n: E[:, :, names.index(n)] for n in names}
        if os.path.exists(nf):
            x = np.load(nf, allow_pickle=True)
            cols.update({str(n): x['E'][:, :, j] for j, n in enumerate(x['names'])})
        arms = {}

        def add(lab, e_test, e_val=None):
            sse = (e_test.astype(float).reshape(N, NT, DAY) ** 2).sum(2)                    # (N, 28)
            arms[lab] = dict(day=(sse / tvar[:, None]).sum(0) / (NT * DAY) / N, hh=sse.sum(1) / (NT * DAY) / tvar,
                             val=None if e_val is None else float((e_val.astype(float) ** 2).mean()))
        for n, e in cols.items():
            add(f'single:{n}', e[:, NV * DAY:], e[:, :NV * DAY])
        for p in POOLS:
            f = os.path.join(root, 'point', 'diag_raw', f'{p}_london_w{w}.npz')
            if os.path.exists(f):
                z = np.load(f, allow_pickle=True)
                assert (np.array([str(i) for i in z['ids']]) == np.array([str(i) for i in sg['ids']])).all()
                add(f'AdaptV({p})', z['e_adapt'].reshape(N, -1))
        for p, mem in POOLS.items():
            labs = [f'single:{m}' for m in mem]
            if all(l in arms for l in labs):
                arms[f'VALSEL({p})'] = arms[min(labs, key=lambda l: arms[l]['val'])]
                arms[f'VALSEL({p})|name'] = min(labs, key=lambda l: arms[l]['val'])
                arms[f'HINDSIGHT({p})'] = arms[min(labs, key=lambda l: arms[l]['hh'].mean())]
                arms[f'HINDSIGHT({p})|name'] = min(labs, key=lambda l: arms[l]['hh'].mean())
        conv = [f'single:{m}' for m in P0]
        arms['VALSEL(conv)'] = arms[min(conv, key=lambda l: arms[l]['val'])]
        arms['VALSEL(conv)|name'] = min(conv, key=lambda l: arms[l]['val'])
        arms_w[w] = (arms, rng.integers(0, NT - L + 1, size=(B, int(np.ceil(NT / L)))))
        for lab, a in arms.items():
            if lab.endswith('|name'):
                srows.append(dict(window=w, selector=lab[:-5], selected=a)); continue
            q = np.quantile(a['hh'], [0.1, 0.25, 0.5, 0.75, 0.9])
            hh_rows.append(dict(window=w, arm=lab, N=N, nmse_mean=a['hh'].mean(), q10=q[0], q25=q[1], median=q[2],
                                q75=q[3], q90=q[4]))
    comps = [('(1) AdaptV(P0) vs best conventional single (val-selected)', 'AdaptV(P0)', 'VALSEL(conv)'),
             ('(2) AdaptV(P2) vs AdaptV(P0)', 'AdaptV(P2)', 'AdaptV(P0)'),
             ('(3) AdaptV(P6) vs AdaptV(P0)', 'AdaptV(P6)', 'AdaptV(P0)'),
             ('(4) AdaptV(P7) vs AdaptV(P2)', 'AdaptV(P7)', 'AdaptV(P2)'),
             ('(5) AdaptV(P7) vs AdaptV(P6)', 'AdaptV(P7)', 'AdaptV(P6)'),
             ('(6a) AdaptV(P3) vs Chronos-2 median', 'AdaptV(P3)', f'single:{C2}'),
             ('(6b) AdaptV(P3) vs TimesFM-2.5', 'AdaptV(P3)', f'single:{TF}'),
             ('(6c) AdaptV(P3) vs Chronos-2 quantile-average', 'AdaptV(P3)', f'single:{C2Q}'),
             ('(7a) AdaptV(P6) vs Chronos-2 quantile-average', 'AdaptV(P6)', f'single:{C2Q}'),
             ('(7b) AdaptV(P7) vs Chronos-2 quantile-average', 'AdaptV(P7)', f'single:{C2Q}'),
             ('(8a) AdaptV(P6) vs TimesFM-2.5', 'AdaptV(P6)', f'single:{TF}'),
             ('(8b) AdaptV(P7) vs TimesFM-2.5', 'AdaptV(P7)', f'single:{TF}'),
             ('(9a) AdaptV(P6) vs val-selected candidate of P6', 'AdaptV(P6)', 'VALSEL(P6)'),
             ('(9b) AdaptV(P7) vs val-selected candidate of P7', 'AdaptV(P7)', 'VALSEL(P7)'),
             ('(10a) AdaptV(P6) vs hindsight-best candidate of P6 [ORACLE]', 'AdaptV(P6)', 'HINDSIGHT(P6)'),
             ('(10b) AdaptV(P7) vs hindsight-best candidate of P7 [ORACLE]', 'AdaptV(P7)', 'HINDSIGHT(P7)'),
             ('(x) Chronos-2 quantile-average vs TimesFM-2.5', f'single:{C2Q}', f'single:{TF}'),
             ('(x) Chronos-2 quantile-average vs Chronos-2 median', f'single:{C2Q}', f'single:{C2}'),
             ('(x) AdaptV(P6) vs LightGBM Global', 'AdaptV(P6)', 'single:lgbm:Global')]
    res = []
    for lab, a, b in comps:
        if not all(a in arms_w[w][0] and b in arms_w[w][0] for w in CONF):
            continue
        lr, lb, wh, wd = [], [], [], []
        for w in CONF:
            arms, st = arms_w[w]
            idx = (st[:, :, None] + np.arange(L)).reshape(B, -1)[:, :NT]
            da, db = arms[a]['day'], arms[b]['day']
            lr.append(np.log(da.sum() / db.sum())); lb.append(np.log(da[idx].sum(1) / db[idx].sum(1)))
            wh.append((arms[a]['hh'] < arms[b]['hh']).mean()); wd.append((da < db).mean())
        bt = np.mean(lb, 0); est = float(np.mean(lr))
        p = max(float((np.abs(bt - est) >= abs(est)).mean()), 1 / B)
        res.append(dict(config=mode, comparison=lab, A=a, B=b, ratio=float(np.exp(est)),
                        lo=float(np.exp(np.quantile(bt, 0.025))), hi=float(np.exp(np.quantile(bt, 0.975))),
                        basic_lo=float(np.exp(2 * est - np.quantile(bt, 0.975))),
                        basic_hi=float(np.exp(2 * est - np.quantile(bt, 0.025))), p=p,
                        **{f'ratio_w{w}': float(np.exp(x)) for w, x in zip(CONF, lr)},
                        hh_win_rate=float(np.mean(wh)), date_win_rate=float(np.mean(wd))))
    df = pd.DataFrame(res)
    main_ = ~df.comparison.str.startswith('(x)')
    df['p_holm'] = np.nan
    df.loc[main_, 'p_holm'] = holm(df.loc[main_, 'p'].values)
    df['n_holm_family'] = int(main_.sum())
    od = os.path.join(root, 'point'); os.makedirs(od, exist_ok=True)
    df.to_csv(os.path.join(od, 'extra_comparisons.csv'), index=False)
    pd.DataFrame(hh_rows).to_csv(os.path.join(od, 'household_quantiles.csv'), index=False)
    pd.DataFrame(srows).to_csv(os.path.join(od, 'selected_candidates.csv'), index=False)
    print(df[['comparison', 'ratio', 'lo', 'hi', 'p_holm', 'hh_win_rate']].round(4).to_string())


if __name__ == '__main__':
    main()
