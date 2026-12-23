"""Diagnostics of the FM pilot (EXPERIMENTAL_DESIGN.md §8). Run after fm_summarize.py (needs results/diag_raw and
results/tables/household_nmse.csv.gz). Test days only unless stated.
  python scripts/fm_diag.py
-> results/tables/diag_*.csv, results/diag_raw/errdep_<ds>_w<k>.npz
"""
import itertools, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
sys.path.insert(0, NOV)
import numpy as np
import pandas as pd
import rpool.core as core
for _m in (7, 8, 9):
    core._SUPS[_m] = [list(c) for r in range(1, _m + 1) for c in itertools.combinations(range(_m), r)]
from rpool.core import Cum, norm_Q, loo_group_mean, simplex_qp

DAY, S, NV, NT = 48, 8, 28, 28
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
TAB, RAW, CACHE = (os.path.join(HERE, 'results', x) for x in ('tables', 'diag_raw', 'cache_pools'))
C2, TF = 'fm:Chronos-2', 'fm:TimesFM-2.5'
DEP = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'nhits:Global#s0', 'nhits:L-ft#s0', C2, TF]
SHORT = {'lin:Global': 'linG', 'lin:Local': 'linL', 'lgbm:Global': 'gbmG', 'lgbm:K4': 'gbmK4', 'lgbm:Local': 'gbmL',
         'nhits:Global#s0': 'nhG', 'nhits:L-ft#s0': 'nhL', C2: 'Chronos-2', TF: 'TimesFM'}


def dep_mats(E):
    """E (N, T, M) -> per-household correlation, normalised uncentred second moment, covariance (N, M, M)."""
    T = E.shape[1]
    Q = np.einsum('ntk,ntl->nkl', E, E) / T
    mu = E.mean(1)
    C = Q - np.einsum('nk,nl->nkl', mu, mu)
    sd = np.sqrt(np.einsum('nkk->nk', C))
    R = C / (sd[:, :, None] * sd[:, None, :] + 1e-12)
    return R, norm_Q(Q), C


def error_dependence():
    rows, rows_fm = [], []
    for ds, ws in CELLS.items():
        for w in ws:
            sg = np.load(os.path.join(CACHE, f'singles_{ds}_w{w}.npz'), allow_pickle=True)
            names = [str(x) for x in sg['names']]
            E = sg['E'][:, NV * DAY:].astype(np.float64)[..., [names.index(n) for n in DEP]]      # (N, 1344, 9)
            N = len(E)
            yhatG = -E[..., DEP.index('lgbm:Global')]           # forecast level up to the household's Z: rank only
            out = {}
            R, Qn, C = dep_mats(E)
            out['all'] = (R, Qn, C)
            Er = E.reshape(N, NT, S, DAY // S, -1)
            for s in range(S):
                out[f'slot{s}'] = dep_mats(Er[:, :, s].reshape(N, -1, len(DEP)))
            lab4 = sg['lab4']
            # high-load periods: top decile of the realised standardised load within each household (descriptive)
            Z = np.load(os.path.join(HERE, 'results/fm_raw', f'chronos2_{ds}_w{w}_pilot.npz'))['Z'][:, 28:].reshape(N, -1)
            thr = np.quantile(Z, 0.9, axis=1, keepdims=True)
            hi = Z >= thr
            Rh = np.stack([dep_mats(E[i][hi[i]][None])[0][0] for i in range(N)])
            np.savez_compressed(os.path.join(RAW, f'errdep_{ds}_w{w}.npz'), names=np.array(DEP), lab4=lab4,
                                R=R.astype(np.float32), Qn=Qn.astype(np.float32), C=C.astype(np.float32),
                                R_slot=np.stack([out[f'slot{s}'][0] for s in range(S)], 1).astype(np.float32),
                                R_high=Rh.astype(np.float32))
            def add(scope, Rm, Qm, Cm):
                for i, j in itertools.combinations(range(len(DEP)), 2):
                    rows.append(dict(dataset=ds, window=w, scope=scope, a=SHORT[DEP[i]], b=SHORT[DEP[j]],
                                     corr=float(np.nanmean(Rm[:, i, j])), corr_median=float(np.nanmedian(Rm[:, i, j])),
                                     q_norm=float(Qm[:, i, j].mean()), cov=float(Cm[:, i, j].mean())))
            add('all', R, Qn, C)
            for s in range(S):
                add(f'slot{s}', *out[f'slot{s}'])
            add('high-load decile', Rh, Rh * np.nan, Rh * np.nan)
            for g in np.unique(lab4):
                add(f'lab4={g}', R[lab4 == g], Qn[lab4 == g], C[lab4 == g])
            # FM-specific: max correlation of each FM with any existing candidate, per household
            exist = [DEP.index(n) for n in DEP[:7]]
            for fm in (C2, TF):
                k = DEP.index(fm)
                mx = R[:, k, exist].max(1)
                rel = np.einsum('nkk->nk', Qn)[:, k] / np.einsum('nkk->nk', Qn)[:, exist].min(1)
                rows_fm.append(dict(dataset=ds, window=w, fm=SHORT[fm], max_corr_existing_mean=float(mx.mean()),
                                    max_corr_existing_q10=float(np.quantile(mx, 0.1)),
                                    max_corr_existing_q90=float(np.quantile(mx, 0.9)),
                                    share_hh_maxcorr_below_0_9=float((mx < 0.9).mean()),
                                    rel_second_moment_vs_best_existing_median=float(np.median(rel)),
                                    corr_with_other_fm=float(R[:, DEP.index(C2), DEP.index(TF)].mean())))
            print('errdep', ds, w, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'diag_error_dependence.csv'), index=False)
    pd.DataFrame(rows_fm).to_csv(os.path.join(TAB, 'diag_fm_complementarity.csv'), index=False)


def fm_weights():
    rows, hh_rows, slot_rows, day_rows = [], [], [], []
    for pool in ('P4', 'P5', 'P6', 'P8', 'P6noT'):
        for ds, ws in CELLS.items():
            for w in ws:
                f = os.path.join(RAW, f'{pool}_{ds}_w{w}.npz')
                if not os.path.exists(f):
                    continue
                d = np.load(f, allow_pickle=True)
                names = [str(x) for x in d['names']]
                W = d['W_adapt'].astype(np.float64)                          # (N, NT, S, M)
                fmi = [names.index(x) for x in (C2, TF) if x in names]
                for lab, ii in [(SHORT[names[i]], [i]) for i in fmi] + [('total FM', fmi)]:
                    x = W[..., ii].sum(-1)                                   # (N, NT, S)
                    hs = x.mean(1)                                           # household-slot mean over days
                    rows.append(dict(pool=pool, dataset=ds, window=w, weight=lab, mean=x.mean(),
                                     hh_mean_q10=np.quantile(x.mean((1, 2)), 0.1), hh_mean_q50=np.median(x.mean((1, 2))),
                                     hh_mean_q90=np.quantile(x.mean((1, 2)), 0.9),
                                     **{f'share_hs_gt_{t}': float((hs > t).mean()) for t in (0.05, 0.10, 0.25)},
                                     **{f'share_hsd_gt_{t}': float((x > t).mean()) for t in (0.05, 0.10, 0.25)},
                                     share_hsd_zero=float((x < 1e-6).mean())))
                    for s in range(S):
                        slot_rows.append(dict(pool=pool, dataset=ds, window=w, weight=lab, slot=s, mean=x[:, :, s].mean(),
                                              q25=np.quantile(x[:, :, s].mean(1), 0.25), q75=np.quantile(x[:, :, s].mean(1), 0.75)))
                    for t in range(NT):
                        day_rows.append(dict(pool=pool, dataset=ds, window=w, weight=lab, day=t, mean=x[:, t].mean()))
                    hh_rows.append(pd.DataFrame(dict(pool=pool, dataset=ds, window=w, weight=lab,
                                                     id=[str(i) for i in d['ids']], hh_weight=x.mean((1, 2)))))
                for j, nm in enumerate(names):                              # all candidates (for figures)
                    rows.append(dict(pool=pool, dataset=ds, window=w, weight='cand:' + SHORT.get(nm, nm),
                                     mean=W[..., j].mean()))
                # V selection frequencies and weight turnover (regularised vs unregularised)
                vc = d['V_choice']
                for V in (3, 7, 14, 28):
                    rows.append(dict(pool=pool, dataset=ds, window=w, weight=f'Vfreq{V}', mean=float((vc == V).mean())))
                Wu = d['W_adapt_unreg'].astype(np.float64)
                rows.append(dict(pool=pool, dataset=ds, window=w, weight='turnover_reg',
                                 mean=float(np.abs(np.diff(W, axis=1)).sum(3).mean())))
                rows.append(dict(pool=pool, dataset=ds, window=w, weight='turnover_unreg',
                                 mean=float(np.abs(np.diff(Wu, axis=1)).sum(3).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'diag_fm_weights.csv'), index=False)
    pd.DataFrame(slot_rows).to_csv(os.path.join(TAB, 'diag_fm_weights_slot.csv'), index=False)
    pd.DataFrame(day_rows).to_csv(os.path.join(TAB, 'diag_fm_weights_day.csv'), index=False)
    pd.concat(hh_rows).to_csv(os.path.join(TAB, 'diag_fm_weights_household.csv.gz'), index=False)
    # V frequencies for P0 / P7 too
    vr = []
    for pool in ('P0', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P0noT', 'P6noT'):
        for ds, ws in CELLS.items():
            for w in ws:
                f = os.path.join(RAW, f'{pool}_{ds}_w{w}.npz')
                if os.path.exists(f):
                    d = np.load(f)
                    for V in (3, 7, 14, 28):
                        vr.append(dict(pool=pool, dataset=ds, window=w, V=V, freq=float((d['V_choice'] == V).mean())))
                    W = d['W_adapt'].astype(np.float64); Wu = d['W_adapt_unreg'].astype(np.float64)
                    vr.append(dict(pool=pool, dataset=ds, window=w, V='turnover_reg', freq=float(np.abs(np.diff(W, axis=1)).sum(3).mean())))
                    vr.append(dict(pool=pool, dataset=ds, window=w, V='turnover_unreg', freq=float(np.abs(np.diff(Wu, axis=1)).sum(3).mean())))
    pd.DataFrame(vr).to_csv(os.path.join(TAB, 'diag_vfreq_turnover.csv'), index=False)


def heterogeneity():
    hn = pd.read_csv(os.path.join(TAB, 'household_nmse.csv.gz'))
    ch = pd.read_csv(os.path.join(HERE, 'results/household_characteristics_all.csv'))
    ch['id'] = ch['id'].astype(str); hn['id'] = hn['id'].astype(str)
    wt = pd.read_csv(os.path.join(TAB, 'diag_fm_weights_household.csv.gz')); wt['id'] = wt['id'].astype(str)
    piv = hn[hn.method == 'AdaptV'].pivot_table(index=['dataset', 'window', 'id'], columns='pool', values='nmse').reset_index()
    rows = []
    for tgt, ref in (('P6', 'P0'), ('P4', 'P0'), ('P5', 'P0'), ('P8', 'P7'), ('P6noT', 'P0noT')):
        if tgt not in piv or ref not in piv:
            continue
        x = piv[['dataset', 'window', 'id', tgt, ref]].dropna().copy()
        x['logratio'] = np.log(x[tgt] / x[ref])
        x = x.merge(ch, on=['dataset', 'window', 'id'], how='left')
        fw = wt[(wt.pool == tgt) & (wt.weight == 'total FM')][['dataset', 'window', 'id', 'hh_weight']]
        x = x.merge(fw, on=['dataset', 'window', 'id'], how='left')
        for ds in CELLS:
            xd = x[x.dataset == ds]
            for var in ('mean_load', 'cv', 'acf48', 'acf336', 'irregularity', 'zero_share'):
                # terciles within window (training-window characteristics)
                q = xd.groupby('window')[var].transform(lambda v: pd.qcut(v.rank(method='first'), 3, labels=['low', 'mid', 'high']))
                for g, sub in xd.groupby(q):
                    rows.append(dict(comparison=f'AdaptV({tgt}) vs AdaptV({ref})', dataset=ds, variable=var, group=str(g),
                                     n=len(sub), mean_ratio=float(np.exp(sub.logratio.mean())),
                                     share_improved=float((sub.logratio < 0).mean()), fm_weight=float(sub.hh_weight.mean())))
            for g, sub in xd.groupby('lab4'):
                rows.append(dict(comparison=f'AdaptV({tgt}) vs AdaptV({ref})', dataset=ds, variable='lab4 cluster',
                                 group=str(g), n=len(sub), mean_ratio=float(np.exp(sub.logratio.mean())),
                                 share_improved=float((sub.logratio < 0).mean()), fm_weight=float(sub.hh_weight.mean())))
        x.to_csv(os.path.join(TAB, f'diag_hh_gain_{tgt}_vs_{ref}.csv.gz'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'diag_heterogeneity.csv'), index=False)


def spectra(Q):
    ev = np.clip(np.linalg.eigvalsh(Q), 0, None)
    lmax, lmin = ev[..., -1], ev[..., 0]
    p = ev / np.maximum(ev.sum(-1, keepdims=True), 1e-300)
    er = np.exp(-(p * np.log(np.where(p > 0, p, 1))).sum(-1))
    return np.log10(np.maximum(lmax, 1e-300) / np.maximum(lmin, 1e-12 * lmax + 1e-300)), er, ev


def risk_matrices():
    rows, hist = [], {}
    for pool in ('P0', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8'):
        for ds, ws in CELLS.items():
            for w in ws:
                f = os.path.join(RAW, f'{pool}_{ds}_w{w}.npz')
                if not os.path.exists(f):
                    continue
                ab = json.loads(str(np.load(f)['ab']))
                c = np.load(os.path.join(CACHE, pool, f'{ds}_w{w}.npz'), allow_pickle=True)
                cum = Cum(c['E'].astype(np.float64))
                glob = np.zeros(cum.N, int)
                for V in (3, 7, 14, 28):
                    a, b = eval(ab[f'ab@V{V}'])
                    lc_u, lc_r, er_u, er_r, ws_u, ws_r = [], [], [], [], [], []
                    for k in range(NV, NV + NT, 3):                       # every 3rd test day (cost)
                        Qs, Qa = cum.Q(max(0, k - V), k)
                        Qs, Qa = norm_Q(Qs), norm_Q(Qa)
                        mix = (1 - a - b) * Qs
                        if a > 0:
                            mix = mix + a * Qa[:, None]
                        if b > 0:
                            mix = mix + b * loo_group_mean(Qs, glob)
                        cu, eu, _ = spectra(Qs); cr, erg, _ = spectra(mix)
                        lc_u.append(cu); lc_r.append(cr); er_u.append(eu); er_r.append(erg)
                    lc_u, lc_r, er_u, er_r = (np.concatenate([x.ravel() for x in y]) for y in (lc_u, lc_r, er_u, er_r))
                    rows.append(dict(pool=pool, dataset=ds, window=w, V=V, M=cum.M, a=a, b=b,
                                     log10cond_unreg_median=float(np.median(lc_u)),
                                     log10cond_unreg_q90=float(np.quantile(lc_u, 0.9)),
                                     log10cond_reg_median=float(np.median(lc_r)), log10cond_reg_q90=float(np.quantile(lc_r, 0.9)),
                                     share_unreg_cond_gt_1e6=float((lc_u > 6).mean()),
                                     effrank_unreg_median=float(np.median(er_u)), effrank_reg_median=float(np.median(er_r)),
                                     rank_deficient_rows=bool(6 * V < cum.M)))
                    hist[f'{pool}|{ds}|{w}|{V}|unreg'] = np.quantile(lc_u, np.linspace(0, 1, 101))
                    hist[f'{pool}|{ds}|{w}|{V}|reg'] = np.quantile(lc_r, np.linspace(0, 1, 101))
                print('risk', pool, ds, w, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'diag_risk_matrices.csv'), index=False)
    np.savez_compressed(os.path.join(RAW, 'risk_cond_quantiles.npz'), **hist)


if __name__ == '__main__':
    which = sys.argv[1:] or ['dep', 'weights', 'het', 'risk']
    if 'dep' in which: error_dependence()
    if 'weights' in which: fm_weights()
    if 'het' in which: heterogeneity()
    if 'risk' in which: risk_matrices()
