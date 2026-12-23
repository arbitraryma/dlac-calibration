"""Stage 2 (light): rolling-weight evaluation on saved candidate errors.

Per window:   python evaluate.py --dataset london --window 3      -> <paths.eval>/<dataset>_w3.npz/.json
Summary:      python evaluate.py --summary                         -> <paths.tables>/*.csv, *.json, summary.md

Protocol (identical to ../pilots_roll.run_roll for the primary methods):
  weights re-estimated every test day k from the trailing V days [k-V, k); tuning parameters (alpha for RA,
  (a, b) for slot level) chosen prequentially on the last V validation days only, then frozen.
Primary methods (fixed in advance): RA-CV, SlotRA-CV.
Baselines added for the full run:
  Pooled-ToD      slot weights shared by all households (slot risk averaged over all households; b = 1 with
                  global neighbours), rolled daily with the same V  [Taylor & Majithia / Capezza style]
  Grabner-greedy  per household: rank candidates on the 28 validation days, add in rank order while the
                  validation MSE of the equal-weight average improves; static            [Grabner et al.]
  Qin-static      per-household convex weights fitted once on the 28 validation days, frozen  [Qin et al.]
  AdaptV-SlotRA   each test day pick V in V_grid by the last 7 days' SlotRA-CV performance
                  (per household; and a pooled variant choosing one V for all households)
Metrics: per-household MSE / test variance and MAE / test mean absolute deviation; Diebold-Mariano
(HLN-corrected, squared loss, h = 48) per household for SlotRA-CV vs each baseline, BH-adjusted at 5%.
"""
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
from scipy import stats
from common import load_config, simplex_batch, norm_Q, loo_mean, DAY

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
AB = [(a, b) for a in ALPHAS for b in ALPHAS if a + b <= 1 + 1e-9]
ADAPT_V_BASELINES = ['Hard-select', 'Pooled-ToD', 'SAP', 'Slot-SAP', 'SlotRA-CV']
DM_BASELINES = ['SAP', 'Equal-wt', 'Best-single', 'RA-CV', 'Slot-SAP', 'Pooled-ToD', 'Grabner-greedy', 'Qin-static']


# ------------------------------------------------------------------ rolling machinery
class Roller:
    def __init__(self, E, S):
        self.E, self.S = E, S
        self.N, n, self.M = E.shape
        nd = n // DAY
        Er = E.reshape(self.N, nd, S, DAY // S, self.M)
        cum = np.zeros((nd + 1, self.N, S, self.M, self.M))
        for d in range(nd):                       # running sum, no (nd, ...) temporary
            cum[d + 1] = cum[d] + np.einsum('nsrk,nsrl->nskl', Er[:, d], Er[:, d])
        self.cum = cum

    def Q(self, lo, hi):
        Cs = self.cum[hi] - self.cum[lo]
        nrows = (hi - lo) * DAY
        Qa, Qs = Cs.sum(1) / nrows, Cs / (nrows / self.S)
        return norm_Q(Qa), norm_Q(Qs)

    def day_err(self, k, W):
        e = self.E[:, k * DAY:(k + 1) * DAY]
        if W.ndim == 2:
            return np.einsum('ntm,nm->nt', e, W)
        return np.einsum('ntm,ntm->nt', e, np.repeat(W, DAY // self.S, axis=1))


def w_ra(Qn, a, lab):
    return simplex_batch((1 - a) * Qn + a * loo_mean(Qn, lab)) if a > 0 else simplex_batch(Qn)


def w_slot(Qn, Qsn, ab, lab):
    a, b = ab
    mix = (1 - a - b) * Qsn
    if a > 0:
        mix = mix + a * Qn[:, None]
    if b > 0:
        mix = mix + b * loo_mean(Qsn, lab)
    return simplex_batch(mix)


def grabner_weights(E, nval_rows):
    """static greedy equal-weight ensemble per household chosen on validation rows."""
    Ev = E[:, :nval_rows]
    N, _, M = Ev.shape
    rank = np.argsort((Ev ** 2).mean(1), 1)
    sel = np.zeros((N, M), bool)
    sel[np.arange(N), rank[:, 0]] = True
    cur = ((Ev * sel[:, None]).sum(2) ** 2).mean(1)
    active = np.ones(N, bool)
    for m in range(1, M):
        trial = sel.copy()
        trial[np.arange(N), rank[:, m]] = True
        w = trial / trial.sum(1, keepdims=True)
        mse = (np.einsum('ntm,nm->nt', Ev, w) ** 2).mean(1)
        imp = active & (mse < cur)
        sel[imp], cur[imp] = trial[imp], mse[imp]
        active &= imp
    return sel / sel.sum(1, keepdims=True)


# ------------------------------------------------------------------ statistics
def dm_hln(e1, e2, h=DAY, loss='sq'):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction. loss 'sq': d = e1^2 - e2^2 (default);
    loss 'abs': d = |e1| - |e2|. Negative statistic = first forecast better. Returns (stat, two-sided p) per row."""
    if loss == 'sq':
        d = e1.astype(np.float64) ** 2 - e2.astype(np.float64) ** 2
    elif loss == 'abs':
        d = np.abs(e1.astype(np.float64)) - np.abs(e2.astype(np.float64))
    else:
        raise ValueError(loss)
    T = d.shape[1]
    dbar = d.mean(1)
    dc = d - dbar[:, None]
    g0 = (dc * dc).mean(1)
    lr = g0.copy()
    bart = g0.copy()
    for k in range(1, h):
        gk = (dc[:, k:] * dc[:, :-k]).sum(1) / T
        lr += 2 * gk
        bart += 2 * (1 - k / h) * gk
    lr = np.where(lr > 0, lr, bart)                 # fall back to Bartlett weights if not positive
    lr = np.maximum(lr, 1e-300)
    stat = dbar / np.sqrt(lr / T)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(np.abs(stat), T - 1)
    return stat, p


def bh(p, q=0.05):
    n = len(p)
    o = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    ok = p[o] <= thr
    rej = np.zeros(n, bool)
    if ok.any():
        rej[o[:np.max(np.where(ok)[0]) + 1]] = True
    return rej


# ------------------------------------------------------------------ one candidate set
def eval_set(E, tvar, tmad, lab4, seed, nv, nt, Vgrid, S, lookback, names, ex_idx, best_err):
    N, _, M = E.shape
    R = Roller(E, S)
    labr = lab4[np.random.default_rng(seed).permutation(N)]
    glob_lab = np.zeros(N, int)
    nrow = nt * DAY
    te = slice(nv * DAY, (nv + nt) * DAY)
    # static baselines (independent of V)
    Qn_val, _ = R.Q(0, nv)
    W_static = {'Qin-static': simplex_batch(Qn_val), 'Grabner-greedy': grabner_weights(E, nv * DAY)}
    static_err = {k: np.einsum('ntm,nm->nt', E[:, te], W) for k, W in W_static.items()}
    perV, series, extra = {}, {}, {}
    for V in Vgrid:
        t0 = time.time()
        base = nv - V
        cv_a = {a: 0.0 for a in ALPHAS}
        cv_ab = {ab: 0.0 for ab in AB}
        for k in range(base + int(np.ceil(V / 2)), nv):
            Qn, Qsn = R.Q(max(base, k - V), k)
            for a in ALPHAS:
                cv_a[a] += (R.day_err(k, w_ra(Qn, a, lab4)) ** 2).mean()
            for ab in AB:
                cv_ab[ab] += (R.day_err(k, w_slot(Qn, Qsn, ab, lab4)) ** 2).mean()
        acv = min(cv_a, key=cv_a.get)
        abcv = min(cv_ab, key=cv_ab.get)
        a_only = min([k for k in cv_ab if k[1] == 0], key=cv_ab.get)
        b_only = min([k for k in cv_ab if k[0] == 0], key=cv_ab.get)
        specs = {nm: ('single', j) for j, nm in enumerate(names)}
        specs.update({'Equal-wt': ('EW', None), 'Hard-select': ('hard', None)})
        for a in ALPHAS:
            specs[f'RA a={a}'] = ('RA', (a, lab4))
        specs['RA-CV random-nbrs'] = ('RA', (acv, labr))
        specs['Slot-SAP'] = ('slot', ((0.0, 0.0), lab4))
        specs['SlotRA-CV'] = ('slot', (abcv, lab4))
        specs['Slot own-day only CV'] = ('slot', (a_only, lab4))
        specs['Slot cross-hh only CV'] = ('slot', (b_only, lab4))
        specs['SlotRA-CV random-nbrs'] = ('slot', (abcv, labr))
        specs['Pooled-ToD'] = ('slot', ((0.0, 1.0), glob_lab))
        keep_series = {}                              # spec name -> aliases (RA-CV may equal SAP when acv = 0)
        for spec, alias in [('SlotRA-CV', 'SlotRA-CV'), ('Equal-wt', 'Equal-wt'), ('RA a=0.0', 'SAP'),
                            (f'RA a={acv}', 'RA-CV'), ('Slot-SAP', 'Slot-SAP'), ('Pooled-ToD', 'Pooled-ToD'),
                            ('Hard-select', 'Hard-select')]:
            keep_series.setdefault(spec, []).append(alias)
        sse = {nm: np.zeros(N) for nm in specs}
        sae = {nm: np.zeros(N) for nm in specs}
        ser = {v: np.zeros((N, nrow), np.float32) for vs in keep_series.values() for v in vs}
        dse = np.zeros((N, lookback + nt))           # daily SSE / tvar of SlotRA-CV (lookback + test days)
        wmean = np.zeros((nt, S, M)); wex = np.zeros((nt, len(ex_idx), S, M))
        for k in range(nv - lookback, nv):             # pre-test days, only needed for adaptive V
            Qn, Qsn = R.Q(max(0, k - V), k)
            dse[:, k - nv + lookback] = (R.day_err(k, w_slot(Qn, Qsn, abcv, lab4)) ** 2).sum(1) / tvar
        for i, k in enumerate(range(nv, nv + nt)):
            Qn, Qsn = R.Q(k - V, k)
            for nm, (m, p) in specs.items():
                if m == 'single':
                    W = np.tile(np.eye(M)[p], (N, 1))
                elif m == 'EW':
                    W = np.full((N, M), 1 / M)
                elif m == 'hard':
                    W = np.eye(M)[np.argmin(np.einsum('nkk->nk', Qn), 1)]
                elif m == 'RA':
                    W = w_ra(Qn, *p)
                else:
                    W = w_slot(Qn, Qsn, *p)
                e = R.day_err(k, W)
                sse[nm] += (e ** 2).sum(1)
                sae[nm] += np.abs(e).sum(1)
                for alias in keep_series.get(nm, []):
                    ser[alias][:, i * DAY:(i + 1) * DAY] = e
                if nm == 'SlotRA-CV':
                    dse[:, lookback + i] = (e ** 2).sum(1) / tvar
                    wmean[i] = W.mean(0)
                    wex[i] = W[ex_idx]
        out = {nm: dict(mse=sse[nm] / nrow / tvar, mae=sae[nm] / nrow / tmad) for nm in specs}
        for nm, e in static_err.items():
            out[nm] = dict(mse=(e ** 2).mean(1) / tvar, mae=np.abs(e).mean(1) / tmad)
        out['SAP'] = out['RA a=0.0']
        out['RA-CV'] = out[f'RA a={acv}']
        perV[V] = out
        series[V] = ser
        extra[V] = dict(acv=acv, ab=list(abcv), a_only=list(a_only), b_only=list(b_only), dse=dse,
                        wmean=wmean, wex=wex, seconds=round(time.time() - t0, 1))
    # ---- adaptive V (SlotRA-CV): pick V each test day from the last `lookback` days
    Vs = list(Vgrid)
    D = np.stack([extra[V]['dse'] for V in Vs])                  # (nV, N, lookback+nt)
    for mode in ('hh', 'pooled'):
        err = np.zeros((N, nrow), np.float32)
        choice = np.zeros((nt, len(Vs)))
        for i in range(nt):
            trail = D[:, :, i:i + lookback].sum(2)                # (nV, N)
            if mode == 'pooled':
                pick = np.full(N, np.argmin(trail.sum(1)))
            else:
                pick = np.argmin(trail, 0)
            for vi, V in enumerate(Vs):
                rows = pick == vi
                err[rows, i * DAY:(i + 1) * DAY] = series[V]['SlotRA-CV'][rows, i * DAY:(i + 1) * DAY]
                choice[i, vi] = rows.mean()
        nm = 'AdaptV-SlotRA' + ('' if mode == 'hh' else ' pooled')
        res = dict(mse=(err.astype(np.float64) ** 2).mean(1) / tvar, mae=np.abs(err).mean(1) / tmad)
        for V in Vs:
            perV[V][nm] = res
        extra['adaptive_' + mode] = dict(choice_share=choice.mean(0).tolist(), err=err)
    # ---- Diebold-Mariano: SlotRA-CV vs baselines, per household, BH at 5%
    dm = {}
    for V in Vs:
        a_err = series[V]['SlotRA-CV']
        base_err = dict(series[V])
        base_err.update(static_err)
        base_err['Best-single'] = best_err
        targets = {b: base_err[b] for b in DM_BASELINES}
        dm[V] = {}
        for b, e2 in targets.items():
            st, p = dm_hln(a_err, e2)
            rej = bh(p)
            dm[V][b] = dict(stat=st, p=p, sig_better=float((rej & (st < 0)).mean()),
                            sig_worse=float((rej & (st > 0)).mean()))
        for mode in ('hh', 'pooled'):
            st, p = dm_hln(extra['adaptive_' + mode]['err'], a_err)
            rej = bh(p)
            dm[V][f'AdaptV-{mode} vs fixed'] = dict(stat=st, p=p, sig_better=float((rej & (st < 0)).mean()),
                                                     sig_worse=float((rej & (st > 0)).mean()))
    # ---- Diebold-Mariano: Adaptive V (household-level and pooled V choice) vs baselines, squared and absolute loss
    adapt_targets = {'Best-single': best_err, 'Qin-static': static_err['Qin-static'],
                     'Grabner-greedy': static_err['Grabner-greedy'], 'Equal-wt': series[Vs[0]]['Equal-wt']}
    for V in Vs:                                                   # V-dependent baselines, one comparison per fixed V
        for b in ADAPT_V_BASELINES:
            adapt_targets[f'{b} V={V}'] = series[V][b]
    dm_adapt = []
    for mode in ('hh', 'pooled'):
        a_err = extra['adaptive_' + mode]['err']
        for b, e2 in adapt_targets.items():
            for loss in ('sq', 'abs'):
                st, p = dm_hln(a_err, e2, loss=loss)
                rej = bh(p)
                dm_adapt.append(dict(method='AdaptV-SlotRA' + ('' if mode == 'hh' else ' pooled'), baseline=b,
                                     loss=loss, stat=st, p=p, sig_better=float((rej & (st < 0)).mean()),
                                     sig_worse=float((rej & (st > 0)).mean())))
    return perV, extra, dm, dm_adapt


def run_window(cfg, dataset, window):
    ev = cfg['evaluation']
    path = os.path.join(cfg['paths']['candidates'], f'{dataset}_w{window}.npz')
    d = np.load(path, allow_pickle=True)
    E_all = d['E']
    names_all = [str(x) for x in d['names']]
    nv, nt = int(d['val_days']), int(d['test_days'])
    tvar, tmad, lab4 = d['tvar'].astype(np.float64), d['tmad'].astype(np.float64), d['lab4']
    seed = window + cfg.get('seed_offset', 0)
    N = len(tvar)
    te = slice(nv * DAY, (nv + nt) * DAY)
    single = {nm: dict(mse=(E_all[:, te, j].astype(np.float64) ** 2).mean(1) / tvar,
                       mae=np.abs(E_all[:, te, j]).mean(1) / tmad) for j, nm in enumerate(names_all)}
    jbest = int(np.argmin([single[nm]['mse'].mean() for nm in names_all]))   # hindsight, any family
    best_err = E_all[:, te, jbest]
    ex_idx = np.sort(np.random.default_rng(100 + seed).choice(N, min(ev['n_example_households'], N), replace=False))
    flat, summ, wsum = {}, dict(dataset=dataset, window=window, td=int(d['td']), t0=str(d['t0']), N=N,
                                best_single=names_all[jbest], smoke=bool(d['smoke']), sets={}), {}
    for nm, v in single.items():
        for met, arr in v.items():
            flat[f'single|{nm}|{met}'] = arr.astype(np.float32)
    for set_name, cols in ev['candidate_sets'].items():
        t0 = time.time()
        names = [names_all[c] for c in cols]
        perV, extra, dm, dm_adapt = eval_set(E_all[:, :, cols].astype(np.float64), tvar, tmad, lab4, seed, nv, nt,
                                   ev['V_grid'], ev['slots'], ev['adaptive_lookback'], names, ex_idx, best_err)
        s = dict(names=names, seconds=round(time.time() - t0, 1), V={})
        for V, out in perV.items():
            for meth, v in out.items():
                for met, arr in v.items():
                    flat[f'{set_name}|{V}|{meth}|{met}'] = arr.astype(np.float32)
            for b, r in dm[V].items():
                flat[f'{set_name}|{V}|DM {b}|stat'] = r['stat'].astype(np.float32)
                flat[f'{set_name}|{V}|DM {b}|p'] = r['p'].astype(np.float32)
            wsum[f'{set_name}|{V}|wmean'] = extra[V]['wmean']
            wsum[f'{set_name}|{V}|wex'] = extra[V]['wex']
            s['V'][V] = dict(mean_mse={m: float(v['mse'].mean()) for m, v in out.items()},
                             mean_mae={m: float(v['mae'].mean()) for m, v in out.items()},
                             cv=dict(acv=extra[V]['acv'], ab=extra[V]['ab'], a_only=extra[V]['a_only'],
                                     b_only=extra[V]['b_only']),
                             dm={b: dict(sig_better=r['sig_better'], sig_worse=r['sig_worse']) for b, r in dm[V].items()},
                             seconds=extra[V]['seconds'])
        for r in dm_adapt:
            k = f"{set_name}|DMA {r['method']}|{r['baseline']}|{r['loss']}"
            flat[k + '|stat'] = r['stat'].astype(np.float32)
            flat[k + '|p'] = r['p'].astype(np.float32)
        s['dm_adaptv'] = [{k: v for k, v in r.items() if k not in ('stat', 'p')} for r in dm_adapt]
        s['adaptive_choice_share'] = {m: dict(zip(map(str, ev['V_grid']), extra['adaptive_' + m]['choice_share']))
                                      for m in ('hh', 'pooled')}
        summ['sets'][set_name] = s
        print(f'{dataset} w{window} {set_name:14s} ' + ' '.join(
            f"V={V}: SAP {s['V'][V]['mean_mse']['SAP']:.4f} EW {s['V'][V]['mean_mse']['Equal-wt']:.4f} "
            f"SlotRA-CV {s['V'][V]['mean_mse']['SlotRA-CV']:.4f}" for V in ev['V_grid']) +
            f" ({s['seconds']:.0f}s)", flush=True)
    os.makedirs(cfg['paths']['eval'], exist_ok=True)
    stem = os.path.join(cfg['paths']['eval'], f'{dataset}_w{window}')
    np.savez_compressed(stem + '.npz', ids=d['ids'], mean_load=d['mean_load'], sd_load=d['sd_load'],
                        ex_ids=d['ids'][ex_idx], **flat)
    np.savez_compressed(stem + '_weights.npz', **wsum)
    json.dump(summ, open(stem + '.json', 'w'), indent=1)


# ------------------------------------------------------------------ summary across windows
def gmean(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean()))


SHOW = ['Best-single', 'Equal-wt', 'Hard-select', 'SAP', 'RA-CV', 'Slot-SAP', 'SlotRA-CV', 'AdaptV-SlotRA',
        'AdaptV-SlotRA pooled', 'Pooled-ToD', 'Grabner-greedy', 'Qin-static']


def summarise(cfg):
    ev = cfg['evaluation']
    os.makedirs(cfg['paths']['tables'], exist_ok=True)
    rows, dmrows, winrows, adrows, dmarows = [], [], [], [], []
    for js in sorted(glob.glob(os.path.join(cfg['paths']['eval'], '*_w*.json'))):
        s = json.load(open(js))
        f = np.load(js.replace('.json', '.npz'))
        names_all = sorted({k.split('|')[1] for k in f.files if k.startswith('single|')})
        best = min(names_all, key=lambda nm: f[f'single|{nm}|mse'].mean())
        best_mse, best_mae = f[f'single|{best}|mse'], f[f'single|{best}|mae']
        for set_name, st in s['sets'].items():
            for V in map(str, ev['V_grid']):
                key = lambda m, met: f'{set_name}|{V}|{m}|{met}'
                sap, ew = f[key('SAP', 'mse')], f[key('Equal-wt', 'mse')]
                meths = [m for m in st['V'][V]['mean_mse']] + ['Best-single']
                for m in meths:
                    mse = best_mse if m == 'Best-single' else f[key(m, 'mse')]
                    mae = best_mae if m == 'Best-single' else f[key(m, 'mae')]
                    rows.append(dict(dataset=s['dataset'], window=s['window'], td=s['td'], set=set_name, V=int(V),
                                     method=m, N=s['N'], mse=float(mse.mean()), mae=float(mae.mean()),
                                     vs_best=float(mse.mean() / best_mse.mean()),
                                     vs_ew=float(mse.mean() / ew.mean()), vs_sap=float(mse.mean() / sap.mean()),
                                     mae_vs_best=float(mae.mean() / best_mae.mean()),
                                     share_better_sap=float((mse < sap).mean()),
                                     share_better_best=float((mse < best_mse).mean())))
                for b, r in st['V'][V]['dm'].items():
                    dmrows.append(dict(dataset=s['dataset'], window=s['window'], set=set_name, V=int(V),
                                       comparison=b, **r))
                cv = st['V'][V]['cv']
                winrows.append(dict(dataset=s['dataset'], window=s['window'], set=set_name, V=int(V),
                                    acv=cv['acv'], ab=str(cv['ab'])))
            for r in st.get('dm_adaptv', []):
                dmarows.append(dict(dataset=s['dataset'], window=s['window'], set=set_name, N=s['N'], **r))
            for m, sh in st['adaptive_choice_share'].items():
                adrows.append(dict(dataset=s['dataset'], window=s['window'], set=set_name, mode=m, **sh))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg['paths']['tables'], 'per_window.csv'), index=False)
    pd.DataFrame(dmrows).to_csv(os.path.join(cfg['paths']['tables'], 'dm_per_window.csv'), index=False)
    pd.DataFrame(winrows).to_csv(os.path.join(cfg['paths']['tables'], 'cv_choices.csv'), index=False)
    pd.DataFrame(adrows).to_csv(os.path.join(cfg['paths']['tables'], 'adaptive_v_choices.csv'), index=False)
    agg = df.groupby(['dataset', 'set', 'V', 'method']).agg(
        n_windows=('window', 'nunique'), vs_best=('vs_best', gmean), vs_ew=('vs_ew', gmean),
        vs_sap=('vs_sap', gmean), mae_vs_best=('mae_vs_best', gmean),
        share_better_sap=('share_better_sap', 'mean'), share_better_best=('share_better_best', 'mean'),
        windows_beating_best=('vs_best', lambda x: int((x < 1).sum()))).reset_index()
    agg.to_csv(os.path.join(cfg['paths']['tables'], 'summary.csv'), index=False)
    dma = pd.DataFrame(dmrows).groupby(['dataset', 'set', 'V', 'comparison'])[['sig_better', 'sig_worse']] \
        .mean().reset_index()
    dma.to_csv(os.path.join(cfg['paths']['tables'], 'dm_summary.csv'), index=False)
    md = []
    for (ds, cs), g in agg.groupby(['dataset', 'set']):
        md.append(f'\n### {ds} — {cs} (geo-mean over {g.n_windows.max()} windows; MSE / best single in hindsight)\n')
        piv = g[g.method.isin(SHOW)].pivot(index='method', columns='V', values='vs_best').reindex(SHOW).dropna(how='all')
        md.append(piv.round(3).to_markdown())
    if dmarows:
        md += dm_adaptv_tables(cfg, pd.DataFrame(dmarows))
    open(os.path.join(cfg['paths']['tables'], 'summary.md'), 'w').write('\n'.join(md))
    print('\n'.join(md))


def dm_adaptv_tables(cfg, d):
    """DM tests of Adaptive V vs baselines: per-window and window-averaged share of households significantly
    better / worse (BH 5 %), plus extra scopes such as Ausgrid without window 7. Returns markdown lines."""
    tdir = cfg['paths']['tables']
    keys = ['set', 'method', 'baseline', 'loss']
    d = d[['dataset', 'window', 'N'] + keys + ['sig_better', 'sig_worse']]
    d.to_csv(os.path.join(tdir, 'dm_adaptv_per_window.csv'), index=False)
    scopes = [(ds, d[d.dataset == ds]) for ds in cfg['datasets'] if (d.dataset == ds).any()]   # config order
    for name, sc in cfg['evaluation'].get('extra_scopes', {}).items():
        g = d[(d.dataset == sc['dataset']) & ~d.window.isin(sc.get('exclude_windows', []))]
        if len(g):
            scopes.append((name, g))
    agg = pd.concat([g.groupby(keys).agg(n_windows=('window', 'nunique'), sig_better=('sig_better', 'mean'),
                                         sig_worse=('sig_worse', 'mean')).reset_index().assign(dataset=name)
                     for name, g in scopes])
    agg = agg[['dataset'] + keys + ['n_windows', 'sig_better', 'sig_worse']]
    agg.to_csv(os.path.join(tdir, 'dm_adaptv_summary.csv'), index=False)
    # compact table: primary set, household-level V choice
    cset, meth = 'linear+lgbm', 'AdaptV-SlotRA'
    order = ['Best-single', 'Qin-static', 'Grabner-greedy', 'Equal-wt'] + \
            [f'{b} V={V}' for b in ADAPT_V_BASELINES for V in cfg['evaluation']['V_grid']]
    cols = [name for name, _ in scopes]
    a = agg[(agg.set == cset) & (agg.method == meth)].set_index(['dataset', 'baseline', 'loss'])
    cell = lambda ds, b: (f"{100 * a.loc[(ds, b, 'sq'), 'sig_better']:.1f} / {100 * a.loc[(ds, b, 'sq'), 'sig_worse']:.1f} "
                          f"({100 * a.loc[(ds, b, 'abs'), 'sig_better']:.1f} / {100 * a.loc[(ds, b, 'abs'), 'sig_worse']:.1f})")
    tab = pd.DataFrame({ds: [cell(ds, b) for b in order] for ds in cols}, index=order)
    tab.index.name = 'AdaptV-SlotRA vs'
    return ['\n## Adaptive V significance\n',
            f'DM (HLN, h = 48), per household and window, BH 5 %; {meth} (household-level V choice), set {cset}. '
            '% of households significantly better / worse, mean over windows; squared loss, absolute loss in '
            'brackets. Pooled V choice and all candidate sets: dm_adaptv_summary.csv.\n', tab.to_markdown()]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--dataset')
    ap.add_argument('--window', type=int)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.summary:
        summarise(cfg)
    else:
        run_window(cfg, a.dataset, a.window)
