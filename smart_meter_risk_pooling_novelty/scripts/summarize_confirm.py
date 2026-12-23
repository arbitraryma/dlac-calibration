"""Confirmatory full-scale run (docs/07_CONFIRMATORY_PLAN.md) -> results/tables_confirm/*.csv, results/figures/conf_*.png

  python scripts/summarize_confirm.py --config configs/confirm.yaml

Per (dataset, window): per-household test arrays of every method; AdaptV methods (incl. weight turnover with V
switches and MAE through the same daily V picks); main table (MSE / MAE ratios vs the best single candidate in
hindsight); primary comparisons with paired moving-block bootstrap CIs (geo-mean over windows), Holm within
(scope, V), per-household DM shares (BH 5 %), verdicts per the pre-registered rule; secondary and POST-HOC
comparisons clearly labelled.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml
from summarize import block_idx, dm_daily, bh, NV, NT, TUNE0, DAY, B_BOOT

JT = slice(NV - TUNE0, NV + NT - TUNE0)
LB = 7
THR = 0.995
PRIMARY = 'AdaptV two-way global'
FIXED = {'sap:fixed': 'SAP (M2)', 'slot_sap:fixed': 'Slot-SAP (M3)', 'shr_diag:glob': 'shrink->diag (M5b)',
         'lw_Q:fixed': 'Ledoit-Wolf Q (M5d)', 'fgc_global:glob': 'FGC global rolling (M6r)',
         'ridge_pool:glob': 'ridge->pooled (M4b)', 'tw|global|cur:glob': 'two-way global',
         'tw|cluster|cur:glob': 'M12-U two-way cluster'}
VFREE = {'ew': 'EW (M0)', 'qin_static': 'Qin-static (M1)', 'mlpoly_hh': 'MLPoly-hh', 'mlpoly_slot': 'MLPoly-slot',
         'boa_hh': 'BOA-hh', 'boa_slot': 'BOA-slot'}
GROUPS = {'single-household regularisers': ['shrink->diag (M5b)', 'Ledoit-Wolf Q (M5d)', 'FGC global rolling (M6r)',
                                            'ridge->pooled (M4b)'],
          'unregularised rolling': ['Slot-SAP (M3)', 'SAP (M2)'],
          'static / naive': ['Qin-static (M1)', 'EW (M0)', 'best single (hindsight)'],
          'online aggregation': ['MLPoly-hh', 'MLPoly-slot', 'BOA-hh', 'BOA-slot']}
FIXED_PRIMARY = GROUPS['single-household regularisers'] + GROUPS['unregularised rolling']
VFREE_PRIMARY = GROUPS['static / naive'] + GROUPS['online aggregation']
POSTHOC_CONV = ['ridge_pool:glob', 'shr_diag:glob', 'lw_Q:fixed', 'fgc_global:glob']
# POST HOC (added after seeing the confirmatory results): the same AdaptV rule applied to each single-household
# regulariser, to separate the pooling effect from the adaptive-window effect
POSTHOC_ADAPT = tuple((f'AdaptV {b}', b) for b in ['shrink->diag (M5b)', 'Ledoit-Wolf Q (M5d)',
                                                  'FGC global rolling (M6r)', 'ridge->pooled (M4b)'])


def load_window(cfg, ds, w):
    root = os.path.join(cfg['out_dir'], f'{ds}_w{w}')
    c = np.load(os.path.join(cfg['cache_dir'], f'{ds}_w{w}.npz'), allow_pickle=True)
    meta = dict(tvar=c['tvar'].astype(float), tmad=c['tmad'].astype(float), N=len(c['tvar']))
    vf = np.load(os.path.join(root, 'vfree.npz'))
    M = {}

    def add(name, f, key, V=None):
        r = dict(test=f[f'{key}|sse_d'][:, JT].astype(float), test_ae=f[f'{key}|sae_d'][:, JT].astype(float),
                 all=f[f'{key}|sse_d'].astype(float), all_ae=f[f'{key}|sae_d'].astype(float), V=V)
        if f'{key}|wchg' in f.files:
            r['wchg'] = f[f'{key}|wchg']
        if f'{key}|W_test' in f.files:
            r['W'] = f[f'{key}|W_test']
        M[name] = r
    singles = [f'single{m}' for m in range(5)]
    for s in singles:
        add(s, vf, s)
    nm = {s: (M[s]['test'].sum(1) / meta['tvar']).mean() for s in singles}
    na = {s: (M[s]['test_ae'].sum(1) / meta['tmad']).mean() for s in singles}
    jb, jba = min(nm, key=nm.get), min(na, key=na.get)
    M['best single (hindsight)'] = dict(M[jb], best_mae=M[jba]['test_ae'], which=jb, which_mae=jba)
    M['best single (hindsight)']['wchg'] = np.zeros(meta['N'])
    for key, name in VFREE.items():
        add(name, vf, key)
    M['EW (M0)']['wchg'] = np.zeros(meta['N'])
    M['Qin-static (M1)']['wchg'] = np.zeros(meta['N'])
    M['M13-O AdaptV-SlotRA'] = dict(test=vf['orig_AdaptV|sse_t'].astype(float),
                                    test_ae=vf['orig_AdaptV|sae_t'].astype(float), wchg=vf['orig_AdaptV|wchg'],
                                    choice=vf['orig_AdaptV|choice'], V=None)
    for V in cfg['V_grid']:
        M[f'M12-O SlotRA-CV@V{V}'] = dict(test=vf[f'orig_SlotRA-CV_V{V}|sse_t'].astype(float),
                                          test_ae=vf[f'orig_SlotRA-CV_V{V}|sae_t'].astype(float), V=V)
        for key, name in FIXED.items():
            fam, rule = key.split(':')
            fp = os.path.join(root, f'V{V}', 'fam_' + fam.replace('|', '__') + '.npz')
            if os.path.exists(fp):
                add(f'{name}@V{V}', np.load(fp), rule, V)
    # AdaptV (per household, each test day the V with the smallest SSE over the previous 7 days)
    for name, base in (('AdaptV two-way global', 'two-way global'), ('AdaptV two-way cluster (M13-U)',
                                                                      'M12-U two-way cluster'),
                       ('AdaptV Slot-SAP', 'Slot-SAP (M3)')) + POSTHOC_ADAPT:
        opts = [f'{base}@V{V}' for V in cfg['V_grid']]
        if not all(o in M for o in opts):
            continue
        D = np.stack([M[o]['all'][:, JT.start - LB:] for o in opts])
        A = np.stack([M[o]['all_ae'][:, JT.start - LB:] for o in opts])
        N = meta['N']
        pick = np.stack([np.argmin(D[:, :, i:i + LB].sum(2), 0) for i in range(NT)], 1)      # (N, NT)
        n_i, t_i = np.arange(N)[:, None], np.arange(NT)[None]
        r = dict(test=D[pick, n_i, LB + t_i], test_ae=A[pick, n_i, LB + t_i], choice=pick, V=None)
        if all('W' in M[o] for o in opts):
            Wst = np.stack([M[o]['W'].astype(np.float32) for o in opts])                     # (nV, N, NT, S, M)
            Wa = Wst[pick, n_i, t_i]
            r['wchg'] = np.abs(np.diff(Wa, axis=1)).sum(3).mean((1, 2))
        M[name] = r
    return meta, M


def nmse(r, meta):
    return r['test'].sum(1) / (NT * DAY) / meta['tvar']


def nmae(r, meta, key='test_ae'):
    return r[key].sum(1) / (NT * DAY) / meta['tmad']


def day_agg(r, meta, ae=False):
    x = r['test_ae'] / meta['tmad'][:, None] if ae else r['test'] / meta['tvar'][:, None]
    return x.sum(0) / (NT * DAY) / meta['N']


def tune_loss(r, meta):
    return float((r['all'][:, :NV - TUNE0] / meta['tvar'][:, None]).sum() / meta['N'])


def comparisons(Vs):
    C = []
    for V in (7, 14):
        for b in FIXED_PRIMARY:
            C.append(('primary', str(V), f'{PRIMARY} vs {b}', PRIMARY, f'{b}@V{V}'))
    for b in VFREE_PRIMARY:
        C.append(('primary', '-', f'{PRIMARY} vs {b}', PRIMARY, b))
    for V in Vs:
        C.append(('secondary', str(V), 'M12-U two-way cluster vs two-way global', f'M12-U two-way cluster@V{V}',
                  f'two-way global@V{V}'))
        C.append(('secondary', str(V), 'two-way global vs Slot-SAP', f'two-way global@V{V}', f'Slot-SAP (M3)@V{V}'))
        C.append(('post hoc', str(V), 'two-way global vs best conventional (tuning-chosen; POST HOC)',
                  f'two-way global@V{V}', f'CONV@V{V}'))
        for b in ('shrink->diag (M5b)', 'Ledoit-Wolf Q (M5d)', 'FGC global rolling (M6r)', 'ridge->pooled (M4b)'):
            C.append(('post hoc', str(V), f'two-way global vs {b} (POST HOC)', f'two-way global@V{V}', f'{b}@V{V}'))
    C += [('secondary', '-', f'{PRIMARY} vs M13-O AdaptV-SlotRA', PRIMARY, 'M13-O AdaptV-SlotRA'),
          ('secondary', '-', 'AdaptV two-way cluster (M13-U) vs AdaptV two-way global', 'AdaptV two-way cluster (M13-U)',
           PRIMARY),
          ('secondary', '-', f'{PRIMARY} vs AdaptV Slot-SAP', PRIMARY, 'AdaptV Slot-SAP')]
    C += [('post hoc', '-', f'{PRIMARY} vs {n} (POST HOC)', PRIMARY, n) for n, _ in POSTHOC_ADAPT]
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/confirm.yaml')
    ap.add_argument('--tables', default='results/tables_confirm')
    ap.add_argument('--figures', default='results/figures')
    ap.add_argument('--figures-only', action='store_true', help='redraw figures from the saved tables')
    a = ap.parse_args()
    if a.figures_only:
        figures(pd.read_csv(os.path.join(a.tables, 'confirm_comparisons_pooled.csv')), None, a.figures)
        return
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.tables, exist_ok=True)
    Vs = cfg['V_grid']
    rng = np.random.default_rng(20261205)
    rows, cmp_rows, store, choices = [], [], {}, []
    wins = [(ds, w) for ds, sp in cfg['datasets'].items() for w in sp['windows']]
    done = []
    for ds, w in wins:
        if not os.path.exists(os.path.join(cfg['out_dir'], f'{ds}_w{w}', 'vfree.npz')):
            print('MISSING', ds, w, flush=True)
            continue
        meta, M = load_window(cfg, ds, w)
        done.append((ds, w))
        # POST HOC: tuning-chosen best conventional at each V (EWA not run)
        for V in Vs:
            tl = {k: tune_loss(M[f'{FIXED[k]}@V{V}'], meta) for k in POSTHOC_CONV if f'{FIXED[k]}@V{V}' in M}
            if tl:
                b = min(tl, key=tl.get)
                M[f'CONV@V{V}'] = M[f'{FIXED[b]}@V{V}']
                choices.append(dict(dataset=ds, window=w, V=V, chosen=FIXED[b], **{FIXED[k]: x for k, x in tl.items()}))
        best = M['best single (hindsight)']
        bm, ba = nmse(best, meta), nmae(best, meta, 'best_mae')
        for name, r in M.items():
            if name.startswith('single') or name.startswith('CONV'):
                continue
            x, y = nmse(r, meta), nmae(r, meta)
            V = r.get('V')
            rows.append(dict(dataset=ds, window=w, method=name.split('@V')[0], V=V if V else 0, N=meta['N'],
                             nmse=x.mean(), nmae=y.mean(), mse_ratio=x.mean() / bm.mean(),
                             mae_ratio=y.mean() / ba.mean(), turnover=float(np.mean(r['wchg'])) if 'wchg' in r else np.nan,
                             best_single=best['which'], best_single_mae=best['which_mae']))
        idx = block_idx(rng)
        for kind, V, lab, A, B in comparisons(Vs):
            if A not in M or B not in M:
                continue
            for metric in ('mse', 'mae'):
                ae = metric == 'mae'
                da = day_agg(M[A], meta, ae)
                Bm = dict(M[B], test_ae=M[B]['best_mae']) if (ae and 'best_mae' in M[B]) else M[B]
                db = day_agg(Bm, meta, ae)
                store.setdefault((kind, V, lab, metric), {})[(ds, w)] = (
                    np.log(da.sum() / db.sum()), np.log(da[idx].sum(1) / db[idx].sum(1)))
            st, p = dm_daily(M[A]['test'] / meta['tvar'][:, None], M[B]['test'] / meta['tvar'][:, None])
            rej = bh(p)
            cmp_rows.append(dict(kind=kind, dataset=ds, window=w, V=V, comparison=lab, A=A, B=B,
                                 ratio=np.exp(store[(kind, V, lab, 'mse')][(ds, w)][0]),
                                 mae_ratio=np.exp(store[(kind, V, lab, 'mae')][(ds, w)][0]),
                                 hh_win=(nmse(M[A], meta) < nmse(M[B], meta)).mean(),
                                 dm_better=(rej & (st < 0)).mean(), dm_worse=(rej & (st > 0)).mean()))
        print(ds, w, 'N =', meta['N'], 'methods', len(M), flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.tables, 'confirm_per_window.csv'), index=False)
    cpw = pd.DataFrame(cmp_rows)
    cpw.to_csv(os.path.join(a.tables, 'confirm_comparisons_per_window.csv'), index=False)
    pd.DataFrame(choices).to_csv(os.path.join(a.tables, 'confirm_posthoc_conv_choices.csv'), index=False)
    scopes = {'london': [x for x in done if x[0] == 'london'],
              'ausgrid (all 8 windows)': [x for x in done if x[0] == 'ausgrid'],
              'ausgrid (excl. w7)': [x for x in done if x[0] == 'ausgrid' and x[1] != 7]}
    # ---- main tables: geo-mean over windows of MSE / MAE ratio vs best single; mean turnover
    gm = lambda s: float(np.exp(np.log(s).mean()))
    mains = []
    for sc, ws in scopes.items():
        sub = per[per.apply(lambda r: (r.dataset, r.window) in ws, axis=1)]
        g = sub.groupby(['method', 'V']).agg(n_win=('window', 'nunique'), mse_ratio=('mse_ratio', gm),
                                            mae_ratio=('mae_ratio', gm), turnover=('turnover', 'mean'),
                                            N_mean=('N', 'mean')).reset_index()
        g.insert(0, 'scope', sc)
        mains.append(g)
    main = pd.concat(mains)
    main.to_csv(os.path.join(a.tables, 'confirm_main.csv'), index=False)
    # ---- pooled comparisons (geo-mean over windows; bootstrap drawn independently per window)
    pooled = []
    for (kind, V, lab, metric), dct in store.items():
        for sc, ws in scopes.items():
            if not ws or not all(x in dct for x in ws):
                continue
            pt = np.mean([dct[x][0] for x in ws]); bt = np.mean([dct[x][1] for x in ws], 0)
            sub = cpw[(cpw.comparison == lab) & (cpw.V == V) & (cpw.kind == kind) &
                      cpw.apply(lambda r: (r.dataset, r.window) in ws, axis=1)]
            pooled.append(dict(kind=kind, scope=sc, V=V, metric=metric, comparison=lab, n_win=len(ws),
                               ratio=np.exp(pt), lo=np.exp(np.quantile(bt, 0.025)), hi=np.exp(np.quantile(bt, 0.975)),
                               p_boot=min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean())),
                               hh_win=sub.hh_win.mean() if metric == 'mse' else np.nan,
                               dm_better=sub.dm_better.mean() if metric == 'mse' else np.nan,   # DM on daily nMSE only
                               dm_worse=sub.dm_worse.mean() if metric == 'mse' else np.nan))
    pdf = pd.DataFrame(pooled)
    pdf['relevant'] = (pdf.ratio <= THR) & (pdf.hi < 1)
    pdf['equiv_0.5pct'] = (pdf.lo >= 0.995) & (pdf.hi <= 1.005)
    pdf['p_holm'] = np.nan
    prim = (pdf.kind == 'primary') & (pdf.metric == 'mse')
    for _, g in pdf[prim].groupby(['scope', 'V']):
        o = g.p_boot.sort_values()
        pdf.loc[o.index, 'p_holm'] = np.minimum(1, np.maximum.accumulate((len(o) - np.arange(len(o))) * o.values))
    pdf = pdf.sort_values(['kind', 'metric', 'comparison', 'V', 'scope']).reset_index(drop=True)
    prim = (pdf.kind == 'primary') & (pdf.metric == 'mse')
    pdf.to_csv(os.path.join(a.tables, 'confirm_comparisons_pooled.csv'), index=False)
    # ---- verdicts (pre-registered): relevant in london AND ausgrid all AND ausgrid excl. w7, at V = 7 and 14
    P = pdf[prim]
    ver = []
    for lab, g in P.groupby('comparison'):
        cells = {(sc, V): bool(r.relevant) for sc, V, r in zip(g.scope, g.V, g.itertuples())}
        need = [(sc, V) for sc in scopes for V in (['7', '14'] if g.V.iloc[0] != '-' else ['-'])]
        ok = {k: cells.get(k, None) for k in need}
        b = lab.split(' vs ', 1)[1]
        grp = [k for k, v in GROUPS.items() if b in v][0]
        ver.append(dict(comparison=lab, group=grp, cells_relevant=sum(bool(v) for v in ok.values()),
                        cells_needed=len(need), missing=sum(v is None for v in ok.values()),
                        confirmed=all(v is True for v in ok.values())))
    vdf = pd.DataFrame(ver)
    gv = vdf.groupby('group').agg(n=('confirmed', 'size'), n_confirmed=('confirmed', 'sum'),
                                  confirmed=('confirmed', 'all')).reset_index()
    vdf.to_csv(os.path.join(a.tables, 'confirm_verdicts.csv'), index=False)
    gv.to_csv(os.path.join(a.tables, 'confirm_group_verdicts.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(vdf.to_string(index=False)); print(gv.to_string(index=False))
    figures(pdf, main, a.figures)
    print('tables ->', a.tables)


def figures(pdf, main, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    pdf = pdf.copy()
    pdf['V'] = pdf.V.astype(str)
    sel = (pdf.metric == 'mse') & ((pdf.kind == 'primary') | pdf.comparison.str.contains('vs AdaptV .* \\(POST HOC\\)'))
    P = pdf[sel].copy()
    P['label'] = P.apply(lambda r: r.comparison.split(' vs ', 1)[1].replace(' (POST HOC)', '  [post hoc]')
                         + ('' if r.V == '-' else f'  (V={r.V})'), axis=1)
    order = [b + f'  (V={V})' for V in ('7', '14') for b in FIXED_PRIMARY] + VFREE_PRIMARY + \
            [f'{n}  [post hoc]' for n, _ in POSTHOC_ADAPT]
    order = [o for o in order if o in set(P.label)]
    scopes = ['london', 'ausgrid (all 8 windows)', 'ausgrid (excl. w7)']
    cols = {'london': '#7a5195', 'ausgrid (all 8 windows)': '#2a6fdb', 'ausgrid (excl. w7)': '#d9822b'}
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(order) + 1.8))
    for j, sc in enumerate(scopes):
        s = P[P.scope == sc].set_index('label')
        s = s[s.index.isin(order)]
        y = np.array([order.index(l) for l in s.index]) + (j - 1) * 0.22
        ax.errorbar((1 - s.ratio.values) * 100, y, xerr=[(s.hi - s.ratio).values * 100, (s.ratio - s.lo).values * 100],
                    fmt='o', ms=4, lw=1.2, color=cols[sc], label=sc)
    ax.axvline(0, color='#888', lw=0.8)
    ax.axvline(0.5, color='#888', lw=0.8, ls='--')
    ax.text(0.5, -0.9, '0.5 % threshold', fontsize=7, color='#555', ha='left')
    nprim = len([o for o in order if 'post hoc' not in o])
    if nprim < len(order):
        ax.axhline(nprim - 0.5, color='#bbb', lw=0.8)
    ax.set_xscale('symlog', linthresh=2, linscale=1.5)
    ticks = [-0.5, 0, 0.5, 1, 2, 5, 10, 15]
    ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks])
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel('gain of AdaptV two-way global over comparator, % of test nMSE (95 % block-bootstrap CI)', fontsize=9)
    ax.grid(False)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(outdir, 'conf_fig1_primary_forest.png'), dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
