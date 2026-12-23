"""Summary of the exploratory two-layer check (docs/conformal/09_TWO_LAYER_RESULTS.md).
  python scripts/two_layer_summarize.py
-> results/two_layer/tables/*.csv, results/two_layer/figures/*.png"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from conformal.engine import JTEST, NDAYS
from conformal.two_layer import BASES
from scripts.moe_followup_summarize import block_idx

ROOT = 'results/two_layer'
OUT, FIG = f'{ROOT}/tables', f'{ROOT}/figures'
METHODS = [m for b in BASES for m in (b, b + '+B')]
AXES = ['yhat', 'd', 'temp', 'slot', 'off', 'hhload']
SCOPES = {'london': lambda ds, w: ds == 'london', 'ausgrid (all 8 windows)': lambda ds, w: ds == 'ausgrid',
          'ausgrid (excl. w7)': lambda ds, w: ds == 'ausgrid' and w != 7}
LEVELS = [0.8, 0.9, 0.95]
KT = JTEST.stop - JTEST.start
gm = lambda x: float(np.exp(np.mean(np.log(x))))


def load():
    D = {}
    for fp in sorted(glob.glob(f'{ROOT}/raw/*_W*.pkl')):
        ds, w, W = os.path.basename(fp)[:-4].split('_')
        D[(ds, int(w[1:]), int(W[1:]))] = pickle.load(open(fp, 'rb'))
    return D


def cell_rows(R, lev):
    al2 = (1 - lev) / 2
    hh = np.concatenate([r['hh_cover'] for r in R])
    tl = np.concatenate([np.abs(r['hh_below'] - al2) for r in R] + [np.abs(r['hh_above'] - al2) for r in R])
    row = dict(coverage=np.mean([r['d_cover'][JTEST].mean() for r in R]),
               width=gm([r['d_width'][JTEST].mean() for r in R]), wink=gm([r['d_wink'][JTEST].mean() for r in R]),
               hh_within5=np.mean([np.mean(np.abs(r['hh_cover'] - lev) <= 0.05 + 1e-12) for r in R]),
               hh_within2=np.mean([np.mean(np.abs(r['hh_cover'] - lev) <= 0.02 + 1e-12) for r in R]),
               hh_p10=np.mean([np.quantile(r['hh_cover'], 0.1) for r in R]),
               hh_sd=float(hh.std()),
               tail_dev_med=float(np.median(tl)), tail_dev_p90=float(np.quantile(tl, 0.9)),
               tail_dev_max=float(tl.max()), tail_within1=float(np.mean(tl <= 0.01 + 1e-12)))
    bins = {}
    for ax in AXES:
        if f'ax_{ax}_cover' not in R[0]:
            continue
        cv = np.mean([r[f'ax_{ax}_cover'] for r in R], 0)
        wd = np.mean([r[f'ax_{ax}_width'] for r in R], 0)
        bins[ax] = (cv, wd)
        row[f'{ax}_maxdev'] = float(np.abs(cv - lev).max())
        row[f'{ax}_meandev'] = float(np.abs(cv - lev).mean())
        if ax == 'yhat':
            row.update(cov_bottom_yhat=cv[0], width_bottom_yhat=wd[0], cov_top_yhat=cv[-1], width_top_yhat=wd[-1])
        if ax == 'd':
            row['cov_top_d'] = cv[-1]
    return row, bins


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    D = load()
    rng = np.random.default_rng(20261207)
    bidx = {k: block_idx(rng) for k in sorted({(k[0], k[1]) for k in D})}
    agg, axrows, boots, lbrows, t1rows, t3rows, crv = [], [], [], [], [], [], []
    for sc, f in SCOPES.items():
        for W in (7, 14):
            keys = sorted(k for k in D if f(k[0], k[1]) and k[2] == W)
            if not keys:
                continue
            for lev in LEVELS:
                al2 = (1 - lev) / 2
                for m in METHODS:
                    R = [D[k]['res'][(m, lev)] for k in keys]
                    row, bins = cell_rows(R, lev)
                    agg.append(dict(scope=sc, W=W, level=lev, method=m, n_win=len(keys), **row))
                    for ax, (cv, wd) in bins.items():
                        for b, (c_, w_) in enumerate(zip(cv, wd)):
                            axrows.append(dict(scope=sc, W=W, level=lev, method=m, axis=ax, bin=b + 1, coverage=c_,
                                               width=w_))
                # ---- Layer-B diagnostics per base
                for b in BASES:
                    G = [D[k]['lb']['diag'][(b, lev)] for k in keys]
                    etas = [g['eta'] for g in G]
                    row = dict(scope=sc, W=W, level=lev, base=b, eta_median=float(np.median(etas)),
                               eta_list=' '.join(f'{x:g}' for x in etas), eta0_share=float(np.mean(np.array(etas) == 0)),
                               corr_rel_halfwidth=np.mean([g['corr_rel_halfwidth'] for g in G]),
                               corr_su=np.mean([g['corr_abs_su'] for g in G]))
                    for t in ('lo', 'hi'):
                        cat = lambda key: np.concatenate([g[t][key] for g in G])
                        row[f'{t}_th_absmean_test_med'] = float(np.median(cat('th_absmean_test')))
                        row[f'{t}_th_absmean_test_p90'] = float(np.quantile(cat('th_absmean_test'), 0.9))
                        row[f'{t}_th_absmax_med'] = float(np.median(cat('th_absmax')))
                        row[f'{t}_dth_absmean_med'] = float(np.median(cat('dth_absmean')))
                        row[f'{t}_th_end_med'] = float(np.median(cat('th_end')))
                    lbrows.append(row)
                    # T1: per household and tail, realised deviation (days 8..55) vs the bound (theta_1 = 0)
                    for g, k in zip(G, keys):
                        eta = g['eta']
                        for t in ('lo', 'hi'):
                            bb = np.maximum(np.abs(g[t]['rmax']), np.abs(g[t]['rmin']))
                            dev = np.abs(g[t]['dev_all'])
                            r1 = dict(scope=sc, W=W, level=lev, base=b, window=k[1], tail=t, eta=eta,
                                      dev_all_med=float(np.median(dev)), dev_all_p90=float(np.quantile(dev, 0.9)),
                                      dev_all_max=float(dev.max()), dev_test_med=float(np.median(np.abs(g[t]['dev_test']))),
                                      b_med=float(np.median(bb)))
                            if eta > 0:
                                bound = (bb + eta * (1 - al2)) / (eta * NDAYS)
                                r1.update(bound_med=float(np.median(bound)), bound_min=float(bound.min()),
                                          share_dev_le_bound=float(np.mean(dev <= bound + 1e-9)),
                                          share_bound_lt_0p05=float(np.mean(bound < 0.05)),
                                          identity_err=g[t]['t1_identity_err'],
                                          identity_err_test=g[t]['t1_identity_err_test'],
                                          days_for_bound_0p01_med=float(np.median((bb + eta * (1 - al2)) / (eta * 0.01))))
                            t1rows.append(r1)
                    # T3: per-bin |coverage change| vs flip rate
                    for ax in ('yhat', 'd', 'hhload'):
                        fl = np.mean([g[f'flip_{ax}'] for g in G], 0)
                        dc = np.mean([g[f'dcov_{ax}'] for g in G], 0)
                        allok = all(np.all(np.abs(g[f'dcov_{ax}']) <= g[f'flip_{ax}'] + 1e-12) for g in G)
                        t3rows.append(dict(scope=sc, W=W, level=lev, base=b, axis=ax, flip_max=float(fl.max()),
                                           flip_mean=float(fl.mean()), dcov_maxabs=float(np.abs(dc).max()),
                                           dcov_top=float(dc[-1]), dcov_bottom=float(dc[0]), bound_holds_all=allok))
                # ---- fixed-eta curves (test days; sensitivity, not used for selection)
                C = pd.DataFrame([dict(window=k[1], **c) for k in keys for c in D[k]['lb']['curves'] if c['level'] == lev])
                for (m, eta), g in C.groupby(['method', 'eta']):
                    crv.append(dict(scope=sc, W=W, level=lev, base=m, eta=eta, test_cover=g.test_cover.mean(),
                                    test_wink=gm(g.test_wink), test_width=gm(g.test_width), test_hh5=g.test_hh5.mean(),
                                    test_hh2=g.test_hh2.mean(), val_wink=gm(g.val_wink), val_cover=g.val_cover.mean()))
                # ---- bootstrap of interval-score and width ratios
                pairs = [('M4-sd+B', m) for m in METHODS if m != 'M4-sd+B'] + [(b + '+B', b) for b in BASES if b != 'M4-sd'] + \
                        [('M4-sd', m) for m in BASES if m != 'M4-sd']
                for A, Bm in pairs:
                    for metric, key in (('wink', 'd_wink'), ('width', 'd_width')):
                        pt, bt = [], []
                        for k in keys:
                            da, db = D[k]['res'][(A, lev)][key][JTEST], D[k]['res'][(Bm, lev)][key][JTEST]
                            ii = bidx[(k[0], k[1])]
                            pt.append(np.log(da.sum() / db.sum())); bt.append(np.log(da[ii].sum(1) / db[ii].sum(1)))
                        bt = np.mean(bt, 0)
                        boots.append(dict(scope=sc, W=W, level=lev, A=A, B=Bm, metric=metric, ratio=np.exp(np.mean(pt)),
                                          lo=np.exp(np.quantile(bt, 0.025)), hi=np.exp(np.quantile(bt, 0.975))))
    agg, axd, bo = pd.DataFrame(agg), pd.DataFrame(axrows), pd.DataFrame(boots)
    lb, t1, t3, cv = pd.DataFrame(lbrows), pd.DataFrame(t1rows), pd.DataFrame(t3rows), pd.DataFrame(crv)
    for nm, df in (('summary', agg), ('conditional_bins', axd), ('bootstrap', bo), ('layer_b', lb), ('t1', t1),
                   ('t3', t3), ('eta_curves', cv)):
        df.to_csv(f'{OUT}/{nm}.csv', index=False)
    # ---- verdict inputs (90 %)
    ver = []
    for (sc, W), g in agg[agg.level == 0.9].groupby(['scope', 'W']):
        g = g.set_index('method')
        compB = [b + '+B' for b in BASES if b != 'M4-sd']
        bestB = g.loc[compB, 'wink'].idxmin()
        b = bo[(bo.scope == sc) & (bo.W == W) & (bo.level == 0.9) & (bo.A == 'M4-sd+B') & (bo.metric == 'wink')].set_index('B')
        ver.append(dict(scope=sc, W=W, top_yhat=g.loc['M4-sd+B', 'cov_top_yhat'],
                        a_top=bool(abs(g.loc['M4-sd+B', 'cov_top_yhat'] - 0.9) <= 0.02),
                        hh5_two_layer=g.loc['M4-sd+B', 'hh_within5'], hh5_M4sd=g.loc['M4-sd', 'hh_within5'],
                        hh5_C2=g.loc['C2', 'hh_within5'], hh5_best_compB=g.loc[compB, 'hh_within5'].max(),
                        hh5_best_compB_name=g.loc[compB, 'hh_within5'].idxmax(),
                        hh2_two_layer=g.loc['M4-sd+B', 'hh_within2'], hh2_M4sd=g.loc['M4-sd', 'hh_within2'],
                        hh2_C2=g.loc['C2', 'hh_within2'],
                        wink_vs_M4sd=b.loc['M4-sd', 'ratio'], wink_vs_M4sd_lo=b.loc['M4-sd', 'lo'], wink_vs_M4sd_hi=b.loc['M4-sd', 'hi'],
                        best_compB=bestB, wink_vs_bestB=b.loc[bestB, 'ratio'], wink_vs_bestB_lo=b.loc[bestB, 'lo'],
                        wink_vs_bestB_hi=b.loc[bestB, 'hi']))
    vd = pd.DataFrame(ver); vd.to_csv(f'{OUT}/verdict.csv', index=False)
    # ---- selections
    fr = []
    for (ds, w, W), d in sorted(D.items()):
        row = dict(dataset=ds, window=w, W=W)
        for key, s in d['info'].items():
            if key.startswith('sel_'):
                row[key[4:] + '_cfg'] = str(s['cfg']); row[key[4:] + '_ok'] = s['ok']
                if 'fallback' in s:
                    row[key[4:] + '_fallback'] = s['fallback']
        fr.append(row)
    pd.DataFrame(fr).to_csv(f'{OUT}/selections.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    cols = ['scope', 'W', 'method', 'coverage', 'cov_bottom_yhat', 'cov_top_yhat', 'cov_top_d', 'hh_within5',
            'hh_within2', 'hh_p10', 'tail_dev_med', 'tail_dev_p90', 'width', 'wink']
    print(agg[agg.level == 0.9][cols].round(4).to_string(index=False))
    print(vd.round(4).to_string(index=False))
    figures(D, cv)


PAL = {'M4-sd': '#00b894', 'C2': '#257de0', 'B1': '#f47230', 'B4': '#6a4ce2', 'CC': '#ee7fac'}


def figures(D, cv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': '#191919', 'axes.labelcolor': '#444444'})

    def style(ax):
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    # fig 1: ECDF of household test coverage, base (dashed) vs +B (solid), 90 %, W = 14
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds in zip(axes, ('london', 'ausgrid')):
        ax.axvspan(85, 95, color='#888888', alpha=0.08, lw=0); ax.axvline(90, color='#888888', lw=0.8)
        for m, col in PAL.items():
            for suf, ls in (('', '--'), ('+B', '-')):
                hh = np.concatenate([D[k]['res'][(m + suf, 0.9)]['hh_cover'] for k in D if k[0] == ds and k[2] == 14])
                x = np.sort(hh) * 100
                ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls,
                        lw=2.2 if m in ('M4-sd', 'C2') else 1.1, label=m + suf)
        ax.set_xlim(70, 100); ax.set_xlabel('household test coverage (%)')
        ax.set_title('London (8 windows)' if ds == 'london' else 'Ausgrid (8 windows)', fontsize=10)
        style(ax)
    axes[0].set_ylabel('share of household-windows (ECDF)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8)
    fig.suptitle('Household coverage, base (dashed) vs base + Layer B (solid); nominal 90 %, W = 14; band ±5 pp. '
                 'EXPLORATORY', fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f'{FIG}/fig1_household_coverage_ecdf.png', dpi=160); plt.close(fig)
    # fig 2: fixed-eta curves: household share within ±5 pp and interval score vs eta (test days, sensitivity)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for j, sc in enumerate(('london', 'ausgrid (all 8 windows)')):
        c = cv[(cv.scope == sc) & (cv.W == 14) & (cv.level == 0.9)]
        for m, col in PAL.items():
            r = c[c.base == m].sort_values('eta')
            x = np.where(r.eta == 0, 0.02, r.eta)
            axes[0, j].plot(x, r.test_hh5 * 100, marker='o', ms=3, color=col, lw=2 if m in ('M4-sd', 'C2') else 1.1, label=m)
            axes[1, j].plot(x, r.test_wink / r.test_wink.iloc[0], marker='o', ms=3, color=col,
                            lw=2 if m in ('M4-sd', 'C2') else 1.1)
        axes[0, j].set_title('London (8 windows)' if sc == 'london' else 'Ausgrid (8 windows)', fontsize=10)
        axes[1, j].axhline(1, color='#888888', lw=0.8)
        for i in range(2):
            axes[i, j].set_xscale('log'); style(axes[i, j])
        axes[1, j].set_xlabel('Layer-B step size η (0 plotted at 0.02)')
    axes[0, 0].set_ylabel('households within ±5 pp (%)'); axes[1, 0].set_ylabel('interval score / (η = 0)')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8)
    fig.suptitle('Fixed-η sensitivity on test days (not used for selection); 90 %, W = 14. EXPLORATORY', fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f'{FIG}/fig2_eta_sensitivity.png', dpi=160); plt.close(fig)
    # fig 3: theta paths, M4-sd + B, 90 %, W = 14, one window per dataset: median and 10-90 % band of theta
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, ds in zip(axes, ('london', 'ausgrid')):
        k = (ds, 3, 14)
        if k not in D or ('M4-sd', 0.9) not in D[k]['lb']['thetas']:
            continue
        th = D[k]['lb']['thetas'][('M4-sd', 0.9)]
        days = np.arange(8, 8 + th.shape[0])
        for t, col, nm in ((0, '#257de0', 'lower tail'), (1, '#f47230', 'upper tail')):
            q = np.quantile(th[:, t], [0.1, 0.5, 0.9], axis=1)
            ax.fill_between(days, q[0], q[2], color=col, alpha=0.15, lw=0)
            ax.plot(days, q[1], color=col, lw=1.8, label=f'{nm}: median, 10–90 % band')
        ax.axvline(28, color='#888888', lw=0.8, ls=':'); ax.axhline(0, color='#888888', lw=0.6)
        ax.set_xlabel('day (test from 28)'); ax.set_title(f'{ds.capitalize()} w3, η = {D[k]["lb"]["diag"][("M4-sd", 0.9)]["eta"]:g}',
                                                         fontsize=10)
        style(ax)
    axes[0].set_ylabel('θ (units of household scale s)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=8)
    fig.suptitle('Layer-B correction θ across households over time (M4-sd + B, 90 %, W = 14). EXPLORATORY', fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f'{FIG}/fig3_theta_paths.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
