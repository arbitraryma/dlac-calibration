"""Conformal pilot 02 summary (docs/conformal/02_PILOT2_PLAN.md §5-6) -> results/conformal2/tables/*, figures.

  python scripts/conformal2_summarize.py
"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from conformal.engine import JTEST

OUT = 'results/conformal2/tables'
FIG = 'results/conformal2/figures'
B_BOOT, BLOCK, NT = 2000, 7, 28
NEW = ['C6', 'C7', 'C7-own', 'C8']
METHODS = ['C0', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C7-own', 'C8']
PAIRS = [(m, 'C2') for m in METHODS if m != 'C2'] + [('C5', 'C0'), ('C7', 'C6'), ('C7-own', 'C7'), ('C8', 'C4')]
SCOPES = {'london': lambda ds, w: ds == 'london', 'ausgrid (all 8 windows)': lambda ds, w: ds == 'ausgrid',
          'ausgrid (excl. w7)': lambda ds, w: ds == 'ausgrid' and w != 7}
TITLES = {'london': 'London (8 windows)', 'ausgrid (all 8 windows)': 'Ausgrid (all 8 windows)',
          'ausgrid (excl. w7)': 'Ausgrid (excl. w7)'}


def block_idx(rng, n=NT, L=BLOCK, B=B_BOOT):
    starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    return (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def load():
    R, SEL = {}, {}
    for fp in sorted(glob.glob('results/conformal2/raw/*.pkl')):
        ds, w, pf, W = os.path.basename(fp)[:-4].split('_')
        d = pickle.load(open(fp, 'rb'))
        w, W = int(w[1:]), int(W[1:])
        for (typ, lev, m), r in d['res'].items():
            R[(ds, w, pf, W, typ, lev, m)] = r
        for (m, lev), s in d['sel'].items():
            SEL[(ds, w, pf, W, lev, m)] = s
    return R, SEL


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    R, SEL = load()
    rows = []
    for (ds, w, pf, W, typ, lev, m), r in R.items():
        hc = r['hh_cover']
        rows.append(dict(dataset=ds, window=w, pf=pf, W=W, type=typ, level=lev, method=m,
                         coverage=r['d_cover'][JTEST].mean(), hh_mean=hc.mean(),
                         hh_within2=np.mean(np.abs(hc - lev) <= 0.02 + 1e-12),
                         hh_within5=np.mean(np.abs(hc - lev) <= 0.05 + 1e-12), hh_p10=np.quantile(hc, 0.10),
                         width=r['d_width'][JTEST].mean(), wink=r['d_wink'][JTEST].mean(),
                         pin_lo=r['d_pinlo'][JTEST].mean(), pin_hi=r['d_pinhi'][JTEST].mean(),
                         tune_wink=r.get('tune_wink', np.nan), fallback=r.get('fallback', np.nan),
                         ess_p5=r['ess_pct'][0] if 'ess_pct' in r else np.nan,
                         ess_p50=r['ess_pct'][1] if 'ess_pct' in r else np.nan,
                         ess_p95=r['ess_pct'][2] if 'ess_pct' in r else np.nan,
                         **{f'slot{s}_cov': x for s, x in enumerate(r['slot_cover'])},
                         **{f'dec{q + 1}_cov': x for q, x in enumerate(r['dec_cover'])}))
    per = pd.DataFrame(rows)
    per.to_csv(f'{OUT}/per_window.csv', index=False)
    # ---- selections
    srows = []
    for (ds, w, pf, W, lev, m), s in SEL.items():
        srows.append(dict(dataset=ds, window=w, pf=pf, W=W, level=lev, method=m, cfg=str(s['cfg']),
                          coverage_ok=s['coverage_ok']))
    pd.DataFrame(srows).to_csv(f'{OUT}/selections.csv', index=False)
    # ---- scope aggregates (geo-mean of score / width; arithmetic means of coverage measures over windows)
    gm = lambda x: float(np.exp(np.log(x).mean()))
    agg = []
    for sc, f in SCOPES.items():
        sub = per[per.apply(lambda r: f(r.dataset, r.window), axis=1)]
        g = sub.groupby(['pf', 'W', 'type', 'level', 'method']).agg(
            n_win=('window', 'nunique'), coverage=('coverage', 'mean'), hh_mean=('hh_mean', 'mean'),
            hh_within2=('hh_within2', 'mean'), hh_within5=('hh_within5', 'mean'), hh_p10=('hh_p10', 'mean'),
            width=('width', gm), wink=('wink', gm), pin_lo=('pin_lo', 'mean'), pin_hi=('pin_hi', 'mean'),
            fallback=('fallback', 'mean'), ess_p5=('ess_p5', 'median'), ess_p50=('ess_p50', 'median'),
            ess_p95=('ess_p95', 'median'),
            **{f'slot{s}_cov': (f'slot{s}_cov', 'mean') for s in range(8)},
            **{f'dec{q}_cov': (f'dec{q}_cov', 'mean') for q in range(1, 11)}).reset_index()
        g.insert(0, 'scope', sc)
        dc = g[[f'dec{q}_cov' for q in range(1, 11)]].values
        g['worst_dec_dev'] = np.abs(dc - g.level.values[:, None]).max(1)
        c2 = g[g.method == 'C2'].set_index(['pf', 'W', 'type', 'level'])
        g['wink_vs_C2'] = g.apply(lambda r: r.wink / c2.loc[(r.pf, r.W, r.type, r.level), 'wink'], axis=1)
        g['width_vs_C2'] = g.apply(lambda r: r.width / c2.loc[(r.pf, r.W, r.type, r.level), 'width'], axis=1)
        agg.append(g)
    agg = pd.concat(agg)
    agg.to_csv(f'{OUT}/scope_summary.csv', index=False)
    # ---- paired moving-block bootstrap over test dates (block 7, 2,000 draws), geo-mean over windows
    rng = np.random.default_rng(20261206)
    idx = {dw: block_idx(rng) for dw in sorted({(k[0], k[1]) for k in R})}
    cells = sorted({(k[2], k[3], k[4], k[5]) for k in R})
    boots = []
    for (pf, W, typ, lev) in cells:
        for A, Bm in PAIRS:
            for sc, f in SCOPES.items():
                wins = sorted({(k[0], k[1]) for k in R if k[2:] == (pf, W, typ, lev, A) and f(k[0], k[1])})
                if A not in {k[6] for k in R} or Bm not in {k[6] for k in R}:
                    continue
                if not wins or not all((ds, w, pf, W, typ, lev, Bm) in R for ds, w in wins):
                    continue
                for metric, key in (('wink', 'd_wink'), ('width', 'd_width')):
                    pt, bt = [], []
                    for ds, w in wins:
                        da = R[(ds, w, pf, W, typ, lev, A)][key][JTEST]
                        db = R[(ds, w, pf, W, typ, lev, Bm)][key][JTEST]
                        ii = idx[(ds, w)]
                        pt.append(np.log(da.sum() / db.sum())); bt.append(np.log(da[ii].sum(1) / db[ii].sum(1)))
                    bt = np.mean(bt, 0)
                    boots.append(dict(scope=sc, pf=pf, W=W, type=typ, level=lev, A=A, B=Bm, metric=metric,
                                      n_win=len(wins), ratio=np.exp(np.mean(pt)), lo=np.exp(np.quantile(bt, 0.025)),
                                      hi=np.exp(np.quantile(bt, 0.975))))
    bo = pd.DataFrame(boots)
    bo.to_csv(f'{OUT}/bootstrap_ratios.csv', index=False)
    # ---- go / no-go (§6), evaluated for every (pf, W, level); primary = pf1 / asym / 0.9 / W in {7, 14}
    ver = []
    for (sc, pf, W, typ, lev), g in agg.groupby(['scope', 'pf', 'W', 'type', 'level']):
        g = g.set_index('method')
        v = g.loc[[m for m in NEW if m in g.index], 'wink'].idxmin()
        b = bo[(bo.scope == sc) & (bo.pf == pf) & (bo.W == W) & (bo.type == typ) & (bo.level == lev) &
               (bo.A == v) & (bo.B == 'C2') & (bo.metric == 'wink')].iloc[0]
        c1 = bool(b.ratio <= 0.95 and b.hi < 1)
        c2 = bool(g.loc[v, 'hh_within5'] >= g.loc['C2', 'hh_within5'] - 1e-12)
        c3 = bool(g.loc[v, 'worst_dec_dev'] < g.loc['C2', 'worst_dec_dev'])
        ver.append(dict(scope=sc, pf=pf, W=W, type=typ, level=lev, best_new=v, score_ratio_vs_C2=b.ratio,
                        ci_lo=b.lo, ci_hi=b.hi, cond1=c1, share5_v=g.loc[v, 'hh_within5'],
                        share5_C2=g.loc['C2', 'hh_within5'], cond2=c2, worst_dec_v=g.loc[v, 'worst_dec_dev'],
                        worst_dec_C2=g.loc['C2', 'worst_dec_dev'], cond3=c3, coverage_v=g.loc[v, 'coverage'],
                        **{'pass': c1 and c2 and c3}))
    vd = pd.DataFrame(ver)
    vd.to_csv(f'{OUT}/go_nogo_all.csv', index=False)
    prim = vd[(vd.pf == 'pf1') & (vd.type == 'asym') & (vd.level == 0.9) & vd.W.isin([7, 14])]
    prim.to_csv(f'{OUT}/go_nogo_primary.csv', index=False)
    go = bool(len(prim) == 6 and prim['pass'].all())
    open(f'{OUT}/verdict.txt', 'w').write(f'GO={go}; cells passing {int(prim["pass"].sum())}/{len(prim)}\n')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(prim.round(4).to_string(index=False))
    print(open(f'{OUT}/verdict.txt').read())
    figures(agg)


# reference categorical palette (dataviz skill), fixed order; C3 is tables-only
PAL = {'C0': '#257de0', 'C2': '#f47230', 'C4': '#00b894', 'C5': '#f2a600', 'C6': '#ee7fac', 'C7': '#008a17',
       'C7-own': '#6a4ce2', 'C8': '#ec4647'}


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#999999')
    ax.tick_params(colors='#666666', labelsize=8)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)


def figures(agg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': '#191919', 'axes.labelcolor': '#444444'})
    for W in (7, 14):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
        for ax, sc in zip(axes, SCOPES):
            a = agg[(agg.scope == sc) & (agg.pf == 'pf1') & (agg.type == 'asym') & (agg.level == 0.9) & (agg.W == W)]
            ax.axhspan(85, 95, color='#888888', alpha=0.07, lw=0)
            ax.axhline(90, color='#888888', lw=0.8)
            for m, col in PAL.items():
                r = a[a.method == m]
                if len(r):
                    y = r[[f'dec{q}_cov' for q in range(1, 11)]].values[0] * 100
                    ax.plot(range(1, 11), y, marker='o', ms=4, lw=2 if m in ('C2', 'C7') else 1.2, color=col,
                            label=m, ls='--' if m in ('C0', 'C4', 'C5') else '-')
            ax.set_xticks(range(1, 11)); ax.set_xlabel('decile of point forecast ŷ (1 = lowest load)')
            ax.set_title(TITLES[sc], fontsize=10); _style(ax)
        axes[0].set_ylabel('test-day coverage (%)')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=8, frameon=False, fontsize=8)
        fig.suptitle(f'Coverage by forecast-level decile, nominal 90 %, W = {W}, PF1 (band: ±5 pp; dashed = '
                     'household-only / mixing references)', fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(f'{FIG}/fig1_coverage_by_decile_W{W}.png', dpi=160); plt.close(fig)
    Ws = [7, 14, 28, 0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, sc in zip(axes, SCOPES):
        a = agg[(agg.scope == sc) & (agg.pf == 'pf1') & (agg.type == 'asym') & (agg.level == 0.9)]
        for m, col in PAL.items():
            s = a[a.method == m].set_index('W').reindex(Ws)
            if s.wink.notna().any():
                ax.plot(range(4), s.wink.values, marker='o', ms=4, lw=2 if m in ('C2', 'C7') else 1.2, color=col,
                        label=m, ls='--' if m in ('C0', 'C4', 'C5') else '-')
        ax.set_xticks(range(4)); ax.set_xticklabels(['7', '14', '28', 'exp.'])
        ax.set_xlabel('calibration window W (days)'); ax.set_title(TITLES[sc], fontsize=10); _style(ax)
    axes[0].set_ylabel('mean interval score (test days)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=8, frameon=False, fontsize=8)
    fig.suptitle('Interval (Winkler) score vs calibration window, nominal 90 %, PF1 (geo-mean over windows)',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f'{FIG}/fig2_interval_score_vs_W.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
