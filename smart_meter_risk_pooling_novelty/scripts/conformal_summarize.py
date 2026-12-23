"""Conformal pilot summary (docs/conformal/00_PILOT_PLAN.md §5–6) -> results/conformal/tables/*.csv, figures.

  python scripts/conformal_summarize.py
"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from conformal.engine import JTEST

OUT = 'results/conformal/tables'
FIG = 'results/conformal/figures'
B_BOOT, BLOCK, NT = 2000, 7, 28
ALTS = ['C0', 'C1', 'C2', 'C2-raw', 'C3']
SCOPES = {'london': lambda ds, w: ds == 'london', 'ausgrid (all 8 windows)': lambda ds, w: ds == 'ausgrid',
          'ausgrid (excl. w7)': lambda ds, w: ds == 'ausgrid' and w != 7}
TITLES = {'london': 'London (8 windows)', 'ausgrid (all 8 windows)': 'Ausgrid (all 8 windows)',
          'ausgrid (excl. w7)': 'Ausgrid (excl. w7)'}
WLAB = {7: '7', 14: '14', 28: '28', 0: 'expanding'}


def block_idx(rng, n=NT, L=BLOCK, B=B_BOOT):
    starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    return (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def load():
    R = {}
    for fp in sorted(glob.glob('results/conformal/raw/*.pkl')):
        base = os.path.basename(fp)[:-4].replace('_cdf', '')
        ds, w, pf, W = base.split('_')
        d = pickle.load(open(fp, 'rb'))
        for (typ, lev, m), r in d['res'].items():
            R[(ds, int(w[1:]), pf, int(W[1:]), typ, lev, m)] = r
    return R


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    R = load()
    rows = []
    for (ds, w, pf, W, typ, lev, m), r in R.items():
        hc = r['hh_cover']
        rows.append(dict(dataset=ds, window=w, pf=pf, W=W, type=typ, level=lev, method=m,
                         coverage=r['d_cover'][JTEST].mean(), hh_mean=hc.mean(),
                         hh_within2=np.mean(np.abs(hc - lev) <= 0.02 + 1e-12),
                         hh_within5=np.mean(np.abs(hc - lev) <= 0.05 + 1e-12), hh_p10=np.quantile(hc, 0.10),
                         width=r['d_width'][JTEST].mean(), wink=r['d_wink'][JTEST].mean(),
                         pin_lo=r['d_pinlo'][JTEST].mean(), pin_hi=r['d_pinhi'][JTEST].mean(),
                         below=r['d_below'][JTEST].mean(), above=r['d_above'][JTEST].mean(),
                         tune_wink=r.get('tune_wink', np.nan),
                         **{f'slot{s}_cov': x for s, x in enumerate(r['slot_cover'])}))
    per = pd.DataFrame(rows)
    per.to_csv(f'{OUT}/per_window.csv', index=False)
    # ---- scope aggregates: geo-mean of interval score / width; arithmetic mean of coverage measures
    gm = lambda x: float(np.exp(np.log(x).mean()))
    agg = []
    for sc, f in SCOPES.items():
        sub = per[per.apply(lambda r: f(r.dataset, r.window), axis=1)]
        g = sub.groupby(['pf', 'W', 'type', 'level', 'method']).agg(
            n_win=('window', 'nunique'), coverage=('coverage', 'mean'), hh_mean=('hh_mean', 'mean'),
            hh_within2=('hh_within2', 'mean'), hh_within5=('hh_within5', 'mean'), hh_p10=('hh_p10', 'mean'),
            width=('width', gm), wink=('wink', gm), pin_lo=('pin_lo', 'mean'), pin_hi=('pin_hi', 'mean'),
            **{f'slot{s}_cov': (f'slot{s}_cov', 'mean') for s in range(8)}).reset_index()
        g.insert(0, 'scope', sc)
        c0 = g[g.method == 'C0'].set_index(['pf', 'W', 'type', 'level'])
        g['wink_vs_C0'] = g.apply(lambda r: r.wink / c0.loc[(r.pf, r.W, r.type, r.level), 'wink'], axis=1)
        g['width_vs_C0'] = g.apply(lambda r: r.width / c0.loc[(r.pf, r.W, r.type, r.level), 'width'], axis=1)
        agg.append(g)
    agg = pd.concat(agg)
    agg.to_csv(f'{OUT}/scope_summary.csv', index=False)
    # ---- paired moving-block bootstrap: C4-type variants vs every other method (same pf, W, type, level)
    rng = np.random.default_rng(20261206)
    idx = {}
    for ds, w in sorted({(k[0], k[1]) for k in R}):
        idx[(ds, w)] = block_idx(rng)
    cells = {}
    for (ds, w, pf, W, typ, lev, m) in R:
        cells.setdefault((pf, W, typ, lev), set()).add(m)
    boots = []
    for (pf, W, typ, lev), ms in cells.items():
        for A in [x for x in ('C4', 'C4+ACI') if x in ms]:
            for Bm in sorted(ms - {A}):
                for sc, f in SCOPES.items():
                    wins = sorted({(k[0], k[1]) for k in R if k[2:] == (pf, W, typ, lev, A) and f(k[0], k[1])})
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
    # ---- go / no-go rule (§6), evaluated for every (pf, type, level, W); primary = pf1 / asym / 0.9 / W in {7, 14}
    ver = []
    for (sc, pf, W, typ, lev), g in agg.groupby(['scope', 'pf', 'W', 'type', 'level']):
        g = g.set_index('method')
        alts = [a for a in ALTS if a in g.index]
        best_s = g.loc[alts, 'wink'].idxmin()
        okw = [a for a in alts if abs(g.loc[a, 'coverage'] - lev) <= 0.01]
        best_w = g.loc[okw, 'width'].idxmin() if okw else None
        share_best = g.loc[alts, 'hh_within5'].max()
        res = dict(scope=sc, pf=pf, W=W, type=typ, level=lev, best_alt_score=best_s, best_alt_width=best_w,
                   best_alt_share5=share_best)
        passed = []
        for v in [x for x in ('C4', 'C4+ACI') if x in g.index]:
            b = bo[(bo.scope == sc) & (bo.pf == pf) & (bo.W == W) & (bo.type == typ) & (bo.level == lev) & (bo.A == v)]
            rs = b[(b.B == best_s) & (b.metric == 'wink')].iloc[0]
            c1a = bool(rs.ratio <= 0.95 and rs.hi < 1)
            if best_w is not None:
                rw = b[(b.B == best_w) & (b.metric == 'width')].iloc[0]
                c1b = bool(rw.ratio <= 0.95 and abs(g.loc[v, 'coverage'] - lev) <= 0.01)
                res[f'{v}_width_ratio'] = rw.ratio
            else:
                c1b = False
            c2 = bool(g.loc[v, 'hh_within5'] >= share_best - 1e-12)
            res.update({f'{v}_score_ratio': rs.ratio, f'{v}_score_hi': rs.hi, f'{v}_cond1a': c1a, f'{v}_cond1b': c1b,
                        f'{v}_share5': g.loc[v, 'hh_within5'], f'{v}_cond2': c2, f'{v}_pass': (c1a or c1b) and c2})
            if (c1a or c1b) and c2:
                passed.append(v)
        res['pass'] = bool(passed)
        # does C2 alone capture the gain? share of C4v's interval-score gain over C0 achieved by C2
        cand = passed or [min([x for x in ('C4', 'C4+ACI') if x in g.index], key=lambda x: g.loc[x, 'wink'])]
        v = cand[0]
        den = g.loc['C0', 'wink'] - g.loc[v, 'wink']
        res['C4v'] = v
        res['C2_share_of_gain'] = (g.loc['C0', 'wink'] - g.loc['C2', 'wink']) / den if abs(den) > 1e-12 else np.nan
        ver.append(res)
    vd = pd.DataFrame(ver)
    vd.to_csv(f'{OUT}/go_nogo_all.csv', index=False)
    prim = vd[(vd.pf == 'pf1') & (vd.type == 'asym') & (vd.level == 0.9) & vd.W.isin([7, 14])]
    prim.to_csv(f'{OUT}/go_nogo_primary.csv', index=False)
    go = bool(len(prim) == 6 and prim['pass'].all())
    c2most = int((prim.C2_share_of_gain >= 0.8).sum())
    open(f'{OUT}/verdict.txt', 'w').write(f'GO={go}; cells passing {int(prim["pass"].sum())}/{len(prim)}; '
                                          f'C2 captures >= 80 % of the gain in {c2most}/{len(prim)} cells\n')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(prim.round(4).to_string(index=False))
    print(open(f'{OUT}/verdict.txt').read())
    figures(R, agg)


def figures(R, agg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meths = ['C0', 'C1', 'C2', 'C2-raw', 'C3', 'C4', 'C4-cdf', 'C0+ACI', 'C2+ACI', 'C4+ACI', 'G']
    # (1) household coverage distribution, W = 7, 90 %, PF1, asymmetric; all households of all windows
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds, title in zip(axes, ('london', 'ausgrid'), ('London (8 windows)', 'Ausgrid (8 windows)')):
        data, labs = [], []
        for m in meths:
            hc = [R[k]['hh_cover'] for k in R if k[0] == ds and k[2:] == ('pf1', 7, 'asym', 0.9, m)]
            if hc:
                data.append(np.concatenate(hc) * 100); labs.append(m)
        ax.boxplot(data, whis=(5, 95), showfliers=False, widths=0.6, medianprops=dict(color='#2a6fdb'))
        ax.axhline(90, color='#888', lw=0.8); ax.axhspan(85, 95, color='#888', alpha=0.08, lw=0)
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(False)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('household coverage on test days (%)')
    fig.suptitle('Household-level coverage, nominal 90 %, W = 7, PF1 (box: quartiles; whiskers: 5th–95th pct; band: ±5 pp)',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{FIG}/fig1_household_coverage_W7.png', dpi=160); plt.close(fig)
    # (2) interval score vs W per method
    Ws = [7, 14, 28, 0]
    cols = dict(zip(meths, ['#555555', '#9e9e9e', '#2a6fdb', '#8fb3ef', '#7a5195', '#d9822b', '#f2b880', '#2e9e6b',
                            '#86cfa8', '#c0392b', '#b8860b']))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, sc in zip(axes, SCOPES):
        a = agg[(agg.scope == sc) & (agg.pf == 'pf1') & (agg.type == 'asym') & (agg.level == 0.9)]
        for m in meths:
            s = a[a.method == m].set_index('W').reindex(Ws)
            if s.wink.notna().any():
                ax.plot(range(4), s.wink.values, marker='o', ms=3.5, lw=1.4, color=cols[m], label=m,
                        ls='--' if 'ACI' in m else '-')
        ax.set_xticks(range(4)); ax.set_xticklabels(['7', '14', '28', 'exp.'])
        ax.set_xlabel('calibration window W (days)'); ax.set_title(TITLES[sc], fontsize=10); ax.grid(False)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('mean interval score (test days)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=11, frameon=False, fontsize=8)
    fig.suptitle('Interval (Winkler) score vs calibration window, nominal 90 %, PF1, asymmetric scores '
                 '(geo-mean over windows; dashed = ACI)', fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f'{FIG}/fig2_interval_score_vs_W.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
