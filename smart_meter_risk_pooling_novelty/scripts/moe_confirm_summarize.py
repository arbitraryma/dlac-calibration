"""Summary of the preregistered MoE confirmatory run (docs/conformal/06_MOE_CONFIRMATORY_PLAN.md).
  python scripts/moe_confirm_summarize.py [--flag ausgrid:3]
-> results/moe_confirm/tables/{summary,conditional_bins,bootstrap,primary,primary_window_ci,secondary,fits_selections}.csv
   results/moe_confirm/figures/fig{1,2}_*.png"""
import argparse, glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from conformal.engine import JTEST
from scripts.moe_followup_summarize import block_idx

ROOT = 'results/moe_confirm'
OUT, FIG = f'{ROOT}/tables', f'{ROOT}/figures'
PRIMARY = 'M4-sd'
COMPARATORS = ['C2', 'B1', 'B2', 'B3', 'B4', 'CC']
LOADBASE = ['B1', 'B2', 'B3', 'B4', 'CC']                # S1 "best" set
SECONDARY_DESC = ['M4', 'M5', 'M3-sd', 'B3-0', 'M3', 'M5-0']
METHODS = [PRIMARY] + COMPARATORS + SECONDARY_DESC
AXES = ['yhat', 'd', 'temp', 'slot', 'off', 'hhload']
NONLOC = ['temp', 'slot', 'off', 'hhload']
LEVELS = [0.8, 0.9, 0.95]
SEED = 20261206


def load():
    D = {}
    for fp in sorted(glob.glob(f'{ROOT}/raw/*_W*.pkl')):
        ds, w, W = os.path.basename(fp)[:-4].split('_')
        D[(ds, int(w[1:]), int(W[1:]))] = pickle.load(open(fp, 'rb'))
    return D


def cell_stats(R, lev):
    """per-method cell quantities from a list of per-window result dicts (per-bin coverage averaged first)."""
    row = dict(coverage=np.mean([r['d_cover'][JTEST].mean() for r in R]),
               width=float(np.exp(np.mean([np.log(r['d_width'][JTEST].mean()) for r in R]))),
               wink=float(np.exp(np.mean([np.log(r['d_wink'][JTEST].mean()) for r in R]))),
               hh_within5=np.mean([np.mean(np.abs(r['hh_cover'] - lev) <= 0.05 + 1e-12) for r in R]),
               hh_p10=np.mean([np.quantile(r['hh_cover'], 0.1) for r in R]))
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


def criteria(g, m, lev):
    """(i)-(iii) for method m in one cell; g indexed by method."""
    out = dict(i_top_cov=g.loc[m, 'cov_top_yhat'], i=bool(abs(g.loc[m, 'cov_top_yhat'] - lev) <= 0.02 + 1e-12),
               ii_share=g.loc[m, 'hh_within5'], ii_C2=g.loc['C2', 'hh_within5'],
               ii=bool(g.loc[m, 'hh_within5'] >= g.loc['C2', 'hh_within5'] - 0.01 - 1e-12))
    ok3 = True
    for ax in NONLOC:
        c = f'{ax}_maxdev'
        if c in g.columns and pd.notna(g.loc[m, c]):
            out[f'iii_{ax}'] = g.loc[m, c]
            out[f'iii_{ax}_C2'] = g.loc['C2', c]
            ok3 &= bool(g.loc[m, c] <= g.loc['C2', c] + 0.005 + 1e-12)
    out['iii'] = ok3
    out['all'] = out['i'] and out['ii'] and out['iii']
    return out


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--flag', nargs='*', default=[], help='dataset:window flagged by the nMSE rule (sensitivity)')
    a = ap.parse_args()
    flagged = {(s.split(':')[0], int(s.split(':')[1])) for s in a.flag}
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    D = load()
    rng = np.random.default_rng(SEED)
    bidx = {k: block_idx(rng) for k in sorted({(k[0], k[1]) for k in D})}
    scopes = {'london': lambda ds, w: ds == 'london', 'ausgrid': lambda ds, w: ds == 'ausgrid'}
    for ds, w in sorted(flagged):
        scopes[f'{ds} (excl. w{w})'] = (lambda d0, w0: lambda ds_, w_: ds_ == d0 and w_ != w0)(ds, w)
    agg, axrows, boots, prim, wci = [], [], [], [], []
    for sc, f in scopes.items():
        for W in (7, 14):
            keys = sorted(k for k in D if f(k[0], k[1]) and k[2] == W)
            if not keys:
                continue
            for lev in LEVELS:
                rows = {}
                for m in METHODS:
                    R = [D[k]['res'][(m, lev)] for k in keys if (m, lev) in D[k]['res']]
                    if len(R) != len(keys):
                        continue
                    row, bins = cell_stats(R, lev)
                    rows[m] = row
                    agg.append(dict(scope=sc, W=W, level=lev, method=m, n_win=len(keys), **row))
                    for ax, (cv, wd) in bins.items():
                        for b, (c_, w_) in enumerate(zip(cv, wd)):
                            axrows.append(dict(scope=sc, W=W, level=lev, method=m, axis=ax, bin=b + 1, coverage=c_,
                                               width=w_))
                g = pd.DataFrame(rows).T
                for m in [PRIMARY] + [x for x in COMPARATORS if x != 'C2'] + ['M4', 'M5']:
                    if m in g.index:
                        prim.append(dict(scope=sc, W=W, level=lev, method=m, **criteria(g, m, lev)))
                # window-level bootstrap CIs of (i)-(iii) quantities (descriptive)
                wr = np.random.default_rng(SEED)
                widx = wr.integers(0, len(keys), size=(2000, len(keys)))
                for m in [PRIMARY] + COMPARATORS:
                    if m not in g.index:
                        continue
                    per = [D[k]['res'][(m, lev)] for k in keys]
                    top = np.array([r['ax_yhat_cover'][-1] for r in per])
                    sh = np.array([np.mean(np.abs(r['hh_cover'] - lev) <= 0.05 + 1e-12) for r in per])
                    rec = dict(scope=sc, W=W, level=lev, method=m)
                    for nm, x in (('top_yhat_cov', top), ('hh_within5', sh)):
                        bx = x[widx].mean(1)
                        rec.update({nm: x.mean(), f'{nm}_lo': np.quantile(bx, .025), f'{nm}_hi': np.quantile(bx, .975)})
                    for ax in NONLOC:
                        if f'ax_{ax}_cover' not in per[0]:
                            continue
                        cvw = np.array([r[f'ax_{ax}_cover'] for r in per])
                        bx = np.abs(cvw[widx].mean(1) - lev).max(1)
                        rec.update({f'{ax}_maxdev_lo': np.quantile(bx, .025), f'{ax}_maxdev_hi': np.quantile(bx, .975)})
                    wci.append(rec)
                # block bootstrap of interval-score ratios
                pairs = [(PRIMARY, m) for m in METHODS if m != PRIMARY] + [('M5', 'B3'), ('M4', 'M4-sd')]
                for A, Bm in pairs:
                    if A not in g.index or Bm not in g.index:
                        continue
                    for metric, key in (('wink', 'd_wink'), ('width', 'd_width')):
                        pt, bt = [], []
                        for k in keys:
                            da, db = D[k]['res'][(A, lev)][key][JTEST], D[k]['res'][(Bm, lev)][key][JTEST]
                            ii = bidx[(k[0], k[1])]
                            pt.append(np.log(da.sum() / db.sum())); bt.append(np.log(da[ii].sum(1) / db[ii].sum(1)))
                        bt = np.mean(bt, 0)
                        boots.append(dict(scope=sc, W=W, level=lev, A=A, B=Bm, metric=metric, ratio=np.exp(np.mean(pt)),
                                          lo=np.exp(np.quantile(bt, 0.025)), hi=np.exp(np.quantile(bt, 0.975)),
                                          p_ge_1005=float(np.mean(bt >= np.log(1.005))), p_ge_1=float(np.mean(bt >= 0))))
    agg, axd, bo, pr, wc = (pd.DataFrame(x) for x in (agg, axrows, boots, prim, wci))
    for df, nm in ((agg, 'summary'), (axd, 'conditional_bins'), (bo, 'bootstrap'), (pr, 'primary'),
                   (wc, 'primary_window_ci')):
        df.to_csv(f'{OUT}/{nm}.csv', index=False)
    # ---- secondary claims S1, S2 (S3 = the same at 80 / 95 %), BH over all of them (main scopes only)
    sec = []
    for (sc, W, lev), gg in agg[agg.scope.isin(['london', 'ausgrid'])].groupby(['scope', 'W', 'level']):
        gg = gg.set_index('method')
        best = gg.loc[[m for m in LOADBASE if m in gg.index], 'wink'].idxmin()
        b = bo[(bo.scope == sc) & (bo.W == W) & (bo.level == lev) & (bo.metric == 'wink')]
        r1 = b[(b.A == PRIMARY) & (b.B == best)].iloc[0]
        sec.append(dict(claim='S1' if lev == 0.9 else 'S3-S1', scope=sc, W=W, level=lev, comparison=f'{PRIMARY} vs {best}',
                        ratio=r1.ratio, lo=r1.lo, hi=r1.hi, p=r1.p_ge_1005, holds=bool(r1.hi < 1.005)))
        r2 = b[(b.A == 'M5') & (b.B == 'B3')].iloc[0]
        sec.append(dict(claim='S2' if lev == 0.9 else 'S3-S2', scope=sc, W=W, level=lev, comparison='M5 vs B3',
                        ratio=r2.ratio, lo=r2.lo, hi=r2.hi, p=r2.p_ge_1, holds=bool(r2.ratio <= 0.995 and r2.hi < 1)))
    sd = pd.DataFrame(sec)
    sd['q_BH'] = bh(sd.p.values)
    sd.to_csv(f'{OUT}/secondary.csv', index=False)
    # ---- fits and selections
    fr = []
    for (ds, w, W), d in sorted(D.items()):
        i = d['info']
        row = dict(dataset=ds, window=w, W=W, N=d['N'], c_d=i['c_d'], c_y=i['c_y'])
        for nm in ('M3', 'M3-sd', 'B3-0', 'M5-0'):
            row.update({f'{nm}_b{j}': x for j, x in enumerate(i[f'beta_{nm}']['beta'])}, **{f'{nm}_r2': i[f'beta_{nm}']['r2']})
        for nm in ('B1', 'B2', 'M4-sd', 'M4', 'B3', 'M5'):
            for lev in LEVELS:
                s = i.get(f'sel_{nm}_{lev}')
                if s is None:
                    continue
                row[f'{nm}_{lev}_cfg'] = str(s['cfg']); row[f'{nm}_{lev}_ok'] = s['ok']
                if 'fallback' in s:
                    row[f'{nm}_{lev}_fallback'] = s['fallback']
        fr.append(row)
    pd.DataFrame(fr).to_csv(f'{OUT}/fits_selections.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    p9 = pr[(pr.level == 0.9) & pr.scope.isin(['london', 'ausgrid'])]
    print(p9.round(4).to_string(index=False))
    print(sd.round(4).to_string(index=False))
    figures(axd)


PAL = {'C2': '#257de0', 'B1': '#f47230', 'B2': '#f2a600', 'B3': '#ee7fac', 'B4': '#6a4ce2', 'CC': '#7a7a7a',
       'M4-sd': '#00b894', 'M5': '#008a17'}


HIGHLIGHT = {'M4-sd': 'M4-sd (primary method)', 'C2': 'C2 (reference)'}
LABELS = {'B1': 'B1', 'B2': 'B2', 'B3': 'B3', 'B4': 'B4 (CQR)', 'CC': 'CC (conditional conformal)', 'M5': 'M5'}


def figures(axd):
    """Coverage-by-bin figures. M4-sd and C2 are drawn thick, on top, and labelled at the line ends;
    the comparators are thin and muted. One shared legend sits above the panels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': '#191919', 'axes.labelcolor': '#444444'})
    for ax_name, xlabel, fn in (('yhat', 'decile of point forecast ŷ (1 = lowest load)', 'fig1_coverage_by_load_decile'),
                                ('d', 'decile of expert disagreement d (1 = lowest)', 'fig2_coverage_by_d_decile'),
                                ('hhload', 'household mean-load decile (1 = lowest)', 'fig3_coverage_by_household_decile')):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharey=True)
        for r_, W in enumerate((7, 14)):
            for ax, sc in zip(axes[r_], ('london', 'ausgrid')):
                a = axd[(axd.scope == sc) & (axd.W == W) & (axd.level == 0.9) & (axd.axis == ax_name)]
                ax.axhspan(88, 92, color='#888888', alpha=0.10, lw=0, label='target band 90 ± 2 pp')
                ax.axhline(90, color='#888888', lw=0.8)
                order = [m for m in PAL if m not in HIGHLIGHT] + list(HIGHLIGHT)[::-1]   # highlights drawn last
                for m in order:
                    r = a[a.method == m].sort_values('bin')
                    if not len(r):
                        continue
                    hi = m in HIGHLIGHT
                    ax.plot(r.bin, r.coverage * 100, marker='o', ms=5 if hi else 3, lw=2.8 if hi else 1.0,
                            color=PAL[m], alpha=1.0 if hi else 0.55, zorder=5 if hi else 2,
                            ls='--' if m in ('M5', 'CC') else '-', label=HIGHLIGHT.get(m, LABELS.get(m, m)),
                            markeredgecolor='white' if hi else PAL[m], markeredgewidth=1.0 if hi else 0)
                    if hi:
                        x, y = r.bin.iloc[-1], r.coverage.iloc[-1] * 100
                        ax.annotate(m, (x, y), xytext=(6, 0), textcoords='offset points', va='center',
                                    fontsize=8.5, fontweight='bold', color='#191919')
                ax.set_xticks(range(1, 11)); ax.set_xlim(0.6, 10.9); ax.set_xlabel(xlabel)
                ax.set_title(f'{"London 2012" if sc == "london" else "Ausgrid 2011–12"}, W = {W}', fontsize=10)
                for sp in ('top', 'right'):
                    ax.spines[sp].set_visible(False)
                ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
            axes[r_][0].set_ylabel('test-day coverage (%)')
        h, l = axes[0][0].get_legend_handles_labels()
        lead = [l.index(HIGHLIGHT['M4-sd']), l.index(HIGHLIGHT['C2'])]
        idx = lead + [i for i in range(len(l)) if i not in lead]
        fig.legend([h[i] for i in idx], [l[i] for i in idx], loc='upper center', bbox_to_anchor=(0.5, 0.955),
                   ncol=5, frameon=False, fontsize=8.5, handlelength=2.6)
        fig.suptitle(f'Confirmatory run: coverage by {xlabel.split(" (")[0]}, nominal 90 %, PF1', fontsize=10, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.905))
        fig.savefig(f'{FIG}/{fn}.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    import sys
    if '--figures-only' in sys.argv:   # redraw from the saved table; recomputes nothing
        figures(pd.read_csv(f'{OUT}/conditional_bins.csv'))
    else:
        main()
