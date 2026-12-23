"""Summary of the exploratory MoE follow-up (docs/conformal/05_MOE_FOLLOWUP.md).
  python scripts/moe_followup_summarize.py  -> results/moe_followup/tables/*.csv, results/moe_followup/figures/*.png"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from conformal.engine import JTEST

OUT, FIG = 'results/moe_followup/tables', 'results/moe_followup/figures'
METHODS = ['C2', 'B1', 'B2', 'B3-0', 'B3', 'B4', 'M3', 'M3-sd', 'M4', 'M5-0', 'M5']
BASE = ['B1', 'B2', 'B3', 'B4']
AXES = ['yhat', 'd', 'temp', 'slot', 'off', 'hhload']
NONLOC = ['temp', 'slot', 'off', 'hhload']                 # axes M4 does not localise on (+ household share)
SCOPES = {'london': lambda ds, w: ds == 'london', 'ausgrid (all 8 windows)': lambda ds, w: ds == 'ausgrid',
          'ausgrid (excl. w7)': lambda ds, w: ds == 'ausgrid' and w != 7}
B_BOOT, BLOCK, NT = 2000, 7, 28


def block_idx(rng, n=NT, L=BLOCK, B=B_BOOT):
    starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    return (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def load():
    D = {}
    for fp in sorted(glob.glob('results/moe_followup/raw/*_W*.pkl')):
        ds, w, W = os.path.basename(fp)[:-4].split('_')
        D[(ds, int(w[1:]), int(W[1:]))] = pickle.load(open(fp, 'rb'))
    return D


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    D = load()
    gm = lambda x: float(np.exp(np.log(x).mean()))
    rng = np.random.default_rng(20261206)
    bidx = {k: block_idx(rng) for k in sorted({(k[0], k[1]) for k in D})}
    levels = sorted({lev for d in D.values() for (_, lev) in d['res']})
    agg, axrows, boots = [], [], []
    for sc, f in SCOPES.items():
        for W in (7, 14):
            keys = sorted(k for k in D if f(k[0], k[1]) and k[2] == W)
            if not keys:
                continue
            for lev in levels:
                for m in METHODS:
                    R = [D[k]['res'][(m, lev)] for k in keys if (m, lev) in D[k]['res']]
                    if len(R) != len(keys):
                        continue
                    row = dict(scope=sc, W=W, level=lev, method=m, n_win=len(keys),
                               coverage=np.mean([r['d_cover'][JTEST].mean() for r in R]),
                               width=gm([r['d_width'][JTEST].mean() for r in R]),
                               wink=gm([r['d_wink'][JTEST].mean() for r in R]),
                               hh_within5=np.mean([np.mean(np.abs(r['hh_cover'] - lev) <= 0.05 + 1e-12) for r in R]),
                               hh_p10=np.mean([np.quantile(r['hh_cover'], 0.1) for r in R]))
                    for ax in AXES:
                        if f'ax_{ax}_cover' not in R[0]:
                            continue
                        cv = np.mean([r[f'ax_{ax}_cover'] for r in R], 0)
                        wd = np.mean([r[f'ax_{ax}_width'] for r in R], 0)
                        row[f'{ax}_maxdev'] = np.abs(cv - lev).max()
                        row[f'{ax}_meandev'] = np.abs(cv - lev).mean()
                        for b, (c_, w_) in enumerate(zip(cv, wd)):
                            axrows.append(dict(scope=sc, W=W, level=lev, method=m, axis=ax, bin=b + 1, coverage=c_,
                                               width=w_))
                        if ax == 'yhat':
                            row.update(cov_bottom_yhat=cv[0], width_bottom_yhat=wd[0], cov_top_yhat=cv[-1],
                                       width_top_yhat=wd[-1])
                        if ax == 'd':
                            row.update(cov_top_d=cv[-1])
                    agg.append(row)
                # bootstrap: M4 vs every other method; M5 vs B3 and vs M4
                pairs = [('M4', m) for m in METHODS if m != 'M4'] + [('M5', 'B3'), ('M5', 'M4'), ('M5', 'B3-0'),
                                                                      ('M3-sd', 'M3')]
                for A, Bm in pairs:
                    if not all((A, lev) in D[k]['res'] and (Bm, lev) in D[k]['res'] for k in keys):
                        continue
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
    agg.to_csv(f'{OUT}/summary.csv', index=False); axd.to_csv(f'{OUT}/conditional_bins.csv', index=False)
    bo.to_csv(f'{OUT}/bootstrap.csv', index=False)
    # ---- verdict at 90 %
    ver = []
    for (sc, W), g in agg[agg.level == 0.9].groupby(['scope', 'W']):
        g = g.set_index('method')
        best = g.loc[BASE, 'wink'].idxmin()
        b = bo[(bo.scope == sc) & (bo.W == W) & (bo.level == 0.9) & (bo.A == 'M4') & (bo.metric == 'wink')].set_index('B')
        row = dict(scope=sc, W=W, best_baseline=best, M4_vs_best=b.loc[best, 'ratio'], ci_lo=b.loc[best, 'lo'],
                   ci_hi=b.loc[best, 'hi'], a=bool(b.loc[best, 'hi'] < 1))
        for bl in BASE:
            okb = abs(g.loc['M4', 'cov_top_yhat'] - 0.9) <= abs(g.loc[bl, 'cov_top_yhat'] - 0.9) + 0.005
            for ax in [x for x in NONLOC if f'{x}_maxdev' in g.columns and pd.notna(g.loc['M4', f'{x}_maxdev'])]:
                okb &= g.loc['M4', f'{ax}_maxdev'] <= g.loc[bl, f'{ax}_maxdev'] + 0.005
            okb &= g.loc['M4', 'hh_within5'] >= g.loc[bl, 'hh_within5'] - 0.01
            row[f'b_vs_{bl}'] = bool(okb)
        row['b_vs_best'] = row[f'b_vs_{best}']
        gain = 1 - g.loc['M4', 'wink'] / g.loc['B3', 'wink']
        dgain = 1 - g.loc['M5', 'wink'] / g.loc['B3', 'wink']
        b2 = bo[(bo.scope == sc) & (bo.W == W) & (bo.level == 0.9) & (bo.A == 'M5') & (bo.B == 'B3') &
                (bo.metric == 'wink')].iloc[0]
        row.update(M4_gain_over_B3=gain, M5_gain_over_B3=dgain, d_share=dgain / gain if abs(gain) > 1e-9 else np.nan,
                   M5_vs_B3_lo=float(b2['lo']), M5_vs_B3_hi=float(b2['hi']))
        ver.append(row)
    vd = pd.DataFrame(ver); vd.to_csv(f'{OUT}/verdict.csv', index=False)
    # ---- fits and selections
    fr = []
    for (ds, w, W), d in sorted(D.items()):
        i = d['info']
        row = dict(dataset=ds, window=w, W=W, c_d=i['c_d'], c_y=i['c_y'])
        for nm in ('M3', 'M3-sd', 'B3-0', 'M5-0'):
            row.update({f'{nm}_b{j}': x for j, x in enumerate(i[f'beta_{nm}']['beta'])}, **{f'{nm}_r2': i[f'beta_{nm}']['r2']})
        for nm in ('B1', 'B2', 'M4', 'B3', 'M5'):
            for lev in (0.8, 0.9, 0.95):
                s = i[f'sel_{nm}_{lev}']
                row[f'{nm}_{lev}_cfg'] = str(s['cfg']); row[f'{nm}_{lev}_ok'] = s['ok']
                if 'fallback' in s:
                    row[f'{nm}_{lev}_fallback'] = s['fallback']
        fr.append(row)
    pd.DataFrame(fr).to_csv(f'{OUT}/fits_selections.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    cols = ['scope', 'W', 'method', 'coverage', 'cov_bottom_yhat', 'width_bottom_yhat', 'cov_top_yhat', 'cov_top_d',
            'hh_within5', 'hh_p10', 'width', 'wink']
    print(agg[agg.level == 0.9][cols].round(4).to_string(index=False))
    print(vd.round(4).to_string(index=False))
    figures(axd)


PAL = {'C2': '#257de0', 'B1': '#f47230', 'B2': '#f2a600', 'B3': '#ee7fac', 'B4': '#6a4ce2', 'M4': '#00b894',
       'M5': '#008a17'}


def figures(axd):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': '#191919', 'axes.labelcolor': '#444444'})
    for ax_name, xlabel, fn in (('yhat', 'decile of point forecast ŷ (1 = lowest load)', 'fig1_coverage_by_load_decile'),
                                ('d', 'decile of expert disagreement d (1 = lowest)', 'fig2_coverage_by_d_decile')):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, sc in zip(axes, ('london', 'ausgrid (all 8 windows)')):
            a = axd[(axd.scope == sc) & (axd.W == 14) & (axd.level == 0.9) & (axd.axis == ax_name)]
            ax.axhspan(88, 92, color='#888888', alpha=0.08, lw=0); ax.axhline(90, color='#888888', lw=0.8)
            for m, col in PAL.items():
                r = a[a.method == m].sort_values('bin')
                if len(r):
                    ax.plot(r.bin, r.coverage * 100, marker='o', ms=4, lw=2.2 if m in ('M4', 'C2') else 1.2,
                            color=col, label=m, ls='--' if m == 'M5' else '-')
            ax.set_xticks(range(1, 11)); ax.set_xlabel(xlabel)
            ax.set_title('London (8 windows)' if sc == 'london' else 'Ausgrid (8 windows)', fontsize=10)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
        axes[0].set_ylabel('test-day coverage (%)')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=7, frameon=False, fontsize=8)
        fig.suptitle(f'Coverage by {"forecast-level" if ax_name == "yhat" else "expert-disagreement"} decile, '
                     'nominal 90 %, W = 14, PF1 (band: ±2 pp)', fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(f'{FIG}/{fn}.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
