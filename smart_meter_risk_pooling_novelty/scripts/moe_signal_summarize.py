"""Summary of the exploratory MoE-signal conformal check (docs/conformal/04_MOE_SIGNAL_CHECK.md).
  python scripts/moe_signal_summarize.py   -> results/moe_signal/tables/*.csv, results/moe_signal/figures/*.png"""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from conformal.engine import JTEST

OUT, FIG = 'results/moe_signal/tables', 'results/moe_signal/figures'
METHODS = ['C2', 'M1', 'M3[s]', 'M3[s+r]', 'M3[s+d]', 'M3', 'M4']
SIGNALS = ['s', 'r', 'd', 'gap', 'yhat']
SLAB = {'s': 's (C2 trailing scale)', 'r': 'r (combination risk)', 'd': 'd (expert sd)', 'gap': '|gbmG − gbmL|',
        'yhat': 'ŷ (forecast level)'}
SCOPES = {'london': lambda ds, w: ds == 'london', 'ausgrid (all 8 windows)': lambda ds, w: ds == 'ausgrid',
          'ausgrid (excl. w7)': lambda ds, w: ds == 'ausgrid' and w != 7}
B_BOOT, BLOCK, NT = 2000, 7, 28
LEV = 0.9


def block_idx(rng, n=NT, L=BLOCK, B=B_BOOT):
    starts = rng.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    return (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]


def load():
    D = {}
    for fp in sorted(glob.glob('results/moe_signal/raw/*_W*.pkl')):
        b = os.path.basename(fp)[:-4]
        if '_sub' in b:
            continue
        ds, w, W = b.split('_')
        D[(ds, int(w[1:]), int(W[1:]))] = pickle.load(open(fp, 'rb'))
    return D


def partial_rank(y, x, z):
    """partial Spearman of y and x given z, and standardised OLS coefficients of rank(y) on rank(z), rank(x)."""
    ry, rx, rz = (rankdata(v) for v in (y, x, z))
    ry, rx, rz = ((v - v.mean()) / v.std() for v in (ry, rx, rz))
    res = lambda a: a - rz * (a @ rz) / (rz @ rz)
    pc = np.corrcoef(res(ry), res(rx))[0, 1]
    X = np.stack([rz, rx], 1)
    beta = np.linalg.lstsq(X, ry, rcond=None)[0]
    return pc, beta[0], beta[1]


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    D = load()
    # ------------------------------------------------ step 1
    s1, bins = [], []
    for ds in ('ausgrid', 'london'):
        for W in (7, 14):
            keys = [k for k in D if k[0] == ds and k[2] == W]
            if not keys:
                continue
            smp = {nm: np.concatenate([D[k]['info']['sample'][nm] for k in keys]) for nm in SIGNALS + ['abs_e']}
            ok = np.all([np.isfinite(smp[nm]) for nm in smp], 0)
            smp = {nm: v[ok] for nm, v in smp.items()}
            ae = smp['abs_e']
            for nm in SIGNALS:
                hh = np.concatenate([D[k]['info']['hh_spearman'][nm] for k in keys])
                row = dict(dataset=ds, W=W, signal=nm, spearman_pooled=spearmanr(ae, smp[nm])[0],
                           spearman_hh_median=np.nanmedian(hh), n_pooled=len(ae), n_hh=int(np.isfinite(hh).sum()))
                if nm != 's':
                    pc, bs, bx = partial_rank(ae, smp[nm], smp['s'])
                    row.update(partial_spearman_given_s=pc, rankreg_beta_s=bs, rankreg_beta_signal=bx)
                s1.append(row)
                q = np.quantile(smp[nm], np.linspace(0, 1, 11))
                dq = np.clip(np.searchsorted(q, smp[nm], 'right') - 1, 0, 9)
                for b in range(10):
                    bins.append(dict(dataset=ds, W=W, signal=nm, decile=b + 1, mean_abs_e=ae[dq == b].mean(),
                                     rel=ae[dq == b].mean() / ae.mean()))
    s1 = pd.DataFrame(s1); s1.to_csv(f'{OUT}/step1_correlations.csv', index=False)
    bins = pd.DataFrame(bins); bins.to_csv(f'{OUT}/step1_binned.csv', index=False)
    # ------------------------------------------------ step 2: per-window rows
    rows = []
    for (ds, w, W), d in D.items():
        for m, r in d['res'].items():
            hc = r['hh_cover']
            rows.append(dict(dataset=ds, window=w, W=W, method=m, coverage=r['d_cover'][JTEST].mean(),
                             cov_bottom_yhat=r['dec_cover'][0], cov_top_yhat=r['dec_cover'][9],
                             cov_top_d=r['ddec_cover'][9], hh_within5=np.mean(np.abs(hc - LEV) <= 0.05 + 1e-12),
                             width=r['d_width'][JTEST].mean(), wink=r['d_wink'][JTEST].mean(),
                             **{f'yhat_dec{q + 1}': x for q, x in enumerate(r['dec_cover'])}))
    per = pd.DataFrame(rows); per.to_csv(f'{OUT}/per_window.csv', index=False)
    gm = lambda x: float(np.exp(np.log(x).mean()))
    rng = np.random.default_rng(20261206)
    idx = {k: block_idx(rng) for k in sorted({(k[0], k[1]) for k in D})}
    agg = []
    for sc, f in SCOPES.items():
        for W in (7, 14):
            keys = sorted(k for k in D if f(k[0], k[1]) and k[2] == W)
            if not keys:
                continue
            sub = per[per.apply(lambda r: f(r.dataset, r.window) and r.W == W, axis=1)]
            for m in METHODS:
                g = sub[sub.method == m]
                if g.empty:
                    continue
                pt, bt = [], []
                for k in keys:
                    da, db = D[k]['res'][m]['d_wink'][JTEST], D[k]['res']['C2']['d_wink'][JTEST]
                    ii = idx[(k[0], k[1])]
                    pt.append(np.log(da.sum() / db.sum())); bt.append(np.log(da[ii].sum(1) / db[ii].sum(1)))
                bt = np.mean(bt, 0)
                agg.append(dict(scope=sc, W=W, method=m, n_win=len(keys), coverage=g.coverage.mean(),
                                cov_bottom_yhat=g.cov_bottom_yhat.mean(), cov_top_yhat=g.cov_top_yhat.mean(),
                                cov_top_d=g.cov_top_d.mean(), hh_within5=g.hh_within5.mean(), width=gm(g.width),
                                wink=gm(g.wink), wink_vs_C2=np.exp(np.mean(pt)), ci_lo=np.exp(np.quantile(bt, 0.025)),
                                ci_hi=np.exp(np.quantile(bt, 0.975)),
                                **{f'yhat_dec{q}': g[f'yhat_dec{q}'].mean() for q in range(1, 11)}))
    agg = pd.DataFrame(agg); agg.to_csv(f'{OUT}/step2_summary.csv', index=False)
    # ------------------------------------------------ verdict
    ver = []
    for (sc, W), g in agg.groupby(['scope', 'W']):
        g = g.set_index('method')
        for m in ('M3', 'M4'):
            ver.append(dict(scope=sc, W=W, method=m, wink_vs_C2=g.loc[m, 'wink_vs_C2'], ci_hi=g.loc[m, 'ci_hi'],
                            a_5pct=bool(g.loc[m, 'wink_vs_C2'] <= 0.95), cov_top_yhat=g.loc[m, 'cov_top_yhat'],
                            b_top_within2pp=bool(abs(g.loc[m, 'cov_top_yhat'] - LEV) <= 0.02),
                            C2_cov_top_yhat=g.loc['C2', 'cov_top_yhat']))
    pd.DataFrame(ver).to_csv(f'{OUT}/verdict.csv', index=False)
    # ------------------------------------------------ fitted M3 coefficients, M4 choices, exactness
    info = []
    for (ds, w, W), d in sorted(D.items()):
        i = d['info']
        info.append(dict(dataset=ds, window=w, W=W, b0=i['m3']['beta'][0], b_log_s=i['m3']['beta'][1],
                         b_log_r=i['m3']['beta'][2], b_log_d=i['m3']['beta'][3], c=i['m3']['c'], r2=i['m3']['r2'],
                         m4_tau=i['m4']['cfg'][0], m4_lam=i['m4']['cfg'][1], m4_cov_ok=i['m4']['coverage_ok'],
                         m4_fallback=i['m4']['fallback'], w_check=i.get('w_check', np.nan),
                         **({f'exact_{k}': v for k, v in i['m4_exact'].items() if k != 'cfg'} if 'm4_exact' in i else {})))
    pd.DataFrame(info).to_csv(f'{OUT}/fits.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(s1.round(3).to_string(index=False))
    print(agg[['scope', 'W', 'method', 'coverage', 'cov_bottom_yhat', 'cov_top_yhat', 'cov_top_d', 'hh_within5',
               'width', 'wink', 'wink_vs_C2', 'ci_lo', 'ci_hi']].round(3).to_string(index=False))
    print(pd.DataFrame(ver).round(3).to_string(index=False))
    print(pd.DataFrame(info).round(3).to_string(index=False))
    figures(bins, agg)


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#999999')
    ax.tick_params(colors='#666666', labelsize=8)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)


PAL = {'s': '#257de0', 'r': '#f47230', 'd': '#00b894', 'gap': '#f2a600', 'yhat': '#ee7fac'}
MPAL = {'C2': '#257de0', 'M1': '#f47230', 'M3': '#00b894', 'M4': '#6a4ce2'}


def figures(bins, agg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': '#191919', 'axes.labelcolor': '#444444'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds in zip(axes, ('london', 'ausgrid')):
        b = bins[(bins.dataset == ds) & (bins.W == 14)]
        for nm in SIGNALS:
            x = b[b.signal == nm]
            ax.plot(x.decile, x.rel, marker='o', ms=4, lw=2 if nm in ('d', 'r') else 1.2, color=PAL[nm],
                    label=SLAB[nm])
        ax.axhline(1, color='#888888', lw=0.8)
        ax.set_xticks(range(1, 11)); ax.set_xlabel('decile of signal (test half-hours)')
        ax.set_title('London' if ds == 'london' else 'Ausgrid', fontsize=10); _style(ax)
    axes[0].set_ylabel('mean |e| relative to overall mean')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8)
    fig.suptitle('Mean absolute PF1 error by signal decile (s with W = 14; pooled sample of test half-hours)',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f'{FIG}/fig1_abs_error_by_signal_decile.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, sc in zip(axes, ('london', 'ausgrid (all 8 windows)')):
        a = agg[(agg.scope == sc) & (agg.W == 14)]
        ax.axhspan(88, 92, color='#888888', alpha=0.08, lw=0); ax.axhline(90, color='#888888', lw=0.8)
        for m, col in MPAL.items():
            r = a[a.method == m]
            if len(r):
                ax.plot(range(1, 11), r[[f'yhat_dec{q}' for q in range(1, 11)]].values[0] * 100, marker='o', ms=4,
                        lw=2 if m in ('C2', 'M3') else 1.2, color=col, label=m)
        ax.set_xticks(range(1, 11)); ax.set_xlabel('decile of point forecast ŷ (1 = lowest load)')
        ax.set_title('London (8 windows)' if sc == 'london' else 'Ausgrid (8 windows)', fontsize=10); _style(ax)
    axes[0].set_ylabel('test-day coverage (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.suptitle('Coverage by forecast-level decile, nominal 90 %, W = 14, PF1 (band: ±2 pp)', fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f'{FIG}/fig2_coverage_by_load_decile.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
