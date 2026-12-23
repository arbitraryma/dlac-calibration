"""Overload-alert analysis (POST-CONFIRMATORY, added after the frozen SSEN protocol), Phase 2c/3: metrics,
paired day-block bootstrap contrasts, breakdowns, LaTeX tables and figures.

Input : work/counts_day.csv.gz, work/counts_feeder.csv.gz (oa_reduce.py)
Output: results/*.csv, tables/*.tex, figures/*.pdf (+ figure data CSV)

Metrics (test days only): POD = hits / events, FAR = false alarms / alerts, missed-event rate = misses / events,
CSI = hits / (hits + misses + false alarms), alert rate = alerts / half-hours.
Cost-loss: cost = A * alerts + M * misses with A = 1, M = r (r = M:A = 5, 10, 20), normalised by the cost of never
alerting (M * events); 1 = no better than never alerting. With an alert rule at the tau-quantile the cost-optimal
quantile for M:A = r is 1 - 1/r: 0.80 (5:1), 0.90 (10:1, = upper bound of the 80 % interval), 0.95 (20:1, = upper
bound of the 90 % interval).
Inference: the existing paired moving-block bootstrap over test days (applied_energy_revision/scripts/ae_analysis.py:
L = 7, B = 2000, windows resampled independently, same day weights for every arm, basic 95 % intervals).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, RESD, TAB, FIG = (os.path.join(OA, d) for d in ('work', 'results', 'tables', 'figures'))
for p in (RESD, TAB, FIG):
    os.makedirs(p, exist_ok=True)
STATUS = 'POST-CONFIRMATORY (added after the frozen SSEN protocol)'
B, L, SEED, DAYS = 2000, 7, 20261213, 28
RATIOS = (5, 10, 20)
I_BB = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
II_BB = ['C2N', 'TFN']
METHODS = ['M01', 'M09', 'M03', 'M12', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B']
II_METHODS = ['M00', 'M04', 'M01', 'M03', 'M12']
NAME = {'M00': 'Native', 'M04': 'Native + L2', 'M01': 'Global-CP', 'M09': 'Global-CP + L1', 'M03': 'Global-CP + L2',
        'M12': 'DLAC', 'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'Conformal PID', 'PID-SC': 'PID with scorecaster',
        'M07': 'CQR', 'CC': 'Conditional Conformal', 'CC+B': 'Conditional Conformal + L2'}
REFS = ['M03', 'M01', 'M09', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B']
CNT = ['n', 'ev', 'al', 'hit', 'fa', 'miss']
KEY = ['bb', 'lev', 'src', 'q', 'cnt']

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
                     'grid.color': '#dddddd', 'pdf.fonttype': 42, 'lines.linewidth': 1.5})
ARM_COL = {'M01': '#8c8c8c', 'M09': '#f47230', 'M03': '#00b894', 'M12': '#257de0'}   # paper style (ae_figures.py)


def block_weights(rng, nb, n=DAYS, l=L):
    """identical to ae_analysis.block_weights."""
    k = int(np.ceil(n / l))
    W = np.zeros((nb, n))
    st = rng.integers(0, n - l + 1, size=(nb, k))
    for b in range(nb):
        idx = np.concatenate([np.arange(x, x + l) for x in st[b]])[:n]
        np.add.at(W[b], idx, 1.0)
    return W


def metrics(n, ev, al, hit, fa, miss):
    with np.errstate(divide='ignore', invalid='ignore'):
        out = dict(n=n, events=ev, alerts=al, hits=hit, false_alarms=fa, misses=miss,
                   event_rate=ev / n, POD=hit / ev, FAR=fa / al, missed_rate=miss / ev,
                   CSI=hit / (hit + fa + miss), alert_rate=al / n)
        for r in RATIOS:
            out[f'cost_{r}'] = (al + r * miss) / (r * ev)
    return out


def pooled(df, by):
    g = df.groupby(by, as_index=False)[CNT].sum()
    m = metrics(*(g[c].values.astype(float) for c in CNT))
    for k, v in m.items():
        g[k] = v
    return g


def contrasts(d):
    """d: day counts for cat_type == 'all'. Returns DLAC-vs-comparator contrasts with basic 95 % CIs."""
    rows = []
    for key, g in d.groupby(KEY):
        cells = sorted(g.cell.unique())
        arr = {}
        for (m, c), h in g.groupby(['method', 'cell']):
            h = h.sort_values('day')
            assert len(h) == DAYS
            arr[(m, c)] = h[CNT].values.astype(float)                 # (28, 6)
        meths = sorted({m for m, _ in arr})
        if 'M12' not in meths:
            continue
        rng = np.random.default_rng(SEED)
        Wt = {c: np.vstack([np.ones((1, DAYS)), block_weights(rng, B)]) for c in cells}   # row 0 = point est.
        tot = {m: sum(Wt[c] @ arr[(m, c)] for c in cells) for m in meths}                 # (B+1, 6)
        stat = {m: metrics(*tot[m].T) for m in meths}
        for ref in REFS + (['M00', 'M04'] if key[0] in II_BB else []):
            if ref not in meths:
                continue
            a, b = stat['M12'], stat[ref]
            for name, kind, va, vb in ([(f'cost_{r}', 'ratio', a[f'cost_{r}'], b[f'cost_{r}']) for r in RATIOS] +
                                       [(s, 'diff', a[s], b[s]) for s in ('POD', 'FAR', 'CSI', 'missed_rate',
                                                                          'alert_rate')]):
                with np.errstate(divide='ignore', invalid='ignore'):
                    x = va / vb if kind == 'ratio' else va - vb
                e, bs = x[0], x[1:]
                bs = bs[np.isfinite(bs)]
                if not np.isfinite(e) or len(bs) < 0.9 * B:
                    lo = hi = np.nan
                else:
                    ql, qh = np.quantile(bs, [0.025, 0.975])
                    lo, hi = 2 * e - qh, 2 * e - ql
                rows.append(dict(zip(KEY, key), arm='M12', ref=ref, metric=name, kind=kind, est=e, lo=lo, hi=hi,
                                 n_boot_finite=len(bs), events=a['events'][0]))
    out = pd.DataFrame(rows)
    null = np.where(out.kind == 'ratio', 1.0, 0.0)
    out['ci_below_null'] = out.hi < null
    out['ci_above_null'] = out.lo > null
    return out


def fmt(x, d=2, sign=False):
    if x is None or not np.isfinite(x):
        return '--'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def latex_table(pm, ct, q, lev, src='pre28', cnt='last'):
    sel = lambda d: d[(d.q == q) & (d.lev == lev) & (d.src == src) & (d.cnt == cnt)]
    p, c = sel(pm), sel(ct)
    body, rows = [], []
    for panel, bbs, meths in (('Interface I', I_BB, METHODS), ('Interface II', II_BB, II_METHODS)):
        pb = p[p.bb.isin(bbs)]
        if lev == 0.9:
            pb = pb[pb.bb != 'TFN']                                   # no matched native 90 % pair (paper rule)
        nb = pb.bb.nunique()
        if nb == 0:
            continue
        ev = pb.groupby('bb').events.first()
        assert ev.nunique() == 1, 'events must not depend on the backbone'
        body.append(r'\multicolumn{11}{l}{\emph{' + panel + f' ({nb} backbone' + ('s' if nb > 1 else '') +
                    f'); events = {int(ev.iloc[0])} of {int(pb.n.iloc[0])} half-hours' + r'}} \\')
        for m in meths:
            x = pb[pb.method == m]
            if x.empty:
                continue
            r = [NAME[m], fmt(100 * x.POD.median(), 1), fmt(100 * x.FAR.median(), 1), fmt(100 * x.CSI.median(), 1),
                 fmt(100 * x.alert_rate.median(), 2)]
            rec = dict(panel=panel, method=NAME[m], POD=x.POD.median(), FAR=x.FAR.median(), CSI=x.CSI.median(),
                       alert_rate=x.alert_rate.median(), n_bb=len(x))
            for rr in RATIOS:
                if m == 'M03':
                    r += ['ref.', '']
                    continue
                if m != 'M12':
                    # Delta cost of row method vs M03 = cost_m / cost_M03 - 1, from point estimates (no CI here)
                    cm = x.set_index('bb')[f'cost_{rr}']
                    c3 = pb[pb.method == 'M03'].set_index('bb')[f'cost_{rr}']
                    rel = (cm / c3.reindex(cm.index) - 1).median()
                    r += [fmt(100 * rel, 1, True), '']
                    rec[f'dcost_{rr}_vs_M03_pct'] = 100 * rel
                    continue
                y = c[(c.bb.isin(x.bb)) & (c.ref == 'M03') & (c.metric == f'cost_{rr}')]
                bw = f'{int(y.ci_below_null.sum())}/{int(y.ci_above_null.sum())}/{len(y)}'
                r += [fmt(100 * (y.est.median() - 1), 1, True), bw]
                rec[f'dcost_{rr}_vs_M03_pct'] = 100 * (y.est.median() - 1); rec[f'BWn_{rr}'] = bw
            body.append(' & '.join(r) + r' \\')
            rows.append(rec)
        body.append(r'\addlinespace')
    lvl = int(round(100 * lev)); tq = {95: '0.95', 99: '0.99'}[q]
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Overload alerts on SSEN LV feeders (post-confirmatory analysis), """ + f'{lvl}' + r"""\% intervals,
threshold $C$ = """ + tq + r""" quantile of the feeder's total load over the 28 pre-test days of each window. Alert
when the calibrated upper bound (""" + ('0.95' if lev == 0.9 else '0.90') + r""" quantile), converted to total kW
with the last observed meter count, exceeds $C$. POD, FAR, CSI (\%) and alert rate (\% of half-hours): medians over
backbones, pooled over windows and test days. $\Delta$cost: median relative change (\%) of the normalised cost-loss
$A\cdot\text{alerts} + M\cdot\text{misses}$ against Global-CP + L2 at $M{:}A$ = 5:1, 10:1, 20:1; for DLAC, B/W/n
counts backbones whose paired day-block bootstrap 95\% interval of the cost ratio lies entirely below / above one.}
\label{tab:overload_q""" + f'{q}_{lvl}' + r"""}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccccccccc}
\toprule
 & & & & & \multicolumn{2}{c}{5:1} & \multicolumn{2}{c}{10:1} & \multicolumn{2}{c}{20:1} \\
\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Method & POD & FAR & CSI & Alerts & $\Delta$cost & B/W/n & $\Delta$cost & B/W/n & $\Delta$cost & B/W/n \\
\midrule
""" + '\n'.join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    name = f'table_overload_q{q}_{lvl}'
    if src != 'pre28' or cnt != 'last':
        name += f'_{src}_{cnt}'
    open(os.path.join(TAB, name + '.tex'), 'w').write(f'% {STATUS}\n' + tex)
    pd.DataFrame(rows).assign(status=STATUS, q=q, lev=lev, src=src, cnt=cnt).to_csv(
        os.path.join(TAB, name + '.csv'), index=False)


def fig_pod_far(pm):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4))
    data = []
    mk = {m: ('o' if m in ARM_COL else 's') for m in METHODS}
    for i, lev in enumerate((0.8, 0.9)):
        for j, q in enumerate((95, 99)):
            ax = axs[i, j]
            d = pm[(pm.q == q) & (pm.lev == lev) & (pm.src == 'pre28') & (pm.cnt == 'last') & pm.bb.isin(I_BB)]
            for m in METHODS:
                x = d[d.method == m]
                fa, po = 100 * x.FAR.median(), 100 * x.POD.median()
                col = ARM_COL.get(m, '#bbbbbb')
                ax.scatter(fa, po, s=28 if m in ARM_COL else 14, c=col, marker=mk[m], zorder=3 if m in ARM_COL else 2,
                           edgecolor='white', linewidth=0.4, label=NAME[m] if (i == 0 and j == 0) else None)
                if m not in ARM_COL:
                    ax.annotate(NAME[m], (fa, po), fontsize=5.5, color='#666666', xytext=(2, 2),
                                textcoords='offset points')
                data.append(dict(lev=lev, q=q, method=NAME[m], FAR_pct=fa, POD_pct=po, n_bb=len(x)))
            ev = int(d.events.iloc[0]) if len(d) else 0
            ax.set_title(f'{int(100 * lev)}% interval, threshold q{q} ({ev} events)')
            ax.set_xlabel('False alarm ratio (%)'); ax.set_ylabel('Probability of detection (%)')
            ax.grid(True)
    h, l = axs[0, 0].get_legend_handles_labels()
    keep = [k for k, s in enumerate(l) if s in [NAME[m] for m in ARM_COL]]
    fig.legend([h[k] for k in keep], [l[k] for k in keep], loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Overload alerts on SSEN LV feeders (post-confirmatory); medians over Interface-I backbones',
                 fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(FIG, 'figure_overload_pod_far.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, 'figure_overload_pod_far.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)
    pd.DataFrame(data).assign(status=STATUS).to_csv(os.path.join(FIG, 'figure_overload_pod_far.csv'), index=False)


def fig_decile(dm):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True)
    data = []
    for i, lev in enumerate((0.8, 0.9)):
        for j, q in enumerate((95, 99)):
            ax = axs[i, j]
            d = dm[(dm.q == q) & (dm.lev == lev) & (dm.src == 'pre28') & dm.bb.isin(I_BB)]
            for m in ('M01', 'M09', 'M03', 'M12'):
                x = d[d.method == m].groupby('cat').missed_rate.median()
                ax.plot(x.index + 1, 100 * x.values, marker='o', ms=2.5, color=ARM_COL[m], label=NAME[m])
                for k, v in x.items():
                    data.append(dict(lev=lev, q=q, method=NAME[m], decile=k + 1, missed_rate_pct=100 * v))
            evd = d[d.method == 'M12'].groupby('cat').events.median()
            ax2 = ax.twinx()
            ax2.bar(evd.index + 1, evd.values, color='#eeeeee', zorder=0, width=0.7)
            ax2.set_ylabel('events', color='#999999', fontsize=6.5); ax2.tick_params(labelsize=6, colors='#999999')
            ax2.spines['top'].set_visible(False)
            ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
            for k, v in evd.items():
                data.append(dict(lev=lev, q=q, method='events', decile=k + 1, missed_rate_pct=np.nan, events=v))
            ax.set_title(f'{int(100 * lev)}% interval, threshold q{q}')
            ax.set_ylabel('Missed-event rate (%)'); ax.grid(True, axis='y')
            if i == 1:
                ax.set_xlabel('Cross-model disagreement decile')
            ax.set_xticks(range(1, 11))
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Missed overload events by disagreement decile, SSEN (post-confirmatory); medians over '
                 'Interface-I backbones', fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(FIG, 'figure_overload_missed_by_decile.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, 'figure_overload_missed_by_decile.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)
    pd.DataFrame(data).assign(status=STATUS).to_csv(os.path.join(FIG, 'figure_overload_missed_by_decile.csv'),
                                                    index=False)


def per_feeder(fd):
    rows = []
    for key, g in fd.groupby(['bb', 'lev', 'src', 'q']):
        p = g.pivot_table(index='feeder', columns='method', values=['al', 'miss', 'ev'], aggfunc='sum')
        for r in RATIOS:
            cost = {m: p['al'][m] + r * p['miss'][m] for m in p['al'].columns}       # un-normalised, same events
            for ref in ('M03', 'M01'):
                if ref not in cost or 'M12' not in cost:
                    continue
                dlt = cost['M12'] - cost[ref]
                act = (p['ev']['M12'] > 0) | (p['al']['M12'] > 0) | (p['al'][ref] > 0)
                rows.append(dict(zip(['bb', 'lev', 'src', 'q'], key), ratio=f'{r}:1', ref=ref,
                                 n_feeders=len(dlt), share_lower=(dlt < 0).mean(), share_equal=(dlt == 0).mean(),
                                 share_higher=(dlt > 0).mean(), n_active=int(act.sum()),
                                 share_lower_active=(dlt[act] < 0).mean() if act.any() else np.nan,
                                 share_higher_active=(dlt[act] > 0).mean() if act.any() else np.nan))
    return pd.DataFrame(rows)


def main():
    d = pd.read_csv(os.path.join(WORK, 'counts_day.csv.gz'))
    fd = pd.read_csv(os.path.join(WORK, 'counts_feeder.csv.gz'))
    da = d[d.cat_type == 'all']
    pm = pooled(da, KEY + ['method'])
    pm.insert(0, 'status', STATUS); pm['method_name'] = pm.method.map(NAME)
    pm.to_csv(os.path.join(RESD, 'metrics_pooled.csv'), index=False)
    pw = pooled(da, KEY + ['method', 'cell'])
    pw.insert(0, 'status', STATUS); pw['method_name'] = pw.method.map(NAME)
    pw.to_csv(os.path.join(RESD, 'metrics_by_window.csv'), index=False)
    # medians over backbones (Interface I) for every setting
    med = pm[pm.bb.isin(I_BB)].groupby(['lev', 'src', 'q', 'cnt', 'method'], as_index=False)[
        ['events', 'n', 'POD', 'FAR', 'missed_rate', 'CSI', 'alert_rate'] + [f'cost_{r}' for r in RATIOS]].median()
    med.insert(0, 'status', STATUS); med['method_name'] = med.method.map(NAME)
    med.to_csv(os.path.join(RESD, 'metrics_median_interfaceI.csv'), index=False)
    # breakdowns
    pk = pooled(d[(d.cat_type == 'peak')], KEY + ['method', 'cat'])
    pk['slots'] = np.where(pk.cat == 1, 'evening peak 16:00-19:59 UTC', 'other')
    pk.insert(0, 'status', STATUS); pk.to_csv(os.path.join(RESD, 'metrics_by_peak.csv'), index=False)
    dm = pooled(d[(d.cat_type == 'dec')], KEY + ['method', 'cat'])
    dm['decile'] = dm.cat + 1
    dm.insert(0, 'status', STATUS); dm.to_csv(os.path.join(RESD, 'metrics_by_disagreement_decile.csv'), index=False)
    pf = per_feeder(fd)
    pf.insert(0, 'status', STATUS); pf.to_csv(os.path.join(RESD, 'per_feeder_cost.csv'), index=False)
    # inference
    ct = contrasts(da)
    ct.insert(0, 'status', STATUS); ct.to_csv(os.path.join(RESD, 'contrasts_bootstrap.csv'), index=False)
    for sub, name in ((d[d.cat_type == 'peak'], 'contrasts_bootstrap_peak.csv'),):
        out = []
        for cat, g in sub.groupby('cat'):
            out.append(contrasts(g[g.cnt == 'last']).assign(slots='evening peak' if cat == 1 else 'other'))
        pd.concat(out).assign(status=STATUS).to_csv(os.path.join(RESD, name), index=False)
    # tables and figures
    for q in (95, 99):
        for lev in (0.8, 0.9):
            latex_table(pm, ct, q, lev)
            latex_table(pm, ct, q, lev, src='train84')
            latex_table(pm, ct, q, lev, cnt='oracle')
    fig_pod_far(pm)
    fig_decile(dm)
    print('done')


if __name__ == '__main__':
    main()
