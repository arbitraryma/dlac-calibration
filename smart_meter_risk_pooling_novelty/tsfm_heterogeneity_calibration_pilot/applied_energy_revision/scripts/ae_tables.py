"""LaTeX tables (main text and supplement) + CSV copies, from the unified reanalysis outputs.

Writes manuscript/overleaf/tables/table_*.tex and manuscript/table_data/table_*.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
TEX = ROOT / 'manuscript' / 'overleaf' / 'tables'
CSV = ROOT / 'manuscript' / 'table_data'
for p in (TEX, CSV):
    p.mkdir(parents=True, exist_ok=True)
BB_NAME = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS',
           'F09': 'PatchTST', 'F07a': 'Chronos-2', 'F08': 'TimesFM-2.5', 'C2N': 'Chronos-2 (native)',
           'TFN': 'TimesFM-2.5 (native)', 'AV-P6': 'Combination (P6)', 'F02': 'Local Ridge',
           'F04': 'Clustered LightGBM', 'F07m': 'Chronos-2 (median)'}
DS_NAME = {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN'}
I_BB = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
II_BB = ['C2N', 'TFN']
DSS = ['london', 'ausgrid', 'ssen']
REF_NAME = {'M01': 'Global-CP', 'M03': 'Global-CP + L2', 'M09': 'Global-CP + L1', 'M05': 'ACI', 'AgACI': 'AgACI',
            'M06': 'Conformal PID', 'PID-SC': 'PID with scorecaster', 'M07': 'CQR',
            'CC': 'Conditional Conformal', 'CC+B': 'Conditional Conformal + L2', 'A1+B': 'Level-only L1 + L2'}


def unmatched(d):
    # TimesFM-2.5 emits deciles only: no matched native 90% pair, so its Interface-II 90% rows are excluded
    lev = d['lev'] if 'lev' in d else (d['ratio'].isin(['19:1', '1:19']).map({True: 0.9, False: 0.0}))
    return d[~((d['bb'] == 'TFN') & (lev == 0.9))]


def rd(name, root='base'):
    d = pd.read_csv(RES / 'analysis' / f'{name}_{root}.csv')
    pt = RES / 'analysis' / f'{name}_ptst.csv'
    if root == 'base' and pt.exists():               # PatchTST (F09) cells, same datasets and windows
        d = pd.concat([d, pd.read_csv(pt).assign(root='base')], ignore_index=True)
    return unmatched(d)


def write(name, tex, df):
    (TEX / f'{name}.tex').write_text(tex)
    df.to_csv(CSV / f'{name}.csv', index=False)


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '--'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


# ----------------------------------------------------------------------------------------- point accuracy
def table_point():
    s = pd.read_csv(RES / 'point' / 'point_accuracy.csv')
    bl = [b for b in I_BB if b in set(s.bb)]
    rows, out = [], []
    for b in bl:
        r = [BB_NAME[b]]
        for ds in DSS:
            x = s[(s.ds == ds) & (s.bb == b)]
            r += [f(x.nMSE.iloc[0], 3), f(x.MAE_kWh.iloc[0], 4)] if len(x) else ['--', '--']
            if len(x):
                out.append(dict(ds=ds, bb=b, nMSE=x.nMSE.iloc[0], MAE_kWh=x.MAE_kWh.iloc[0]))
        rows.append(' & '.join(r) + r' \\')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Point accuracy of the Interface-I backbones on test days (mean over unit-windows). nMSE: mean squared error
of the training-standardised series; MAE in kWh per half-hour (SSEN: per active meter). Calibration does not change
point forecasts.}
\label{tab:point}
\small
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{London} & \multicolumn{2}{c}{Ausgrid} & \multicolumn{2}{c}{SSEN} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Backbone & nMSE & MAE & nMSE & MAE & nMSE & MAE \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write('table_point', tex, pd.DataFrame(out))


# ----------------------------------------------------------------------------------------- main results
def table_main(lev=0.9):
    a, c = rd('arms'), rd('contrasts')
    lines, out = [], []
    for ds in DSS:
        lines.append(r'\multicolumn{10}{l}{\textit{' + DS_NAME[ds] + r'}} \\')
        for b in I_BB + II_BB:
            g = a[(a.ds == ds) & (a.bb == b) & (a.lev == lev)].set_index('arm')
            if 'M12' not in g.index:
                continue
            k = c[(c.ds == ds) & (c.bb == b) & (c.lev == lev) & (c.arm == 'M12') & (c.ref == 'M03')].iloc[0]
            p, q = g.loc['M01'], g.loc['M12']
            lines.append(' & '.join([BB_NAME[b], f(p['cov'], 1), f(p.rmsce), f(p.sce, 1), f(p.IS, 3),
                                     f(q['cov'], 1), f(q.rmsce), f(q.sce, 1), f(q.IS, 3),
                                     f'{k.IS:.3f} [{k.IS_lo:.3f}, {k.IS_hi:.3f}]']) + r' \\')
            out.append(dict(ds=ds, bb=b, lev=lev, cov_GCP=p['cov'], rmsce_GCP=p.rmsce, sce_GCP=p.sce, IS_GCP=p.IS,
                            cov_DLAC=q['cov'], rmsce_DLAC=q.rmsce, sce_DLAC=q.sce, IS_DLAC=q.IS,
                            IS_ratio_vs_GCP_L2=k.IS, lo=k.IS_lo, hi=k.IS_hi))
        lines.append(r'\addlinespace')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Absolute calibration at 90\% nominal coverage: Global-CP and DLAC (test days, pooled over windows). Cov:
coverage (\%); RMSCE: individual calibration error (pp); SCE: worst disagreement-decile calibration error (pp); IS:
interval score (standardised units). Last column: IS of DLAC relative to Global-CP + L2 with paired day-block bootstrap
95\% interval. 80\% results: Supplementary Table S3.}
\label{tab:main}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{4}{c}{Global-CP} & \multicolumn{4}{c}{DLAC} & DLAC / Global-CP + L2 \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-10}
Backbone & Cov & RMSCE & SCE & IS & Cov & RMSCE & SCE & IS & IS ratio [95\% CI] \\
\midrule
""" + '\n'.join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    write('table_main', tex, pd.DataFrame(out))


# ----------------------------------------------------------------------------------------- vs baselines
def table_baselines(lev=0.9):
    c = rd('contrasts')
    refs = ['M01', 'M03', 'M09', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B']
    lines, out = [], []
    for ref in refs:
        r = [REF_NAME[ref]]
        for ds in DSS:
            d = c[(c.ds == ds) & (c.lev == lev) & (c.arm == 'M12') & (c.ref == ref) & c.bb.isin(I_BB)]
            if d.empty:
                r += ['--'] * 3
                continue
            better = int((d.IS_hi < 1).sum()); worse = int((d.IS_lo > 1).sum())
            r += [f(100 * (d.IS.median() - 1), 1, True), f(d.sce.median(), 1, True), f'{better}/{worse}/{len(d)}']
            out.append(dict(ref=ref, ds=ds, IS_change_median_pct=100 * (d.IS.median() - 1),
                            dRMSCE_median=d.rmsce.median(), dSCE_median=d.sce.median(), n_better=better,
                            n_worse=worse, n=len(d)))
        lines.append(' & '.join(r) + r' \\')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{DLAC against each comparator at 90\%, Interface-I backbones. $\Delta$IS: median relative change of the
interval score of DLAC (\%; negative favours DLAC); $\Delta$SCE: median change of the worst-decile calibration error
(pp); B/W/n: backbones with the paired 95\% interval of the IS ratio entirely below / above one, out of $n$. Changes in
RMSCE and the 80\% results are in Supplementary Table S4.}
\label{tab:baselines}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lccccccccc}
\toprule
 & \multicolumn{3}{c}{London} & \multicolumn{3}{c}{Ausgrid} & \multicolumn{3}{c}{SSEN} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Comparator & $\Delta$IS & $\Delta$SCE & B/W/n & $\Delta$IS & $\Delta$SCE & B/W/n & $\Delta$IS & $\Delta$SCE & B/W/n \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    write('table_baselines', tex, pd.DataFrame(out))


# ----------------------------------------------------------------------------------------- ablation
def table_ablation(lev=0.9):
    it = pd.concat([rd('interaction'), rd('interaction', 'full')])
    c = rd('contrasts')
    lines, out = [], []
    groups = [('base', 'london', 'London'), ('base', 'ausgrid', 'Ausgrid'), ('base', 'ssen', 'SSEN'),
              ('full', 'london', 'Full London')]
    for root, ds, lab in groups:
        d = it[(it.root == root) & (it.ds == ds) & (it.lev == lev) & it.bb.isin(I_BB + II_BB)]
        dI = d[d.bb.isin(I_BB)]
        neg = int((dI.int_IS_hi < 0).sum()); pos = int((dI.int_IS_lo > 0).sum())
        sf = c[(c.ds == ds) & (c.lev == lev) & c.bb.isin(['F03', 'F07a', 'AV-P6'])] if root == 'base' else None
        sc = loc = '--'
        if sf is not None:
            s1 = sf[(sf.arm == 'S-fitd') & (sf.ref == 'M01')]
            s2 = sf[(sf.arm == 'M09') & (sf.ref == 'S-fitd')]
            if len(s1):
                sc = f(100 * (s1.IS.median() - 1), 1, True) + ' / ' + f(s1.sce.median(), 1, True)
                loc = f(100 * (s2.IS.median() - 1), 1, True) + ' / ' + f(s2.sce.median(), 1, True)
        lines.append(' & '.join([lab, f(dI.int_IS.median(), 2, True),
                                 f'{dI.int_IS.min():+.2f} to {dI.int_IS.max():+.2f}', f'{neg}/{pos}/{len(dI)}',
                                 f(dI.int_rmsce.median(), 2, True), f(dI.int_sce.median(), 2, True), sc, loc])
                     + r' \\')
        out.append(dict(group=lab, int_IS_median=dI.int_IS.median(), int_IS_min=dI.int_IS.min(),
                        int_IS_max=dI.int_IS.max(), n_neg=neg, n_pos=pos, n=len(dI),
                        int_rmsce_median=dI.int_rmsce.median(), int_sce_median=dI.int_sce.median(),
                        scale_only=sc, localisation=loc))
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Complementarity of the two layers and decomposition of Layer 1 (90\%, Interface-I backbones). Interaction
$=\mathrm{L}(\text{DLAC})-\mathrm{L}(\text{L1})-\mathrm{L}(\text{L2})+\mathrm{L}(\text{Global-CP})$ for loss L, from
matched outputs; IS as \% of Global-CP, RMSCE and SCE in pp; negative values mean that the two layers together do
better than the sum of their separate effects. $-$/$+$/$n$: backbones with the paired 95\% interval entirely below
/ above zero. Scale only: conditional scale with the global quantile vs Global-CP; localisation: Global-CP + L1 vs
conditional scale (both $\Delta$IS \% / $\Delta$SCE pp; medians over Global LightGBM, Chronos-2 and the P6
combination, the backbones on which this ablation was run).}
\label{tab:ablation}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{5}{c}{Interaction (DLAC)} & \multicolumn{2}{c}{Layer 1 decomposition} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
Data & IS (median) & IS (range) & $-$/$+$/$n$ & RMSCE & SCE & scale only & + localisation \\
\midrule
""" + '\n'.join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    write('table_ablation', tex, pd.DataFrame(out))


# ----------------------------------------------------------------------------------------- economics
def table_econ():
    e = unmatched(pd.read_csv(RES / 'economics' / 'econ_main.csv'))
    rv = unmatched(pd.read_csv(RES / 'economics' / 'econ_reverse.csv'))
    eu = unmatched(pd.read_csv(RES / 'economics' / 'econ_units.csv'))
    groups = [('base', 'london', 'London'), ('base', 'ausgrid', 'Ausgrid'), ('base', 'ssen', 'SSEN'),
              ('full', 'london', 'Full London')]
    lines, out = [], []
    for root, ds, lab in groups:
        first = True
        for ratio in ['4:1', '9:1', '19:1', '1:19']:
            r = [lab if first else '', ratio]
            for ref in ('M01', 'M03'):
                src = rv if ratio == '1:19' else e
                d = src[(src.root == root) & (src.ds == ds) & (src.ref == ref) & (src.ratio == ratio) &
                        src.bb.isin(I_BB)]
                if d.empty:
                    r += ['--', '--']
                    continue
                b = int((d.cost_ratio_hi < 1).sum()); w = int((d.cost_ratio_lo > 1).sum())
                r += [f(100 * (d.cost_ratio.median() - 1), 1, True), f'{b}/{w}/{len(d)}']
                out.append(dict(group=lab, ratio=ratio, ref=ref, cost_change_median_pct=100 * (d.cost_ratio.median() - 1),
                                n_better=b, n_worse=w, n=len(d)))
            d = e[(e.root == root) & (e.ds == ds) & (e.ref == 'M03') & (e.ratio == ratio) & e.bb.isin(I_BB)]
            u = eu[(eu.root == root) & (eu.ds == ds) & (eu.ref == 'M03') & (eu.ratio == ratio) & eu.bb.isin(I_BB)]
            if ratio == '1:19' or d.empty:
                r += ['--', '--', '--']
            else:
                r += [f(d.d_shortfreq_pp.median(), 2, True), f(1000 * d.d_commit.median(), 2, True),
                      f(100 * u.dl_win_rate.median(), 0)]
            lines.append(' & '.join(r) + r' \\')
            first = False
            if ratio == '1:19' or d.empty:
                continue
            out.append(dict(group=lab, ratio=ratio, ref='M03', d_shortfreq_pp=d.d_shortfreq_pp.median(),
                            d_commit_Wh=1000 * d.d_commit.median(), unit_win_pct=100 * u.dl_win_rate.median()))
        lines.append(r'\addlinespace')
    tex = r"""\begin{table}[!htbp]
\centering
\caption{Expected asymmetric provisioning cost of DLAC (normalised scenario analysis, Interface-I backbones). Cost
ratio $c_u{:}c_o$ with cost-optimal provision at the $c_u/(c_u+c_o)$ quantile: the upper bound of the 60/80/90\%
interval for 4:1/9:1/19:1 and the lower bound of the 90\% interval for 1:19. $\Delta$cost: median relative change
(\%); B/W/n as in Table~\ref{tab:baselines}. $\Delta$short.: change in shortage frequency (pp);
$\Delta$commit: change in mean committed energy (Wh per unit-half-hour; SSEN per meter); units: share of
unit-windows with lower cost (\%). The last three columns are against Global-CP + L2. The 60\% level (4:1) was a sensitivity level run for four of the seven backbones (Global Ridge, Global LightGBM,
Chronos-2, TimesFM-2.5), and not on SSEN. The 1:19 row is computed on the training-standardised scale (pinball loss
of the lower bound); all other rows are in kWh.}
\label{tab:econ}
\small
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llccccccc}
\toprule
 & & \multicolumn{2}{c}{vs Global-CP} & \multicolumn{2}{c}{vs Global-CP + L2} & \multicolumn{3}{c}{vs Global-CP + L2} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}
Data & $c_u{:}c_o$ & $\Delta$cost & B/W/n & $\Delta$cost & B/W/n & $\Delta$short. & $\Delta$commit & units \\
\midrule
""" + '\n'.join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    write('table_econ', tex, pd.DataFrame(out))


if __name__ == '__main__':
    table_point(); table_main(); table_baselines(); table_ablation(); table_econ()
    print('tables written to', TEX)
