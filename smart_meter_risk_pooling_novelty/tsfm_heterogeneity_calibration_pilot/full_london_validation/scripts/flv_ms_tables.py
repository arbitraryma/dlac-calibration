"""LaTeX tables for the revised manuscript (full-London section) from the full-London aggregates.
  python full_london_validation/scripts/flv_ms_tables.py -> full_london_validation/manuscript/overleaf/tables/
"""
import os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FV = os.path.join(os.path.dirname(FLV), 'final_validation')
RES = os.path.join(FLV, 'results')
OUT = os.path.join(FLV, 'manuscript', 'overleaf', 'tables')
os.makedirs(OUT, exist_ok=True)


def C(root):
    if root == 'orig200':
        o = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_compare_main.csv'))
        return o[o.group == 'london']
    return pd.read_csv(os.path.join(RES, root, 'tables', 'fv_compare_main.csv'))


def get(Cd, a, b, bb, lev=0.9):
    g = Cd[(Cd.A == a) & (Cd.B_ == b) & (Cd.bb == bb) & (Cd.level == lev)]
    return g.iloc[0] if len(g) else None


def f(r, k='IS_est', mark=True):
    if r is None:
        return '--'
    s = f'{r[k]:.3f}'
    return s + ('$^{*}$' if mark and r.met_any else '')


ROWS = [('F01', 'A'), ('F03', 'A'), ('F05', 'A'), ('F07a', 'A'), ('F08', 'A'), ('AV-P0', 'A'), ('AV-P6', 'A'),
        ('C2N', 'A'), ('TFN', 'A'), ('F06', 'B'), ('AV-P2', 'B'), ('AV-P7', 'B')]
src = {k: C(k) for k in ('orig200', 'cfgA', 'cfgB', 'cfgA_r200', 'cfgB_r200')}
lines = []
for bb, cfg in ROWS:
    full, r200 = src['cfgA' if cfg == 'A' else 'cfgB'], src['cfgA_r200' if cfg == 'A' else 'cfgB_r200']
    a = get(full, 'M12', 'M03', bb)
    lines.append(' & '.join([
        bb + ('$^{\\dagger}$' if cfg == 'B' else ''),
        f(get(src['orig200'], 'M12', 'M03', bb)), f(a), f(get(r200, 'M12', 'M03', bb), mark=False),
        f'{100 * a.sce_est:+.1f}' if a is not None else '--', f'{100 * a.rmsce_est:+.2f}' if a is not None else '--',
        f(get(src['orig200'], 'M12', 'M01', bb)), f(get(full, 'M12', 'M01', bb)),
        f(get(full, 'M12', 'CC+B', bb))]) + r' \\')
    if bb in ('AV-P6', 'TFN'):
        lines.append(r'\midrule')
tex = r"""\begin{table}[!htbp]
\centering
\scriptsize
\caption{Full-population London validation (90\%; 3,957--3,965 households per window, six confirmatory windows;
Config A = persistence temperature). Interval-score ratios of M12 against global conformal + online correction (M03),
global conformal (M01) and conditional conformal + B (CC+B); $^{*}$: preregistered decision rule met (block bootstrap,
$L=7$, $B=2000$, Holm). ``Full on 200'': the full-population calibration scored on the original 200 households
(no SCE, so the rule is not applied). $\Delta$SCE and $\Delta$RMSCE: M12 minus M03, percentage points.
$^{\dagger}$N-HiTS backbones: Config B (realised temperature) only.}
\label{tab:fulllondon}
\setlength{\tabcolsep}{3.4pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{5}{c}{M12 vs M03} & \multicolumn{2}{c}{M12 vs M01} & M12 vs CC+B \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}
Backbone & 200 hh & Full & Full on 200 & $\Delta$SCE & $\Delta$RMSCE & 200 hh & Full & Full \\
\midrule
""" + '\n'.join(lines[:-1] if lines[-1] == r'\midrule' else lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
open(os.path.join(OUT, 'table_full_london.tex'), 'w').write(tex)

# supplement: baselines and ablations counts, full vs 200
rows = []
PRIMARY = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'M09'), ('M12', 'M05'),
             ('M12', 'AgACI'), ('M12', 'M06'), ('M12', 'PID-SC'), ('M12', 'M07'), ('M12', 'CC+B'), ('M14', 'M12')):
    cells = [f'{a} vs {b}']
    for root in ('orig200', 'cfgA', 'cfgB'):
        for lev in (0.9, 0.8):
            g = src[root]
            g = g[(g.A == a) & (g.B_ == b) & (g.level == lev) & g.bb.isin(PRIMARY)]
            cells.append(f'{int(g.met_any.sum())}/{len(g)} ({g.IS_est.median():.3f})' if len(g) else '--')
    rows.append(' & '.join(cells).replace('M05', 'ACI').replace('M06', 'PID').replace('M07', 'CQR') + r' \\')
tex = r"""\begin{table}[!htbp]
\centering
\scriptsize
\caption{Full-population London: backbones meeting the preregistered rule out of the seven primary point-forecast
backbones, with the median interval-score ratio in brackets; original 200-household study vs full population under
Config A (persistence temperature) and Config B (realised temperature, as in the original study).}
\label{tab:fulllondon_counts}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{200 households (B)} & \multicolumn{2}{c}{Full, Config A} & \multicolumn{2}{c}{Full, Config B} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Contrast & 90\% & 80\% & 90\% & 80\% & 90\% & 80\% \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
open(os.path.join(OUT, 'table_full_london_counts.tex'), 'w').write(tex)

# supplement: point accuracy
pa = pd.read_csv(os.path.join(RES, 'cfgA', 'point', 'extra_comparisons.csv'))
pb = pd.read_csv(os.path.join(RES, 'cfgB', 'point', 'extra_comparisons.csv'))
keep = ['(1) AdaptV(P0) vs best conventional single (val-selected)', '(2) AdaptV(P2) vs AdaptV(P0)',
        '(3) AdaptV(P6) vs AdaptV(P0)', '(5) AdaptV(P7) vs AdaptV(P6)', '(6b) AdaptV(P3) vs TimesFM-2.5',
        '(7a) AdaptV(P6) vs Chronos-2 quantile-average', '(8a) AdaptV(P6) vs TimesFM-2.5']
rows = []
for k in keep:
    ra = pa[pa.comparison == k]; rb = pb[pb.comparison == k]
    fa = f'{ra.ratio.iloc[0]:.4f} [{ra.basic_lo.iloc[0]:.4f}, {ra.basic_hi.iloc[0]:.4f}]' if len(ra) else '--'
    fb = f'{rb.ratio.iloc[0]:.4f} [{rb.basic_lo.iloc[0]:.4f}, {rb.basic_hi.iloc[0]:.4f}]' if len(rb) else '--'
    wa = f'{ra.hh_win_rate.iloc[0]:.2f}' if len(ra) else '--'
    rows.append(f'{k.split(") ", 1)[1]} & {fa} & {wa} & {fb}' + r' \\')
tex = r"""\begin{table}[!htbp]
\centering
\scriptsize
\caption{Full-population London point accuracy: ratio of mean household nMSE (first vs second forecast; geometric
mean over six windows; 95\% basic block-bootstrap interval) and household win rate. P0: five conventional candidates;
P2: P0 + two N-HiTS; P3: Chronos-2 + TimesFM-2.5; P6: P0 + P3; P7: P6 + N-HiTS (N-HiTS in Config B only).}
\label{tab:fulllondon_point}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{lccc}
\toprule
Comparison & Config A & household win rate (A) & Config B \\
\midrule
""" + '\n'.join(rows).replace('_', r'\_') + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
open(os.path.join(OUT, 'table_full_london_point.tex'), 'w').write(tex)
print('ok')
