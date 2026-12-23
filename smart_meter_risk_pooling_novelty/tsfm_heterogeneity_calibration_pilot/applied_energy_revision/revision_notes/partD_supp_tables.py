"""Review 2, Part D: build supplement tables from Part C outputs and copy moved/added material.
Run from applied_energy_revision/: python revision_notes/partD_supp_tables.py"""
import pathlib, shutil, re
import pandas as pd

A = pathlib.Path(__file__).resolve().parents[1]
T = A / 'manuscript' / 'overleaf' / 'tables'
C = A / 'revision_notes' / 'partC'
OA = A.parent / 'analysis' / 'overload_alert' / 'tables'
NAME = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS', 'F09': 'PatchTST',
        'F07a': 'Chronos-2', 'F08': 'TimesFM-2.5'}
ORDER = list(NAME)
DS = {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN', 'full_london': 'Full London'}

# S13: full economic table (the main-text Table 7 keeps 9:1, 19:1 and 1:19)
src = (T / 'table_econ.tex').read_text()
s = src.replace(r'\label{tab:econ}', r'\label{tab:s-econ}').replace(
    r'\caption{Expected asymmetric provisioning cost of DLAC', r'\caption{All cost ratios: expected asymmetric provisioning cost of DLAC').replace(
    r'B/W/n as in Table~\ref{tab:baselines}', 'B/W/n as in Table~5 of the main text')
(T / 'supp_econ_full.tex').write_text(s)

# S14: C1 worst-group coverage error
w = pd.read_csv(C / 'C1_worst_group_error.csv')
w = w[w.family.isin(['slot', 'weekend'])]
rows = []
for ds in ['london', 'full_london', 'ausgrid', 'ssen']:
    for fam, lab in (('slot', '8 slots'), ('weekend', 'weekday/weekend')):
        x = w[(w.ds == ds) & (w.family == fam)]
        med = x[['Global-CP', 'Global-CP + L1', 'Global-CP + L2', 'DLAC']].median()
        mx = x[['Global-CP', 'Global-CP + L1', 'Global-CP + L2', 'DLAC']].max()
        rows.append(f"{DS[ds]} & {lab} & " + ' & '.join(f'{m:.2f} ({M:.2f})' for m, M in zip(med, mx)) + r' \\')
(T / 'supp_worstgroup.tex').write_text(r"""\begin{table}[!htbp]
\centering
\caption{Worst-group coverage error (pp) at 90\% over partitions that Layer~1 does not use: the eight time-of-day
slots and weekday versus weekend. Entry: median over Interface-I backbones of $\max_g|\text{coverage}_g-90|$, with the
maximum over backbones in parentheses. Test days, pooled over unit-windows. Exploratory analysis added after the
preregistered analysis (review); temperature deciles are not available in the stored outputs.}
\label{tab:s-worstgroup}
\small
\begin{tabular}{llcccc}
\toprule
Data & Partition & Global-CP & Global-CP + L1 & Global-CP + L2 & DLAC \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# S15: C3 pooled vs median unit-level IS ratio
r = pd.read_csv(C / 'C3_robust_is_ratio.csv')
r = r[(r.lev == 0.9) & (r.ref == 'M03')]
lines = []
for ds in ['london', 'ausgrid', 'ssen', 'full_london']:
    x = r[r.ds == ds].set_index('bb')
    for i, b in enumerate([b for b in ORDER if b in x.index]):
        y = x.loc[b]
        lines.append(f"{DS[ds] if i == 0 else ''} & {NAME[b]} & {y.IS:.3f} [{y.IS_lo:.3f}, {y.IS_hi:.3f}] & "
                     f"{y.median_unit_ratio:.3f} & {100 * y.win_rate_unit_window:.0f} \\\\")
    lines.append(r'\addlinespace')
(T / 'supp_robust_ratio.tex').write_text(r"""\begin{table}[!htbp]
\centering
\caption{Pooled and robust IS ratio of DLAC to Global-CP + L2 at 90\%. Pooled: ratio of interval scores summed over
all unit-windows (Table~4 of the main text), with 95\% interval. Median: median over unit-windows of the unit-window
ratio. Win: share of unit-windows with a lower interval score under DLAC (\%). Exploratory analysis added after the
preregistered analysis (review).}
\label{tab:s-robustratio}
\small
\begin{tabular}{llccc}
\toprule
Data & Backbone & Pooled & Median & Win \\
\midrule
""" + '\n'.join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# S16-S19: overload-alert tables (post-confirmatory), copied unchanged apart from the label prefix
for q in ('q95', 'q99'):
    for lev in ('80', '90'):
        t = (OA / f'table_overload_{q}_{lev}.tex').read_text().replace(r'\label{tab:overload', r'\label{tab:s-overload')
        (T / f'supp_overload_{q}_{lev}.tex').write_text(t)
print('ok')
