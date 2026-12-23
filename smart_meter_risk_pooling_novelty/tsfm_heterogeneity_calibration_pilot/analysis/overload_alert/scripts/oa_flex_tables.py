"""Tables for the DSO flexibility case (POST-CONFIRMATORY): main-text table_flex.tex and supplement supp_flex.tex."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF1 = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
BBN = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS', 'F09': 'PatchTST',
       'F07a': 'Chronos-2', 'F08': 'TimesFM-2.5'}
c = pd.read_csv(os.path.join(HERE, 'results', 'flex_cost.csv'))
k = pd.read_csv(os.path.join(HERE, 'results', 'flex_contrasts.csv'))
k['sig'] = np.where(k.hi < 0, -1, np.where(k.lo > 0, 1, 0))
f = lambda x: f"{x:,.0f}"

# main table: 90 %, util+avail, pi = 6000
rows = []
for q in (95, 99):
    for j, bb in enumerate(IF1):
        g = c[(c.bb == bb) & (c.lev == 0.9) & (c.q == q) & (c.price == 'util+avail') & (c.pi == 6000)].set_index('method')
        x = k[(k.bb == bb) & (k.lev == 0.9) & (k.q == q) & (k.price == 'util+avail') & (k.pi == 6000)
              & (k.ref == 'Global-CP + L2')].iloc[0]
        lab = (f"\\multirow{{7}}{{*}}{{q{q}}}" if j == 0 else '')
        rows.append(f"{lab} & {BBN[bb]} & {f(g.never_alert.iloc[0])} & {f(g.loc['Global-CP','cost'])} & "
                    f"{f(g.loc['Global-CP + L2','cost'])} & {f(g.loc['DLAC','cost'])} & "
                    f"{x['diff']:+,.0f} [{x.lo:+,.0f}, {x.hi:+,.0f}] & {x.rel_pct:+.1f}" + r" \\")
    rows.append(r'\midrule')
main = r"""\begin{table}[!htbp]
\centering\scriptsize
\caption{DSO flexibility case (post hoc): expected annual cost per feeder (\pounds) at 90\% nominal coverage, for
flexibility bought at \pounds424/MWh (SSEN 2025/26 average utilisation plus availability payment) and an assumed
penalty of \pounds6{,}000/MWh for unmitigated overload. Never alert: penalty on all overload energy. Last two columns:
DLAC minus Global-CP~+~L2, with paired day-block bootstrap 95\% interval, and relative change (\%). Other penalties,
prices and the 80\% level: Table~\ref{tab:s-flex}.}
\label{tab:flex}
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
$C$ & Backbone & Never alert & Global-CP & Global-CP + L2 & DLAC & DLAC $-$ (GCP + L2) & \% \\
\midrule
""" + '\n'.join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
# supplement: grid summary
rows = []
for pn, plab in (('util+avail', r'\pounds424'), ('util', r'\pounds278')):
    for lev in (0.9, 0.8):
        for q in (95, 99):
            cells = []
            for ref in ('Global-CP', 'Global-CP + L2'):
                for pi in (1000, 3000, 6000, 10000, 17000):
                    x = k[(k.price == pn) & (k.lev == lev) & (k.q == q) & (k.ref == ref) & (k.pi == pi)]
                    cells.append(f"{x.rel_pct.median():+.1f} ({(x.sig < 0).sum()}/{(x.sig > 0).sum()})")
            rows.append(f"{plab} & {int(lev*100)}\\% & q{q} & " + ' & '.join(cells) + r' \\')
supp = r"""\begin{table}[!htbp]
\centering\tiny
\caption{DSO flexibility case (post hoc), full grid. Median over the seven Interface-I backbones of the relative change
in expected annual cost, DLAC vs comparator (\%), and in brackets the number of backbones for which DLAC is
significantly cheaper / dearer (paired day-block bootstrap, 95\%). Columns: penalty $\pi$ for unmitigated overload
(\pounds/MWh, assumed). Price: flexibility price per MWh delivered (\pounds424 utilisation plus availability, \pounds278
utilisation only).}
\label{tab:s-flex}
\setlength{\tabcolsep}{2.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lll*{5}{r}*{5}{r}}
\toprule
 & & & \multicolumn{5}{c}{vs Global-CP} & \multicolumn{5}{c}{vs Global-CP + L2}\\
\cmidrule(lr){4-8}\cmidrule(lr){9-13}
Price & Level & $C$ & 1k & 3k & 6k & 10k & 17k & 1k & 3k & 6k & 10k & 17k\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(os.path.join(HERE, 'results', 'table_flex.tex'), 'w').write(main)
open(os.path.join(HERE, 'results', 'supp_flex.tex'), 'w').write(supp)
print(main); print(supp)
