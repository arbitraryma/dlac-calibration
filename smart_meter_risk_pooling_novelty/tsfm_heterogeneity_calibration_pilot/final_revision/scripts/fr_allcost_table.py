"""Supplementary table: expected annual flexibility cost (GBP per feeder and year) of every priced pipeline under the
fixed-risk policy A (101 pipelines) and the cost-sensitive policy B (47 pipelines), q95 threshold, GBP 424/MWh,
five penalties. Re-tabulation of final_revision/results/flex_all_cost.csv only (no new run).
Usage: python fr_allcost_table.py <output .tex>
"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HERE, 'final_revision', 'results')
SRC = {'C2N': 'Chronos-2 native', 'TFN': 'TimesFM-2.5 native', 'F01': 'Global Ridge', 'F03': 'Global LightGBM',
       'F05': 'Local LightGBM', 'F06': 'N-HiTS', 'F09': 'PatchTST', 'F07a': 'Chronos-2 point',
       'F08': 'TimesFM-2.5 point'}
CAL = {'M00': 'uncalibrated', 'M01': 'Global-CP', 'M03': 'Global-CP + L2', 'M04': 'Native + L2', 'M09': 'Global-CP + L1',
       'M12': 'DLAC', 'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'Conformal PID', 'PID-SC': 'PID with scorecaster',
       'M07': 'CQR', 'M07+B': 'CQR + L2', 'CC': 'Conditional Conformal', 'CC+B': 'Conditional Conformal + L2'}
PIS = [1000, 3000, 6000, 10000, 17000]


def main(out, fname='flex_all_cost.csv'):
    full = fname.endswith('_full.csv')
    c = pd.read_csv(os.path.join(RES, fname))
    c = c[(c.q == 95) & (c.price == 'util+avail')]
    a = c[(c.policy == 'A_fixed') & (c.lev == 0.9)].pivot_table(index=['bb', 'method'], columns='pi', values='cost')
    b = c[c.policy == 'B_cost_sensitive'].pivot_table(index=['bb', 'method'], columns='pi', values='cost')
    idx = a.index.union(b.index)
    na = c.groupby('pi').never_alert.first()
    cheapA = {p: a[p].min() for p in PIS}
    cheapB = {p: b[p].min() for p in PIS}
    rows = []
    for bb in SRC:
        for m in CAL:
            if (bb, m) not in idx:
                continue
            cells = []
            for t, ch in ((a, cheapA), (b, cheapB)):
                for p in PIS:
                    v = t[p].get((bb, m), float('nan')) if (bb, m) in t.index else float('nan')
                    if pd.isna(v):
                        cells.append('--')
                    else:
                        s = f'{v:,.0f}'.replace(',', '{,}')
                        cells.append(rf'\textbf{{{s}}}' if v <= ch[p] + 1 else s)
            rows.append(f'{SRC[bb]} & {CAL[m]} & ' + ' & '.join(cells) + r' \\')
        rows.append(r'\addlinespace')
    nav = ' & '.join(f'{na[p]:,.0f}'.replace(',', '{,}') for p in PIS)
    rows.append(r'Never alert & & ' + nav + ' & ' + nav + r' \\')
    head = (r'\toprule' '\n'
            r' & & \multicolumn{5}{c}{Policy A (fixed risk), $\pi$ (\pounds/MWh)} & '
            r'\multicolumn{5}{c}{Policy B (cost-sensitive), $\pi$ (\pounds/MWh)} \\' '\n'
            r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}' '\n'
            r'Forecast source & Calibrator & 1k & 3k & 6k & 10k & 17k & 1k & 3k & 6k & 10k & 17k \\' '\n'
            r'\midrule')
    cap = (r'Expected cost of every priced flexibility pipeline (post hoc), \pounds\ per feeder and year, q95 threshold, '
           r'\pounds424/MWh, 300 SSEN feeders. ' +
           (rf'All {len(idx)} pipelines are priced under both policies. ' if full else
            rf'Policy A was priced for all {len(a)} stored pipelines, policy B for {len(b)} of them '
            r'(--: not run under that policy). ') + r'Bold: within \pounds1 of the lowest unrounded cost under that policy and penalty (treated as tied).')
    tex = (r'{\setlength{\tabcolsep}{2.5pt}\scriptsize' '\n'
           r'\begin{longtable}{llrrrrrrrrrr}' '\n'
           rf'\caption{{{cap}}}\label{{tab:s-allcost}}\\' '\n' + head + '\n' r'\endfirsthead' '\n'
           r'\multicolumn{12}{l}{\emph{Table~\thetable, continued}}\\' '\n' + head + '\n' r'\endhead' '\n'
           r'\bottomrule' '\n' r'\endlastfoot' '\n' + '\n'.join(rows) + '\n' r'\end{longtable}}' '\n')
    open(out, 'w').write(tex)
    print('A pipelines', len(a), 'B pipelines', len(b), 'rows', len(idx))


if __name__ == '__main__':
    main(sys.argv[1], *sys.argv[2:3])
