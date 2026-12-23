"""Calibration-efficiency frontier: interval score (relative to the best compatible pipeline) vs individual calibration
error (RMSCE), 90 % nominal, three data sets. Input: final_revision/results/pipelines_0.9.csv (fr_native.py).
Output: manuscript figure figures/figure_07_frontier.pdf + final_revision/results/figure_frontier_data.csv
Pareto set: pipelines not dominated on (IS, RMSCE) within the data set (both lower is better).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HERE, 'final_revision', 'results')
FIG = os.path.join(HERE, 'applied_energy_revision', 'manuscript', 'overleaf', 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 6.3, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
                     'grid.color': '#dddddd', 'pdf.fonttype': 42})
INK, INK2 = '#191919', '#666666'
CAL_COL = {'M00': '#191919', 'M01': '#8c8c8c', 'M03': '#00b894', 'M09': '#f47230', 'M12': '#257de0',
           'M07': '#8e5cc2', 'M07+B': '#b8860b', 'CC+B': '#c2455c'}
CAL_NAME = {'M00': 'Native (uncalibrated)', 'M01': 'Global-CP', 'M03': 'Global-CP + L2', 'M09': 'Global-CP + L1',
            'M12': 'DLAC', 'M07': 'CQR', 'M07+B': 'CQR + L2', 'CC+B': 'Conditional CP + L2'}
FAM = {'C2N': ('Chronos-2 native quantiles', 'o'), 'F07a': ('Chronos-2 point forecast', 's'),
       'TFN': ('TimesFM-2.5 native quantiles', '^'), 'F08': ('TimesFM-2.5 point forecast', 'v'),
       'F03': ('Global LightGBM', 'D'), 'F01': ('Global Ridge', 'P'), 'F06': ('N-HiTS', 'X')}
DS_NAME = {'london': 'London households', 'ausgrid': 'Ausgrid households', 'ssen': 'SSEN LV feeders'}


def pareto(df):
    v = df[['IS', 'rmsce']].values
    keep = []
    for i in range(len(v)):
        dom = ((v[:, 0] <= v[i, 0]) & (v[:, 1] <= v[i, 1]) & ((v[:, 0] < v[i, 0]) | (v[:, 1] < v[i, 1]))).any()
        keep.append(not dom)
    return np.array(keep)


def main():
    p = pd.read_csv(os.path.join(RES, 'pipelines_0.9.csv'))
    p = p[p.compatible]
    p['pareto'] = False
    for ds, g in p.groupby('ds'):
        p.loc[g.index, 'pareto'] = pareto(g)
    p.to_csv(os.path.join(RES, 'figure_frontier_data.csv'), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.9), sharey=True)
    for ax, ds in zip(axs, ('london', 'ausgrid', 'ssen')):
        g = p[p.ds == ds].sort_values('IS')
        f = g[g.pareto].sort_values('IS')
        ax.plot(f.IS_vs_best_pct, f.rmsce, color=INK2, lw=0.7, ls=':', zorder=1)
        for _, r in g.iterrows():
            ax.scatter(r.IS_vs_best_pct, r.rmsce, s=62 if r.pareto else 42, marker=FAM[r.bb][1],
                       color=CAL_COL[r.method], edgecolor='white' if not r.pareto else INK, linewidth=0.8 if r.pareto else 0.5,
                       zorder=3 if r.pareto else 2)
        ax.set_title(DS_NAME[ds])
        ax.set_xlabel('Interval score above best pipeline (%)')
        ax.grid(True)
        ax.set_xscale('symlog', linthresh=1, linscale=0.8)
        ax.set_xlim(-0.3, max(30, g.IS_vs_best_pct.max() * 1.15))
        ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(['0', '0.5', '1', '2', '5', '10', '20'])
        ax.set_ylim(0.9, 5.2 if ds != 'ssen' else 5.2)
    axs[0].set_ylabel('Individual calibration error (pp)')
    h1 = [Line2D([], [], ls='', marker='o', color=c, label=CAL_NAME[m], ms=6) for m, c in CAL_COL.items()]
    h2 = [Line2D([], [], ls='', marker=mk, color=INK2, label=n, ms=6) for n, mk in FAM.values()]
    l1 = fig.legend(handles=h1, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.12),
                    columnspacing=0.9, handletextpad=0.15, title='Calibration (colour)', title_fontsize=6.8)
    fig.legend(handles=h2, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01),
               columnspacing=0.9, handletextpad=0.15, title='Forecast source (marker)', title_fontsize=6.8)
    fig.add_artist(l1)
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(os.path.join(FIG, 'figure_07_frontier.pdf'))
    fig.savefig(os.path.join(RES, 'figure_07_frontier.png'), dpi=200)
    print(p[p.pareto][['ds', 'pipeline', 'IS', 'IS_vs_best_pct', 'rmsce', 'sce_d']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
