"""Figure for the DSO flexibility case (post hoc); copy of analysis/overload_alert/scripts/oa_flex_figure.py with panel (a)
re-drawn so that the Global-CP and DLAC curves are distinguishable. Same input data; writes the manuscript PDF and
final_revision/results/figure_09_flexibility.{png,csv}. Style copied from applied_energy_revision/scripts/ae_figures.py."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PILOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(PILOT, 'analysis', 'overload_alert')
OUT = os.path.join(PILOT, 'final_revision', 'results')
FIG = os.path.join(PILOT, 'applied_energy_revision', 'manuscript', 'overleaf', 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
                     'grid.color': '#dddddd', 'pdf.fonttype': 42, 'lines.linewidth': 1.5})
INK, INK2 = '#191919', '#666666'
GCP, L2, DLAC, WORSE = '#8c8c8c', '#00b894', '#257de0', '#f47230'
IF1 = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
BBN = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS', 'F09': 'PatchTST',
       'F07a': 'Chronos-2', 'F08': 'TimesFM-2.5'}
LEV, PRICE, PI0 = 0.9, 'util+avail', 6000

c = pd.read_csv(os.path.join(HERE, 'results', 'flex_cost.csv'))
k = pd.read_csv(os.path.join(HERE, 'results', 'flex_contrasts.csv'))
c = c[(c.lev == LEV) & (c.price == PRICE)]; k = k[(k.lev == LEV) & (k.price == PRICE) & (k.ref == 'Global-CP + L2')]

fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.25]))
# (a) annual cost vs penalty, median over backbones, q95
g = c[c.q == 95].groupby(['pi', 'method']).cost.median().unstack()
na = c[c.q == 95].groupby('pi').never_alert.median()
pis = g.index.values
a = ax[0]
a.plot(pis, na / 1e3, ls='--', color=INK2, lw=1.2, label='Never alert')
a.plot(pis, g['Global-CP'] / 1e3, '-', lw=4.5, color='#c8c8c8', solid_capstyle='round', label='Global-CP', zorder=2)
a.plot(pis, g['DLAC'] / 1e3, 'o-', ms=2.8, lw=1.1, color=DLAC, label='DLAC', zorder=3)
dmax = (g['Global-CP'] - g['DLAC']).abs().max()
a.text(0.97, 0.04, f'Global-CP and DLAC\ndiffer by $\\leq$£{dmax:,.0f}/yr;\nsee (b)', transform=a.transAxes,
       ha='right', va='bottom', fontsize=6, color=INK2)
a.set_xticks([1000, 6000, 10000, 17000]); a.set_xticklabels(['1k', '6k', '10k', '17k'])
a.set_xlabel(r'Overload penalty $\pi$ (\pounds/MWh)'.replace(r'\pounds', '£'))
a.set_ylabel('Expected cost (£k/feeder-yr)')
a.set_title('(a) Value of acting on alerts', loc='left')
a.grid(True, axis='y'); a.legend(frameon=False, loc='upper left')
# (b) DLAC saving vs Global-CP + L2 by penalty, per backbone and median, q95
a = ax[1]
kk = k[k.q == 95]
for bb in IF1:
    s = kk[kk.bb == bb].sort_values('pi')
    a.plot(s.pi, -s['diff'], color='#b9d3f3', lw=0.9, label='Backbones' if bb == IF1[0] else None)
m = kk.groupby('pi')['diff'].median()
a.plot(m.index, -m.values, 'o-', ms=3.2, color=DLAC, lw=1.8, label='Median')
a.axhline(0, color=INK2, lw=0.6)
a.axvline(PI0, color=INK2, lw=0.5, ls=':')
a.set_xticks([1000, 6000, 10000, 17000]); a.set_xticklabels(['1k', '6k', '10k', '17k'])
a.set_xlabel('Overload penalty $\\pi$ (£/MWh)')
a.set_ylabel('Saving vs Global-CP + L2 (£/feeder-yr)')
a.set_title('(b) DLAC saving grows with $\\pi$', loc='left')
a.grid(True, axis='y'); a.legend(frameon=False, loc='upper left')
# (c) per-backbone saving at pi0, q95 and q99, with 95 % intervals
a = ax[2]
order = kk[kk.pi == PI0].sort_values('diff', ascending=False).bb.tolist()
for j, q in enumerate((95, 99)):
    s = k[(k.q == q) & (k.pi == PI0)].set_index('bb').loc[order]
    y = np.arange(len(order)) + (0.17 if q == 95 else -0.17)
    sav, lo, hi = -s['diff'].values, -s.hi.values, -s.lo.values
    col = [DLAC if l > 0 else (WORSE if h < 0 else GCP) for l, h in zip(lo, hi)]
    for yi, sv, l, h, cl in zip(y, sav, lo, hi, col):
        a.plot([l, h], [yi, yi], color=cl, lw=0.9)
        a.plot(sv, yi, 'o' if q == 95 else 's', ms=3.6, color=cl, mec='white', mew=0.4)
a.axvline(0, color=INK2, lw=0.6)
a.set_yticks(np.arange(len(order))); a.set_yticklabels([BBN[b] for b in order])
a.set_xlabel('Saving vs Global-CP + L2 (£/feeder-yr)'); a.set_xlim(-60, 330)
a.set_title('(c) By backbone, $\\pi$ = £6k/MWh', loc='left')
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([], [], marker='o', ls='', color=INK2, ms=3.6, label='q95 threshold'),
                  Line2D([], [], marker='s', ls='', color=INK2, ms=3.6, label='q99 threshold'),
                  Line2D([], [], color=DLAC, label='saving, CI > 0'),
                  Line2D([], [], color=GCP, label='not significant'),
                  Line2D([], [], color=WORSE, label='dearer, CI < 0')],
         frameon=False, loc='lower right', fontsize=6, handlelength=1.4)
a.grid(True, axis='x')
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(FIG, 'figure_09_flexibility.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'figure_09_flexibility.png'), dpi=160, bbox_inches='tight')
pd.concat([g.assign(never_alert=na).reset_index().assign(panel='a'),
           k[['bb', 'q', 'pi', 'diff', 'lo', 'hi', 'rel_pct']].assign(panel='bc')]).to_csv(
    os.path.join(OUT, 'figure_09_flexibility_data.csv'), index=False)
print(g.round(0)); print(na.round(0))
