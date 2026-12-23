"""Figures 1-8 of the revised manuscript (vector PDF) plus the exact plotted data (CSV) in manuscript/figure_data.

Inputs: results/analysis/*, results/economics/*, results/figdata/*, results/failure/*, results/point/*,
        ../full_london_validation/tables/T18b, T19 (measured runtimes and nested-N results).
Run:    python applied_energy_revision/scripts/ae_figures.py      (from the pilot directory or anywhere)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIG = ROOT / 'manuscript' / 'overleaf' / 'figures'
DAT = ROOT / 'manuscript' / 'figure_data'
FLV = ROOT.parent / 'full_london_validation' / 'tables'
for p in (FIG, DAT):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
                     'grid.color': '#dddddd', 'pdf.fonttype': 42, 'lines.linewidth': 1.5})
INK, INK2 = '#191919', '#666666'
ARM_COL = {'M01': '#8c8c8c', 'M09': '#f47230', 'M03': '#00b894', 'M12': '#257de0'}
ARM_NAME = {'M01': 'Global-CP', 'M09': 'Global-CP + L1', 'M03': 'Global-CP + L2', 'M12': 'DLAC',
            'M00': 'Native', 'M04': 'Native + L2'}
DS_NAME = {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN feeders'}
DS_COL = {'london': '#257de0', 'ausgrid': '#f47230', 'ssen': '#00b894'}
BB_NAME = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS',
           'F09': 'PatchTST', 'F07a': 'Chronos-2', 'F08': 'TimesFM-2.5', 'C2N': 'Chronos-2 (native)',
           'TFN': 'TimesFM-2.5 (native)', 'AV-P6': 'Combination'}
MAIN_BB = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
DSS = ['london', 'ausgrid', 'ssen']


def save(fig, name, data=None):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    if data is not None:
        data.to_csv(DAT / f'{name}.csv', index=False)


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


def bbs(df):
    return [b for b in MAIN_BB if b in set(df.bb)]


# ---------------------------------------------------------------------------------------------------- Figure 1
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=INK2,
                                    lw=0.6))
        ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='top', fontsize=8, weight='bold', color=INK)
        ax.text(x + w / 2, y + h - 7.6, body, ha='center', va='top', fontsize=6.3, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=INK2))

    box(0.5, 13, 15, 22, 'Backbone', 'Interface I: point\nforecast $\\hat y$\n\nInterface II: native\nquantile pair\n'
        '$[\\hat Q(\\alpha/2),\\hat Q(1-\\alpha/2)]$', '#f4f4f4')
    box(20.5, 13, 17, 22, 'Global CP', 'scale $\\hat\\sigma$, signed\none-sided scores\n\nleave-one-unit-out\n'
        'cross-unit rolling\nquantile $q^\\pm$', '#eeeeee')
    box(42.5, 13, 21, 22, 'Layer 1 (state)', 'state $z$: level,\ndisagreement,\nnative width\n'
        '(i) conditional scale $\\hat\\sigma^{L1}(z)$\n(ii) kernel-localised\nquantile $q^\\pm(z)$', '#fde3d4')
    box(68.5, 13, 17, 22, 'Layer 2 (unit)', 'offsets $\\theta^\\pm_i$ per\nunit and tail\n\n'
        '$\\theta\\leftarrow\\theta+\\eta(m-\\alpha/2)$\none-day feedback', '#d0f1e9')
    ax.text(94.5, 26.5, 'DLAC\ninterval\n$[\\ell,u]$', ha='center', va='center', fontsize=8, weight='bold',
            color='#1d5fa8')
    for x0, x1 in ((16.3, 19.7), (38.3, 41.7), (64.3, 67.7), (86.3, 90.2)):
        arrow(x0, 24, x1, 24)
    ax.text(50, 5.5, 'cross-unit pooling (population information)  $\\rightarrow$  state adaptation (when)  '
            '$\\rightarrow$  individual adaptation (who)', ha='center', fontsize=7, color=INK2)
    ax.text(94.5, 15.5, 'upper bound =\nprovision $a$', ha='center', va='center', fontsize=6.4, color=INK2)
    ax.annotate('', xy=(77, 11.2), xytext=(94.5, 11.2), arrowprops=dict(arrowstyle='-|>', lw=0.6, color=INK2,
                                                                         ls='--'))
    ax.text(85.8, 8.4, 'metered outcomes (day $k$)', ha='center', fontsize=6.2, color=INK2)
    save(fig, 'figure_01_framework')


# ---------------------------------------------------------------------------------------------------- Figure 2
def fig2(strata, units, bb='F03', lev=0.9):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.25]))
    arms = rd('arms')
    rows = []
    for j, ds in enumerate(DSS):
        a = arms[(arms.ds == ds) & (arms.bb == bb) & (arms.lev == lev) & (arms.arm == 'M01')].iloc[0]
        rows.append(dict(panel='a', ds=ds, x=j, value=a['cov']))
        ax[0].plot(j, a['cov'], 'o', ms=6, color=DS_COL[ds])
        ax[0].text(j + 0.12, a['cov'], f"{a['cov']:.1f}", va='center', fontsize=6.5, color=INK)
    ax[0].axhline(100 * lev, color=INK, lw=0.7, ls='--')
    ax[0].set_ylim(80, 96); ax[0].set_xlim(-0.5, 2.6); ax[0].set_xticks(range(3)); ax[0].set_xticklabels([DS_NAME[d].split()[0] for d in DSS])
    ax[0].set_ylabel('coverage (%)'); ax[0].set_title('(a) population coverage', loc='left')
    for ds in DSS:
        s = strata[(strata.ds == ds) & (strata.bb == bb) & (strata.lev == lev) & (strata.method == 'M01') &
                   (strata.family == 'd')].sort_values('bin')
        ax[1].plot(s.bin + 1, s.coverage, marker='o', ms=3.2, color=DS_COL[ds], label=DS_NAME[ds])
        rows += [dict(panel='b', ds=ds, x=int(b) + 1, value=v) for b, v in zip(s.bin, s.coverage)]
    ax[1].axhline(100 * lev, color=INK, lw=0.7, ls='--')
    ax[1].set_xlabel('cross-model disagreement decile'); ax[1].set_ylabel('coverage (%)')
    ax[1].set_title('(b) coverage by forecast-time state', loc='left'); ax[1].set_xticks(range(1, 11))
    ax[1].legend(frameon=False, loc='lower left')
    for j, ds in enumerate(DSS):
        u = units[(units.ds == ds) & (units.bb == bb) & (units.lev == lev) & (units.method == 'M01')].coverage
        q = np.percentile(u, [5, 25, 50, 75, 95])
        ax[2].plot([j, j], [q[0], q[4]], color=DS_COL[ds], lw=1)
        ax[2].add_patch(plt.Rectangle((j - 0.18, q[1]), 0.36, q[3] - q[1], fc=DS_COL[ds], ec='white', lw=0.5))
        ax[2].plot([j - 0.18, j + 0.18], [q[2], q[2]], color='white', lw=1.2)
        rows += [dict(panel='c', ds=ds, x=p, value=v) for p, v in zip((5, 25, 50, 75, 95), q)]
    ax[2].axhline(100 * lev, color=INK, lw=0.7, ls='--')
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([DS_NAME[d].split()[0] for d in DSS])
    ax[2].set_ylabel('unit coverage (%)'); ax[2].set_title('(c) coverage across units (5-95th pct.)', loc='left')
    for a in ax:
        a.grid(axis='y')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'figure_02_global_limits', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 3
def fig3(lev=0.9):
    c = rd('contrasts')
    c = c[(c.lev == lev) & (c.ref == 'M01') & c.arm.isin(['M09', 'M03', 'M12'])]
    fig, ax = plt.subplots(3, 3, figsize=(7.0, 5.4), sharex='col')
    mets = [('IS', 'IS ratio vs Global-CP', True), ('rmsce', '$\\Delta$RMSCE (pp)', False),
            ('sce', '$\\Delta$SCE$_{\\max}$ (pp)', False)]
    rows = []
    for i, ds in enumerate(DSS):
        d = c[c.ds == ds]
        bl = bbs(d) + [b for b in ('C2N', 'TFN') if b in set(d.bb)]
        for j, (m, lab, ratio) in enumerate(mets):
            a = ax[i, j]
            for k, arm in enumerate(['M09', 'M03', 'M12']):
                y = np.arange(len(bl)) + (k - 1) * 0.24
                r = d[d.arm == arm].set_index('bb').reindex(bl)
                lo, hi = r[m + '_plo'], r[m + '_phi']          # percentile intervals (plotting)
                a.errorbar(r[m], y, xerr=[(r[m] - lo).clip(lower=0), (hi - r[m]).clip(lower=0)], fmt='o', ms=3.4, color=ARM_COL[arm], lw=0.8,
                           capsize=0, label=ARM_NAME[arm] if (i == 0 and j == 0) else None)
                rows += [dict(ds=ds, metric=m, arm=arm, bb=b, est=e, lo=l, hi=h)
                         for b, e, l, h in zip(bl, r[m], lo, hi)]
            a.axvline(1.0 if ratio else 0.0, color=INK, lw=0.7, ls='--')
            a.set_yticks(range(len(bl)))
            a.set_yticklabels([BB_NAME[b] for b in bl] if j == 0 else [])
            a.invert_yaxis(); a.grid(axis='x')
            if i == 0:
                a.set_title(lab)
            if j == 0:
                a.set_ylabel(DS_NAME[ds], fontsize=8.5, weight='bold')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.8, h_pad=0.8)
    save(fig, 'figure_03_four_arm', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 4
def fig4(strata, lev=0.9, bbs_=('F03', 'F08')):
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.8), sharey=True, sharex=True)
    rows = []
    for i, bb in enumerate(bbs_):
        for j, ds in enumerate(DSS):
            a = ax[i, j]
            for arm in ['M01', 'M09', 'M03', 'M12']:
                s = strata[(strata.ds == ds) & (strata.bb == bb) & (strata.lev == lev) & (strata.method == arm) &
                           (strata.family == 'd')].sort_values('bin')
                a.plot(s.bin + 1, s.coverage, marker='o', ms=2.6, color=ARM_COL[arm], label=ARM_NAME[arm],
                       lw=1.6 if arm == 'M12' else 1.1)
                rows += [dict(bb=bb, ds=ds, arm=arm, decile=int(b) + 1, coverage=v)
                         for b, v in zip(s.bin, s.coverage)]
            a.axhline(100 * lev, color=INK, lw=0.7, ls='--')
            a.grid(axis='y'); a.set_xticks([1, 4, 7, 10])
            if i == 0:
                a.set_title(DS_NAME[ds])
            if j == 0:
                a.set_ylabel(f'{BB_NAME[bb]}\ncoverage (%)')
            if i == 1:
                a.set_xlabel('disagreement decile')
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.53, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, 'figure_04_state_coverage', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 5
def fig5(units, lev=0.9):
    h = pd.concat([rd('hetero'), rd('hetero', 'full')])
    h = h[(h.lev == lev) & (h.arm == 'M12') & (h.ref == 'M03')]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    rows = []
    # (a) unit coverage distributions, four arms, Global LightGBM, three datasets
    for j, ds in enumerate(DSS):
        for k, arm in enumerate(['M01', 'M09', 'M03', 'M12']):
            u = units[(units.ds == ds) & (units.bb == 'F03') & (units.lev == lev) & (units.method == arm)].coverage
            q = np.percentile(u, [5, 25, 50, 75, 95]); x = j + (k - 1.5) * 0.2
            ax[0].plot([x, x], [q[0], q[4]], color=ARM_COL[arm], lw=0.9)
            ax[0].add_patch(plt.Rectangle((x - 0.08, q[1]), 0.16, q[3] - q[1], fc=ARM_COL[arm], ec='white', lw=0.4,
                                          label=ARM_NAME[arm] if j == 0 else None))
            rows += [dict(panel='a', ds=ds, arm=arm, stat=f'p{p}', value=v) for p, v in zip((5, 25, 50, 75, 95), q)]
    ax[0].axhline(100 * lev, color=INK, lw=0.7, ls='--'); ax[0].set_xlim(-0.6, 2.6)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([DS_NAME[d].split()[0] for d in DSS])
    ax[0].set_ylabel('unit coverage (%)'); ax[0].set_title('(a) coverage across units, Global LightGBM', loc='left')
    ax[0].grid(axis='y')
    # (b) distribution of unit-window relative IS change, DLAC vs Global-CP + L2
    groups = [('base', ds) for ds in DSS] + [('full', 'london')]
    lab = {('base', 'london'): 'London', ('base', 'ausgrid'): 'Ausgrid', ('base', 'ssen'): 'SSEN',
           ('full', 'london'): 'Full London'}
    bl = [b for b in MAIN_BB if b in set(h.bb)]
    for g_i, g in enumerate(groups):
        d = h[(h.root == g[0]) & (h.ds == g[1])].set_index('bb').reindex(bl)
        y = np.arange(len(bl)) + (g_i - 1.5) * 0.18
        col = list(DS_COL.values())[g_i] if g_i < 3 else '#6a4ce2'
        ax[1].errorbar(100 * d.median_rel, y, xerr=[100 * (d.median_rel - d.q05_rel), 100 * (d.q95_rel - d.median_rel)],
                       fmt='o', ms=2.8, lw=0.7, color=col, label=lab[g])
        ax[2].plot(100 * d.win_rate_unit_window, y, 'o', ms=3.2, color=col)
        rows += [dict(panel='bc', group=lab[g], bb=b, median_rel=m, q05=a, q95=c, win_rate=w)
                 for b, m, a, c, w in zip(bl, d.median_rel, d.q05_rel, d.q95_rel, d.win_rate_unit_window)]
    for a in ax[1:]:
        a.set_yticks(range(len(bl))); a.invert_yaxis(); a.grid(axis='x')
    ax[1].set_yticklabels([BB_NAME[b] for b in bl]); ax[2].set_yticklabels([])
    ax[1].axvline(0, color=INK, lw=0.7, ls='--'); ax[2].axvline(50, color=INK, lw=0.7, ls='--')
    ax[1].set_xlabel('unit IS change (%), median, 5-95th'); ax[2].set_xlabel('unit-windows improved (%)')
    ax[1].set_title('(b) DLAC vs Global-CP + L2', loc='left'); ax[2].set_title('(c) win rate', loc='left')
    h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper center', ncol=8, frameon=False, fontsize=6.2,
               bbox_to_anchor=(0.5, 1.05), columnspacing=0.9, handletextpad=0.3)
    ax[0].set_title('(a) unit coverage, Global LightGBM', loc='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6)
    save(fig, 'figure_05_heterogeneity', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 6
def fig6(lev=0.8):
    a = rd('arms')
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
    rows = []
    sets = [('F07a', 'M01', 'I'), ('F07a', 'M12', 'I'), ('C2N', 'M00', 'II'), ('C2N', 'M04', 'II'),
            ('C2N', 'M01', 'II'), ('C2N', 'M12', 'II'), ('F08', 'M01', 'I'), ('F08', 'M12', 'I'), ('TFN', 'M00', 'II'),
            ('TFN', 'M04', 'II'), ('TFN', 'M01', 'II'), ('TFN', 'M12', 'II')]
    labels = [f"{'Chronos-2' if b in ('F07a', 'C2N') else 'TimesFM-2.5'} {itf}: {ARM_NAME[m]}" for b, m, itf in sets]
    col = {'M00': '#ec4647', 'M04': '#ee7fac', 'M01': ARM_COL['M01'], 'M12': ARM_COL['M12']}
    for j, (met, lab) in enumerate([('IS', 'interval score (std. units)'), ('rmsce', 'RMSCE (pp)'),
                                    ('sce', 'SCE$_{\\max}$ (pp)')]):
        for i, ds in enumerate(DSS):
            for k, (b, m, itf) in enumerate(sets):
                r = a[(a.ds == ds) & (a.bb == b) & (a.lev == lev) & (a.arm == m)]
                if r.empty:
                    continue
                v = float(r[met].iloc[0]); y = k + (i - 1) * 0.25
                ax[j].plot(v, y, ['o', 's', '^'][i], ms=3.3, color=col[m], mfc=col[m] if itf == 'II' else 'white')
                rows.append(dict(metric=met, ds=ds, bb=b, arm=m, interface=itf, value=v))
        ax[j].set_yticks(range(len(sets))); ax[j].invert_yaxis(); ax[j].grid(axis='x')
        ax[j].set_yticklabels(labels if j == 0 else []); ax[j].set_title(lab)
        for yy in (5.5,):
            ax[j].axhline(yy, color='#cccccc', lw=0.6)
    hs = [plt.Line2D([], [], marker=mk, ls='', color=INK2, ms=3.5, label=DS_NAME[d]) for mk, d in zip('os^', DSS)]
    fig.legend(handles=hs, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.5)
    save(fig, 'figure_06_foundation_models', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 7
def fig7():
    e = unmatched(pd.read_csv(RES / 'economics' / 'econ_main.csv'))
    rv = unmatched(pd.read_csv(RES / 'economics' / 'econ_reverse.csv'))
    eu = unmatched(pd.read_csv(RES / 'economics' / 'econ_units.csv'))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1.35, 1]))
    rows = []
    order = ['4:1', '9:1', '19:1', '1:19']
    groups = [('base', 'london'), ('base', 'ausgrid'), ('base', 'ssen'), ('full', 'london')]
    gl = ['London', 'Ausgrid', 'SSEN', 'Full London']
    gc = [DS_COL['london'], DS_COL['ausgrid'], DS_COL['ssen'], '#6a4ce2']
    for j, ref in enumerate(['M01', 'M03']):
        a = ax[j]
        for g_i, (root, ds) in enumerate(groups):
            for o_i, ratio in enumerate(order):
                src = rv if ratio == '1:19' else e
                d = src[(src.root == root) & (src.ds == ds) & (src.ref == ref) & (src.ratio == ratio) &
                        src.bb.isin(MAIN_BB + ['C2N', 'TFN'])]
                if d.empty:
                    continue
                x = o_i + (g_i - 1.5) * 0.17
                v = 100 * (d.cost_ratio - 1)
                a.plot(np.full(len(v), x), v, 'o', ms=2.0, color=gc[g_i], alpha=0.45, mew=0)
                a.plot([x - 0.07, x + 0.07], [v.median()] * 2, color=gc[g_i], lw=2.0,
                       label=gl[g_i] if o_i == 1 else None)
                rows += [dict(ref=ref, group=gl[g_i], ratio=ratio, bb=b, cost_change_pct=float(c))
                         for b, c in zip(d.bb, v)]
        a.axhline(0, color=INK, lw=0.7, ls='--'); a.grid(axis='y')
        a.set_xticks(range(4)); a.set_xticklabels([f'{o}\n({q})' for o, q in zip(order, ['q0.8', 'q0.9', 'q0.95',
                                                                                         'q0.05'])])
        a.set_title(f'({"ab"[j]}) DLAC cost vs {ARM_NAME[ref]}', loc='left')
    ax[0].set_ylabel('expected cost change (%)'); ax[0].legend(frameon=False, fontsize=6.2, loc='lower left')
    fig.text(0.37, -0.01, 'shortage : surplus cost ratio (cost-optimal provision quantile)', ha='center', fontsize=8)
    for g_i, (root, ds) in enumerate(groups):
        d = eu[(eu.root == root) & (eu.ds == ds) & (eu.ref == 'M03') & (eu.lev == 0.9) & eu.bb.isin(MAIN_BB)]
        d = d.set_index('bb').reindex([b for b in MAIN_BB if b in set(d.bb)])
        ax[2].plot(100 * d.dl_win_rate, np.arange(len(d)) + (g_i - 1.5) * 0.17, 'o', ms=3, color=gc[g_i])
        rows += [dict(ref='M03', group=gl[g_i], ratio='19:1', bb=b, unit_win_rate=float(w))
                 for b, w in zip(d.index, d.dl_win_rate)]
    bl = [b for b in MAIN_BB if b in set(eu.bb)]
    ax[2].set_yticks(range(len(bl))); ax[2].set_yticklabels([BB_NAME[b] for b in bl]); ax[2].invert_yaxis()
    ax[2].axvline(50, color=INK, lw=0.7, ls='--'); ax[2].grid(axis='x')
    ax[2].set_xlabel('units with lower cost (%)'); ax[2].set_title('(c) 19:1, vs Global-CP + L2', loc='left')
    fig.tight_layout(w_pad=0.6)
    save(fig, 'figure_07_economics', pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- Figure 8
def fig8():
    c = pd.concat([rd('contrasts'), rd('contrasts', 'full')])
    c = c[(c.lev == 0.9) & (c.arm == 'M12') & (c.ref == 'M03')]
    sens = pd.read_csv(RES / 'failure' / 'full_london_exclusion_sensitivity.csv')
    sens = sens[(sens.lev == 0.9) & (sens.arm == 'M12') & (sens.ref == 'M03') &
                (sens.scenario == 'S1_excl_MAC002612_w0')].set_index('bb').IS_ratio
    t19 = pd.read_csv(FLV / 'T19_nested_n.csv')
    t18 = pd.read_csv(FLV / 'T18b_runtime_components.csv')
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    rows = []
    bl = [b for b in MAIN_BB + ['C2N', 'TFN'] if b in set(c.bb)]
    for g_i, (root, ds, lab, col) in enumerate([('base', 'london', 'London (200)', DS_COL['london']),
                                                 ('full', 'london', 'Full London (~3,960)', '#6a4ce2'),
                                                 ('base', 'ssen', 'SSEN (external)', DS_COL['ssen'])]):
        d = c[(c.root == root) & (c.ds == ds)].set_index('bb').reindex(bl)
        y = np.arange(len(bl)) + (g_i - 1) * 0.24
        ax[0].errorbar(d.IS, y, xerr=[(d.IS - d.IS_plo).clip(lower=0), (d.IS_phi - d.IS).clip(lower=0)], fmt='o', ms=3, lw=0.7, color=col, label=lab)
        rows += [dict(panel='a', group=lab, bb=b, IS_ratio=v, lo=l, hi=h) for b, v, l, h in
                 zip(bl, d.IS, d.IS_plo, d.IS_phi)]
        if root == 'full':
            for k, b in enumerate(bl):
                if b in sens.index and abs(sens[b] - d.IS.iloc[k]) > 0.02:
                    ax[0].plot(sens[b], y[k], 'x', ms=4, color=col)
                    ax[0].annotate('', xy=(sens[b], y[k]), xytext=(d.IS.iloc[k], y[k]),
                                   arrowprops=dict(arrowstyle='->', lw=0.5, color=col, ls=':'))
                    rows.append(dict(panel='a', group='Full London excl. one near-zero meter', bb=b,
                                     IS_ratio=sens[b]))
    ax[0].set_yticks(range(len(bl))); ax[0].set_yticklabels([BB_NAME[b] for b in bl]); ax[0].invert_yaxis()
    ax[0].axvline(1, color=INK, lw=0.7, ls='--'); ax[0].grid(axis='x'); ax[0].set_xlabel('IS ratio')
    ax[0].set_title('(a) DLAC / Global-CP + L2 (90%)', loc='left'); ax[0].legend(frameon=False, fontsize=6,
                                                                                 loc='upper right')
    t = t19[t19.contrast.str.startswith('M12 vs M03')].copy()
    t['Nn'] = t.N.replace({'all': 3962}).astype(float)
    for b, col in (('F03', '#257de0'), ('AV-P6', '#f47230'), ('F07a', '#00b894'), ('C2N', '#8c8c8c')):
        d = t[t.backbone == b].sort_values('Nn')
        if d.empty:
            continue
        ax[1].plot(d.Nn, d['IS ratio'], marker='o', ms=3, color=col, label=BB_NAME.get(b, b))
        rows += [dict(panel='b', bb=b, N=n, IS_ratio=v) for n, v in zip(d.Nn, d['IS ratio'])]
    ax[1].set_xscale('log'); ax[1].axhline(1, color=INK, lw=0.7, ls='--'); ax[1].grid(axis='y')
    ax[1].set_xlabel('households N (nested subsets)'); ax[1].set_ylabel('IS ratio')
    ax[1].set_title('(b) IS ratio vs N', loc='left'); ax[1].legend(frameon=False, fontsize=6, loc='lower right', bbox_to_anchor=(1.0, 0.1))
    r = t18[t18['root'].astype(str).str.startswith('cfgA')].copy()
    r['Nn'] = r['N'].astype(float); r = r.sort_values('Nn')
    for comp, lab, col in (('M01_calibrate', 'Global CP', '#8c8c8c'), ('M09_fixed', 'Layer 1 (fixed setting)',
                                                                            '#f47230')):
        ax[2].plot(r.Nn, r[comp].astype(float), marker='o', ms=3, color=col, label=lab)
    ax[2].text(0.96, 0.04, 'Layer 2: $\\leq$0.2 s at every N', transform=ax[2].transAxes, fontsize=6.2, color=INK2, ha='right')
    for comp in ('M01_calibrate', 'M09_fixed', 'layerB_M12'):
        rows += [dict(panel='c', component=comp, N=n, seconds=s) for n, s in zip(r.Nn, r[comp])]
    ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].grid(axis='y')
    ax[2].set_xlabel('households N'); ax[2].set_ylabel('seconds per run')
    ax[2].set_title('(c) calibration cost', loc='left'); ax[2].legend(frameon=False, fontsize=6, loc='upper left')
    fig.tight_layout(w_pad=0.6)
    save(fig, 'figure_08_scale_external', pd.DataFrame(rows))


if __name__ == '__main__':
    strata = pd.read_csv(RES / 'figdata' / 'strata_base.csv')
    units = pd.read_csv(RES / 'figdata' / 'units_base.csv.gz', dtype={'unit': str})
    if (RES / 'figdata' / 'strata_ptst.csv').exists():
        strata = pd.concat([strata, pd.read_csv(RES / 'figdata' / 'strata_ptst.csv')], ignore_index=True)
        units = pd.concat([units, pd.read_csv(RES / 'figdata' / 'units_ptst.csv.gz', dtype={'unit': str})],
                          ignore_index=True)
    fig1(); fig2(strata, units); fig3(); fig4(strata); fig5(units); fig6(); fig7(); fig8()
    print('figures written to', FIG)
