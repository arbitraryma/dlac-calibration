"""Figures 1-14 of the FM pilot from results/tables (+ small raw files copied from IBEX). EXPLORATORY.
  python scripts/fm_figures.py        -> results/figures/figNN_*.png / .pdf
Colours: reference categorical palette (dataviz skill, light mode), fixed order, never cycled.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB, FIG, RAW = (os.path.join(HERE, 'results', x) for x in ('tables', 'figures', 'diag_raw'))
os.makedirs(FIG, exist_ok=True)
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GREY, INK, INK2 = '#9a9a9a', '#191919', '#666666'
FAM = {'Ridge': PAL[0], 'LightGBM': PAL[5], 'N-HiTS': PAL[6], 'Chronos-2': PAL[1], 'TimesFM-2.5': PAL[2], 'naive': GREY}
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True,
                     'grid.color': '#ececec', 'grid.linewidth': 0.6, 'legend.frameon': False, 'figure.dpi': 150,
                     'savefig.bbox': 'tight', 'axes.titlesize': 9, 'axes.titleweight': 'bold'})
DSN = {'london': 'London (200 hh)', 'ausgrid': 'Ausgrid (298-299 hh)'}
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
SHORT = {'single:lin:Global': 'Ridge G', 'single:lin:Local': 'Ridge L', 'single:lgbm:Global': 'LGBM G',
         'single:lgbm:K4': 'LGBM K4', 'single:lgbm:Local': 'LGBM L', 'single:nhits:Global#s0': 'N-HiTS G',
         'single:nhits:L-ft#s0': 'N-HiTS L-ft', 'single:fm:Chronos-2': 'Chronos-2', 'single:fm:TimesFM-2.5': 'TimesFM-2.5'}


def fam_of(lab):
    return ('Ridge' if lab.startswith('Ridge') else 'LightGBM' if lab.startswith('LGBM') else 'N-HiTS' if 'N-HiTS' in lab
            else 'Chronos-2' if 'Chronos' in lab else 'TimesFM-2.5' if 'TimesFM' in lab else 'naive')


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'))
    plt.close(fig)


md = pd.read_csv(os.path.join(TAB, 'methods_dataset.csv'))
mw = pd.read_csv(os.path.join(TAB, 'methods_by_window.csv'))
cmp_ = pd.read_csv(os.path.join(TAB, 'comparisons.csv'))
sing = pd.read_csv(os.path.join(TAB, 'singles_extra.csv')) if os.path.exists(os.path.join(TAB, 'singles_extra.csv')) else None


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=False, gridspec_kw=dict(wspace=0.55))
    for ax, ds in zip(axs, CELLS):
        d = md[(md.dataset == ds) & (md.pool == 'P8') & md.method.isin(SHORT)].copy()
        d['lab'] = d.method.map(SHORT)
        if sing is not None:
            s = sing[sing.dataset == ds][['lab', 'nmse']]
            d = pd.concat([d[['lab', 'nmse']], s])
        d = d.sort_values('nmse')
        ad = md[(md.dataset == ds) & (md.pool == 'P0') & (md.method == 'AdaptV')].nmse.iloc[0]
        cols = [FAM[fam_of(l)] for l in d.lab]
        ax.barh(d.lab, d.nmse, color=cols, height=0.62)
        ax.axvline(ad, color=INK, lw=1, ls='--')
        ax.text(ad, len(d) - 0.4, ' AdaptV(P0)', fontsize=7.5, color=INK, va='top')
        for y, v in enumerate(d.nmse):
            ax.text(v, y, f' {v:.3f}', va='center', fontsize=7, color=INK2)
        ax.set_title(DSN[ds]); ax.set_xlabel('test nMSE (geo-mean of 2 windows; lower is better)')
        ax.invert_yaxis(); ax.grid(axis='y', visible=False)
        ax.set_xlim(0, d.nmse.max() * 1.18)
    fig.suptitle('Fig. 1  Individual model accuracy (FMs zero-shot; N-HiTS seed 0)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig01_individual_accuracy')


POOLS = ['P0', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
PL = {'P0': 'P0 Ridge+LGBM', 'P3': 'P3 two FMs', 'P4': 'P4 = P0+Chronos', 'P5': 'P5 = P0+TimesFM', 'P6': 'P6 = P0+both FMs',
      'P7': 'P7 = P0+N-HiTS', 'P8': 'P8 = P7+both FMs'}


def fig2():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, ds in zip(axs, CELLS):
        d = md[(md.dataset == ds) & (md.method == 'AdaptV') & md.pool.isin(POOLS)].set_index('pool').loc[POOLS]
        ref = d.loc['P0', 'nmse']
        cols = [PAL[0] if p == 'P0' else PAL[1] if p in ('P3', 'P4', 'P5', 'P6') else PAL[6] if p == 'P7' else PAL[3]
                for p in POOLS]
        ax.barh([PL[p] for p in POOLS], d.nmse / ref, color=cols, height=0.6)
        ax.axvline(1, color=INK, lw=1)
        for y, (p, v) in enumerate(zip(POOLS, d.nmse)):
            ax.text(v / ref, y, f' {v / ref:.3f}', va='center', fontsize=7, color=INK2)
        lo = min(0.9, (d.nmse / ref).min() - 0.02)
        ax.set_xlim(lo, max(1.05, (d.nmse / ref).max() + 0.03))
        ax.invert_yaxis(); ax.grid(axis='y', visible=False)
        ax.set_title(DSN[ds]); ax.set_xlabel('AdaptV nMSE relative to AdaptV(P0)')
    fig.suptitle('Fig. 2  Candidate pools under AdaptV', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig02_pools_adaptv')


METH = ['AdaptV', 'two-way global@V14', 'AdaptV-unreg (Slot-SAP)', 'MLPoly-slot', 'MLPoly-hh', 'BOA-slot', 'BOA-hh',
        'Qin-static', 'EW']
ML = {'AdaptV': 'AdaptV', 'two-way global@V14': 'fixed-V reg. (V=14)', 'AdaptV-unreg (Slot-SAP)': 'AdaptV unreg.',
      'MLPoly-slot': 'ML-Poly slot', 'MLPoly-hh': 'ML-Poly hh', 'BOA-slot': 'BOA slot', 'BOA-hh': 'BOA hh',
      'Qin-static': 'static convex', 'EW': 'equal weights'}


def fig3():
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    pools = ['P0', 'P6', 'P8']
    for ax, ds in zip(axs, CELLS):
        x = np.arange(len(METH))
        for j, p in enumerate(pools):
            d = md[(md.dataset == ds) & (md.pool == p)].set_index('method').reindex(METH)
            ax.bar(x + (j - 1) * 0.27, d.nmse, width=0.25, color=[PAL[0], PAL[1], PAL[3]][j], label=PL[p])
        ax.set_xticks(x); ax.set_xticklabels([ML[m] for m in METH], rotation=40, ha='right')
        v = md[(md.dataset == ds) & md.pool.isin(pools) & md.method.isin(METH)].nmse
        ax.set_ylim(v.min() * 0.97, v.max() * 1.02)
        ax.set_title(DSN[ds]); ax.set_ylabel('test nMSE'); ax.grid(axis='x', visible=False)
    axs[0].legend(fontsize=7, loc='upper left')
    fig.suptitle('Fig. 3  Combination methods on matched pools', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig03_methods_matched_pools')


def fig4():
    hn = pd.read_csv(os.path.join(TAB, 'household_nmse.csv.gz'))
    a = hn[hn.method == 'AdaptV'].pivot_table(index=['dataset', 'window', 'id'], columns='pool', values='nmse')
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax, ds in zip(axs, CELLS):
        d = a.loc[ds]
        bins = np.linspace(-20, 20, 41)
        for j, (t, r, c) in enumerate((('P6', 'P0', PAL[1]), ('P8', 'P7', PAL[3]))):
            if t in d and r in d:
                x = 100 * (d[t] / d[r] - 1)
                ax.hist(np.clip(x, -20, 20), bins=bins, histtype='step', lw=1.6, color=c,
                        label=f'AdaptV({t}) vs AdaptV({r}): median {np.median(x):+.1f} %, improved {np.mean(x < 0):.0%}')
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel('household nMSE change, % (clipped at ±20)'); ax.set_ylabel('households (both windows)')
        ax.set_title(DSN[ds]); ax.legend(fontsize=6.8, loc='upper left')
    fig.suptitle('Fig. 4  Household distribution of the change from adding the FMs', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig04_household_improvement')


def fig5():
    names = ['linG', 'linL', 'gbmG', 'gbmK4', 'gbmL', 'nhG', 'nhL', 'Chronos-2', 'TimesFM']
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, ds in zip(axs, CELLS):
        Rs = [np.load(os.path.join(RAW, f'errdep_{ds}_w{w}.npz'))['R'].mean(0) for w in CELLS[ds]]
        R = np.mean(Rs, 0)
        im = ax.imshow(R, vmin=0.3, vmax=1, cmap='Blues')
        ax.set_xticks(range(9)); ax.set_yticks(range(9))
        ax.set_xticklabels(names, rotation=45, ha='right'); ax.set_yticklabels(names)
        for i in range(9):
            for j in range(9):
                ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center', fontsize=6,
                        color='white' if R[i, j] > 0.75 else INK)
        ax.grid(False); ax.set_title(DSN[ds])
    fig.colorbar(im, ax=axs, shrink=0.8, label='mean household error correlation (test days)')
    fig.suptitle('Fig. 5  Error correlations between candidates', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig05_error_correlation')


def fig6():
    hw = pd.read_csv(os.path.join(TAB, 'diag_fm_weights_household.csv.gz'))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax, ds in zip(axs, CELLS):
        for j, (pool, wt, c) in enumerate((('P6', 'Chronos-2', PAL[1]), ('P6', 'TimesFM', PAL[2]), ('P6', 'total FM', INK),
                                           ('P8', 'total FM', PAL[3]))):
            x = hw[(hw.dataset == ds) & (hw.pool == pool) & (hw.weight == wt)].hh_weight
            if len(x):
                ax.hist(x, bins=np.linspace(0, 1, 26), histtype='step', lw=1.5, color=c, ls='--' if pool == 'P8' else '-',
                        label=f'{pool} {wt} (mean {x.mean():.2f})')
        ax.set_xlabel('household mean AdaptV weight (test days, all slots)'); ax.set_ylabel('households')
        ax.set_title(DSN[ds]); ax.legend(fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle('Fig. 6  FM weights in AdaptV across households', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig06_fm_weight_distribution')


def fig7():
    ws = pd.read_csv(os.path.join(TAB, 'diag_fm_weights_slot.csv'))
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    lab = [f'{3 * s:02d}-{3 * s + 3:02d}h' for s in range(8)]
    for ax, ds in zip(axs, CELLS):
        for wt, c in (('Chronos-2', PAL[1]), ('TimesFM', PAL[2]), ('total FM', INK)):
            d = ws[(ws.dataset == ds) & (ws.pool == 'P6') & (ws.weight == wt)].groupby('slot')['mean'].mean()
            ax.plot(range(8), d.values, marker='o', ms=4, lw=2, color=c, label=wt)
        ax.set_xticks(range(8)); ax.set_xticklabels(lab, rotation=30)
        ax.set_title(DSN[ds]); ax.set_ylabel('mean AdaptV weight in P6')
    axs[0].legend(fontsize=7)
    fig.suptitle('Fig. 7  FM weight by 3-hour slot (P6)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig07_fm_weight_slot')


def fig8():
    h = pd.read_csv(os.path.join(TAB, 'diag_heterogeneity.csv'))
    h = h[h.comparison == 'AdaptV(P6) vs AdaptV(P0)']
    vars_ = ['mean_load', 'cv', 'acf48', 'acf336', 'irregularity']
    VL = {'mean_load': 'mean load', 'cv': 'variability (CV)', 'acf48': 'daily seasonality', 'acf336': 'weekly seasonality',
          'irregularity': 'irregularity'}
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True)
    for ax, ds in zip(axs, CELLS):
        x = 0
        ticks, labs = [], []
        for v in vars_:
            d = h[(h.dataset == ds) & (h.variable == v)].set_index('group').reindex(['low', 'mid', 'high'])
            for k, (g, c) in enumerate(zip(['low', 'mid', 'high'], ['#9ec5f4', '#5a9ee8', '#1d5fae'])):
                ax.bar(x + k * 0.27, 100 * (d.loc[g, 'mean_ratio'] - 1), width=0.25, color=c, label=g if v == vars_[0] else None)
            ticks.append(x + 0.27); labs.append(VL[v]); x += 1.1
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=25, ha='right')
        ax.set_title(DSN[ds]); ax.set_ylabel('nMSE change P6 vs P0, % (geo-mean)'); ax.grid(axis='x', visible=False)
    axs[0].legend(title='training tercile', fontsize=7, title_fontsize=7)
    fig.suptitle('Fig. 8  FM benefit by household characteristic (training-window terciles)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig08_benefit_by_characteristic')


def fig9():
    r = pd.read_csv(os.path.join(TAB, 'diag_risk_matrices.csv'))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    pools = ['P0', 'P6', 'P8']
    for ax, ds in zip(axs, CELLS):
        x = np.arange(4)
        for j, p in enumerate(pools):
            d = r[(r.dataset == ds) & (r.pool == p)].groupby('V')[['log10cond_unreg_median', 'log10cond_reg_median']].mean()
            ax.plot(x, d.log10cond_unreg_median.values, marker='o', lw=1.6, ls='--', color=[PAL[0], PAL[1], PAL[3]][j],
                    label=f'{p} unregularised')
            ax.plot(x, d.log10cond_reg_median.values, marker='s', lw=2, color=[PAL[0], PAL[1], PAL[3]][j], label=f'{p} regularised')
        ax.set_xticks(x); ax.set_xticklabels(['V=3', 'V=7', 'V=14', 'V=28'])
        ax.set_ylabel('median log10 condition number'); ax.set_title(DSN[ds])
    axs[1].legend(fontsize=6.5, ncol=2)
    fig.suptitle('Fig. 9  Slot risk-matrix conditioning before and after regularisation (test days)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig09_risk_condition')


def fig10():
    v = pd.read_csv(os.path.join(TAB, 'diag_vfreq_turnover.csv'))
    v = v[v.V.isin(['3', '7', '14', '28'])].copy()
    v['V'] = v.V.astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    pools = ['P0', 'P6', 'P8']
    for ax, ds in zip(axs, CELLS):
        for j, p in enumerate(pools):
            d = v[(v.dataset == ds) & (v.pool == p)].groupby('V').freq.mean()
            ax.bar(np.arange(4) + (j - 1) * 0.27, d.values, width=0.25, color=[PAL[0], PAL[1], PAL[3]][j], label=p)
        ax.set_xticks(range(4)); ax.set_xticklabels(['V=3', 'V=7', 'V=14', 'V=28'])
        ax.set_ylabel('share of household-days'); ax.set_title(DSN[ds]); ax.grid(axis='x', visible=False)
    axs[0].legend(fontsize=7)
    fig.suptitle('Fig. 10  Adaptive-V selection frequencies (test days)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig10_v_selection')


UQM = [('native', 'chronos2', 'raw', 'Chronos-2 raw'), ('native', 'chronos2', 'CQR', 'Chronos-2 CQR'),
       ('native', 'chronos2', 'raw+B', 'Chronos-2 raw+B'), ('native', 'timesfm25', 'CQR', 'TimesFM CQR'),
       ('native', 'timesfm25', 'CQR+B', 'TimesFM CQR+B'),
       ('combined', 'P0', 'C2', 'P0 C2'), ('combined', 'P0', 'M4-sd', 'P0 M4-sd'), ('combined', 'P0', 'M4-sd+B', 'P0 M4-sd+B'),
       ('combined', 'P6', 'C2', 'P6 C2'), ('combined', 'P6', 'M4-sd', 'P6 M4-sd'), ('combined', 'P6', 'M4-sd+B', 'P6 M4-sd+B'),
       ('combined', 'P8', 'M4-sd+B', 'P8 M4-sd+B')]


def uqcol(src):
    return PAL[1] if src == 'chronos2' else PAL[2] if src == 'timesfm25' else PAL[0] if src == 'P0' else PAL[3] if src == 'P8' else PAL[6]


def fig11():
    hh = pd.read_csv(os.path.join(TAB, 'uq_hh_cover.csv.gz'))
    hh = hh[(hh.level == 0.9) & (hh.W == 14)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, ds in zip(axs, CELLS):
        data, labs, cols = [], [], []
        for k, s, m, lab in UQM:
            x = hh[(hh.dataset == ds) & (hh.kind == k) & (hh.source == s) & (hh.method == m)].hh_cover
            if len(x):
                data.append(100 * x.values); labs.append(lab); cols.append(uqcol(s))
        bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6, showfliers=True,
                        flierprops=dict(ms=2, markeredgecolor=GREY), medianprops=dict(color=INK))
        for b, c in zip(bp['boxes'], cols):
            b.set_facecolor(c); b.set_alpha(0.75); b.set_edgecolor(c)
        ax.axhspan(85, 95, color='#eef5ee', zorder=0); ax.axhline(90, color=INK, lw=0.8)
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, rotation=50, ha='right', fontsize=7)
        ax.set_ylabel('household test coverage, % (nominal 90)'); ax.set_title(DSN[ds]); ax.set_ylim(58, 101)
    fig.suptitle('Fig. 11  Household coverage distributions, 90 % intervals, W = 14 (band: ±5 pp)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig11_household_coverage')


def fig12():
    u = pd.read_csv(os.path.join(TAB, 'uq_main.csv'))
    u = u[(u.level == 0.9) & (u.W == 14)]
    MK = {'raw': 'v', 'CQR': 'D', 'C2': '^', 'M4-sd': 'o'}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, ds in zip(axs, CELLS):
        for k, s_, m, lab in UQM:
            d = u[(u.dataset == ds) & (u.kind == k) & (u.source == s_) & (u.method == m)]
            if len(d):
                b = m.endswith('+B')
                ax.scatter(d.width.mean(), 100 * d.cover.mean(), s=46, marker=MK[m.replace('+B', '')],
                           facecolor=uqcol(s_) if b else 'white', edgecolor=uqcol(s_), lw=1.6, zorder=3, label=lab)
        ax.axhline(90, color=INK, lw=0.8)
        ax.set_xlabel('mean width (standardised units)'); ax.set_ylabel('coverage, %'); ax.set_title(DSN[ds])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle('Fig. 12  Coverage vs width, 90 %, W = 14 (hollow: Layer A / native; filled: + Layer B; '
                 'colour: source; shape: method)', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig12_coverage_width')


def fig13():
    dd = pd.read_csv(os.path.join(TAB, 'uq_cover_by_decile.csv'))
    dd = dd[(dd.level == 0.9) & (dd.W == 14) & (dd.axis == 'ddec_common')]
    sel = [('combined', 'P0', 'C2', 'P0 C2'), ('combined', 'P0', 'M4-sd+B', 'P0 M4-sd+B'),
           ('combined', 'P6', 'C2', 'P6 C2'), ('combined', 'P6', 'M4-sd+B', 'P6 M4-sd+B'),
           ('native', 'chronos2', 'raw', 'Chronos-2 raw'), ('native', 'chronos2', 'raw+B', 'Chronos-2 raw+B')]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.1), sharey=True)
    for ax, ds in zip(axs, CELLS):
        for k, s, m, lab in sel:
            d = dd[(dd.dataset == ds) & (dd.kind == k) & (dd.source == s) & (dd.method == m)].groupby('decile').cover.mean()
            ax.plot(d.index + 1, 100 * d.values, marker='o', ms=3.5, lw=1.8 if '+B' in m else 1.2,
                    ls='-' if '+B' in m else '--', color=uqcol(s), label=lab)
        ax.axhline(90, color=INK, lw=0.8); ax.set_xticks(range(1, 11))
        ax.set_xlabel('decile of P0 disagreement (common subsets)'); ax.set_ylabel('coverage, %')
        ax.set_title(DSN[ds])
    axs[1].legend(fontsize=6.8)
    fig.suptitle('Fig. 13  Coverage by disagreement decile, 90 %, W = 14', x=0.01, ha='left', fontsize=9.5)
    save(fig, 'fig13_coverage_by_disagreement')


def fig14():
    z = np.load(os.path.join(TAB, 'fig14_data.npz'))
    tags = ['p10', 'p50', 'p90', 'maxFM']
    TL_ = {'p10': 'P6/P0 ratio 10th pct (FMs help most)', 'p50': 'P6/P0 ratio median', 'p90': 'P6/P0 ratio 90th pct (FMs help least)', 'maxFM': 'largest FM weight'}
    fig, axs = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    t = np.arange(7 * 48) / 48
    for j, ds in enumerate(CELLS):
        for i, tg in enumerate(tags):
            ax = axs[i, j]
            g = lambda k: z[f'{ds}|{tg}|{k}']
            hid, ratio, wfm = g('meta')
            ax.fill_between(t, g('rawB_lo'), g('rawB_hi'), color=PAL[1], alpha=0.18, lw=0, label='Chronos-2 90 % raw+B')
            ax.plot(t, g('raw_lo'), color=PAL[1], lw=0.7, ls=':', label='Chronos-2 90 % raw')
            ax.plot(t, g('raw_hi'), color=PAL[1], lw=0.7, ls=':')
            ax.plot(t, g('truth'), color=INK, lw=1.0, label='actual')
            ax.plot(t, g('adapt_P0'), color=PAL[0], lw=1.0, label='AdaptV(P0)')
            ax.plot(t, g('adapt_P6'), color=PAL[3], lw=1.2, label='AdaptV(P6)')
            ax.set_title(f'{DSN[ds].split(" (")[0]} w6, {TL_[tg]}: hh {hid}, ratio {ratio}, FM weight {wfm}', fontsize=7.5,
                         fontweight='normal', loc='left')
            ax.set_ylabel('kWh / half-hour', fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel('test day')
    axs[0, 0].legend(fontsize=6.5, ncol=3, loc='upper left')
    fig.suptitle('Fig. 14  Representative households (first 7 test days; preset selection rule)', x=0.01, y=0.995, ha='left', fontsize=9.5)
    fig.subplots_adjust(top=0.94, hspace=0.32)
    save(fig, 'fig14_representative_households')


if __name__ == '__main__':
    import sys
    for f in (sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7', 'fig8', 'fig9', 'fig10', 'fig11',
                                'fig12', 'fig13', 'fig14']):
        try:
            globals()[f]()
            print('ok', f)
        except Exception as ex:                                   # keep going; report missing inputs
            print('FAILED', f, repr(ex))
