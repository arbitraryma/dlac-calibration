"""Full-London figures 1-15: vector PDF in figures/, plotted data in figures/data/ (real data only).
  python full_london_validation/scripts/flv_figures.py
Palette: fixed categorical order (validated reference palette), secondary encoding by marker shape.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.dirname(FLV)
FV = os.path.join(TS, 'final_validation')
RES = os.path.join(FLV, 'results')
FIG = os.path.join(FLV, 'figures')
DAT = os.path.join(FIG, 'data')
os.makedirs(DAT, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'lines.linewidth': 1.5, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GREY = '#666666'
CORE = ['M01', 'M09', 'M03', 'M12']
CCOL = dict(zip(CORE, PAL[:4]))
CMK = dict(zip(CORE, ['o', 's', '^', 'D']))
CLAB = {'M01': 'M01 global', 'M09': 'M09 = A', 'M03': 'M03 = B', 'M12': 'M12 = A + B'}
PRIMARY = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
TRACK2 = ['C2N', 'TFN']


def rd(*p):
    f = os.path.join(*p)
    return pd.read_csv(f) if os.path.exists(f) else None


def cmp_(root):
    if root == 'orig200':
        o = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_compare_main.csv'))
        return o[o.group == 'london']
    if root == 'ausgrid':
        o = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_compare_main.csv'))
        return o[o.group == 'ausgrid']
    if root == 'ssen':
        return pd.read_csv(os.path.join(FV, 'results', 'ext', 'fv_compare_ext.csv'))
    return rd(RES, root, 'tables', 'fv_compare_main.csv')


def met_(root):
    if root == 'orig200':
        o = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_metrics_main.csv'))
        return o[o.group == 'london']
    return rd(RES, root, 'tables', 'fv_metrics_main.csv')


def save(fig, n, name, data):
    fig.savefig(os.path.join(FIG, f'Fig{n:02d}_{name}.pdf'), bbox_inches='tight')
    plt.close(fig)
    data.to_csv(os.path.join(DAT, f'Fig{n:02d}_{name}.csv'), index=False)
    print('Fig', n, name)


def sel(C, a, b, lev=0.9, bbs=None):
    g = C[(C.A == a) & (C.B_ == b) & (C.level == lev)]
    return g[g.bb.isin(bbs)] if bbs is not None else g


# ---------------------------------------------------------------- 1 point accuracy
rows = []
for cfg in 'AB':
    d = rd(RES, f'cfg{cfg}', 'point', 'methods_dataset.csv')
    if d is None:
        continue
    s = d[d.method.str.startswith('single:') & d.pool.isin(['P6', 'P7', 'P2'])].drop_duplicates('method')
    for _, r in s.iterrows():
        rows.append(dict(config=cfg, label=r.method.replace('single:', ''), kind='single', nmse=r.nmse, nmae=r.nmae))
    for _, r in d[d.method.isin(['AdaptV', 'EW'])].iterrows():
        rows.append(dict(config=cfg, label=f'{r.method} ({r.pool})', kind=r.method, nmse=r.nmse, nmae=r.nmae))
D1 = pd.DataFrame(rows)
A1 = D1[D1.config == 'A'].sort_values('nmse')
fam = lambda l: 'FM' if 'fm:' in l else ('DL' if 'nhits' in l else ('AdaptV' if 'AdaptV' in l else ('EW' if l.startswith('EW') else 'conventional')))
fcol = {'conventional': PAL[0], 'DL': PAL[1], 'FM': PAL[2], 'AdaptV': PAL[6], 'EW': GREY}
fig, ax = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
for j, m in enumerate(['nmse', 'nmae']):
    y = np.arange(len(A1))
    ax[j].barh(y, A1[m], color=[fcol[fam(l)] for l in A1.label], height=0.6)
    ax[j].set_yticks(y, A1.label); ax[j].invert_yaxis(); ax[j].set_xlabel({'nmse': 'nMSE (mean household)', 'nmae': 'nMAE'}[m])
    ax[j].grid(axis='y', visible=False)
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=c, label=k) for k, c in fcol.items() if k != 'DL' or (A1.label.str.contains('nhits')).any()],
             loc='lower right', frameon=True, framealpha=1, edgecolor='none')
fig.suptitle('Point accuracy, full London (Config A, 6 windows, about 3,960 households)', fontsize=8.5)
save(fig, 1, 'point_accuracy', D1)

# ---------------------------------------------------------------- 2 four-arm ablation 200 vs full
rows = []
for src, lab in (('orig200', 'original 200 (B)'), ('cfgB', 'full London (B)'), ('cfgA', 'full London (A)')):
    m = met_(src)
    m = m[(m.level == 0.9) & m.bb.isin(PRIMARY) & m.method.isin(CORE)]
    for bbx, g in m.groupby('bb'):
        is01 = g[g.method == 'M01'].IS.iloc[0]
        for _, r in g.iterrows():
            rows.append(dict(source=lab, bb=bbx, method=r.method, IS_rel=r.IS / is01, rmsce=100 * r.rmsce, sce=100 * r.sce))
D2 = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
srcs = ['original 200 (B)', 'full London (B)', 'full London (A)']
for j, (k, lab) in enumerate((('IS_rel', 'IS relative to M01'), ('rmsce', 'household RMSCE (pp)'), ('sce', 'SCE_max (pp)'))):
    for i, mth in enumerate(CORE):
        med = [D2[(D2.source == s) & (D2.method == mth)][k].median() for s in srcs]
        ax[j].plot(np.arange(3) + (i - 1.5) * 0.08, med, marker=CMK[mth], color=CCOL[mth], ms=5, label=CLAB[mth])
    ax[j].set_xticks(range(3), ['orig. 200', 'full (B)', 'full (A)']); ax[j].set_title(lab)
ax[0].legend(frameon=False, loc='best')
fig.suptitle('Four-arm ablation at 90 %: median over the 7 primary Track I backbones', fontsize=8.5)
fig.tight_layout()
save(fig, 2, 'four_arm_ablation', D2)

# ---------------------------------------------------------------- 3 forest M12 vs M03 / M01
rows = []
for b in ('M03', 'M01'):
    for src, lab in (('cfgA', 'full London (A)'), ('cfgB', 'full London (B)'), ('orig200', 'original 200 (B)')):
        g = sel(cmp_(src), 'M12', b, 0.9, PRIMARY + TRACK2 + ['F06', 'AV-P2', 'AV-P7'])
        for _, r in g.iterrows():
            rows.append(dict(comparator=b, source=lab, bb=r.bb, IS=r.IS_est, lo=r.IS_lo, hi=r.IS_hi, met=r.met_any))
D3 = pd.DataFrame(rows)
order = PRIMARY + ['F06', 'AV-P2', 'AV-P7'] + TRACK2
fig, ax = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
scol = {'full London (A)': PAL[6], 'full London (B)': PAL[0], 'original 200 (B)': GREY}
smk = {'full London (A)': 'D', 'full London (B)': 'o', 'original 200 (B)': 's'}
for j, b in enumerate(('M03', 'M01')):
    for k, (s, off) in enumerate(zip(scol, (-0.22, 0, 0.22))):
        g = D3[(D3.comparator == b) & (D3.source == s)].set_index('bb').reindex(order)
        y = np.arange(len(order)) + off
        ax[j].errorbar(g.IS, y, xerr=[g.IS - g.lo, g.hi - g.IS], fmt=smk[s], color=scol[s], ms=4, elinewidth=1,
                       capsize=0, label=s, mfc=scol[s])
    ax[j].axvline(1, color='#191919', lw=0.8); ax[j].axvline(0.99, color=GREY, lw=0.6, ls=':')
    ax[j].set_yticks(range(len(order)), order); ax[j].invert_yaxis(); ax[j].set_xlabel(f'IS ratio M12 / {b} (95 % basic CI)')
    ax[j].set_title(f'M12 vs {b}, 90 %')
ax[1].legend(frameon=False, loc='lower right')
fig.tight_layout()
save(fig, 3, 'forest_m12', D3)

# ---------------------------------------------------------------- 4 M12 vs advanced baselines
ADV = ['M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B']
ALAB = {'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'PID', 'PID-SC': 'PID-SC', 'M07': 'CQR', 'CC': 'cond. conf.', 'CC+B': 'cond. conf. + B'}
rows = []
for src, lab in (('cfgA', 'full London (A)'), ('orig200', 'original 200 (B)')):
    C = cmp_(src)
    for b in ADV:
        for _, r in sel(C, 'M12', b, 0.9, PRIMARY).iterrows():
            rows.append(dict(source=lab, baseline=b, bb=r.bb, IS=r.IS_est, rmsce=100 * r.rmsce_est, met=r.met_any))
D4 = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
for j, (k, lab) in enumerate((('IS', 'IS ratio M12 / baseline'), ('rmsce', 'dRMSCE M12 - baseline (pp)'))):
    for i, (s, col, mk) in enumerate((('original 200 (B)', GREY, 's'), ('full London (A)', PAL[6], 'D'))):
        for x, b in enumerate(ADV):
            v = D4[(D4.source == s) & (D4.baseline == b)][k]
            ax[j].scatter(np.full(len(v), x + (i - 0.5) * 0.3), v, s=10, color=col, marker=mk, alpha=0.8,
                          label=s if x == 0 else None, linewidths=0)
    ax[j].axhline(1 if k == 'IS' else 0, color='#191919', lw=0.8)
    ax[j].set_xticks(range(len(ADV)), [ALAB[b] for b in ADV], rotation=35, ha='right'); ax[j].set_title(lab)
ax[0].set_ylim(top=1.25)
ax[0].legend(frameon=False, loc='upper left')
fig.suptitle('M12 vs advanced baselines (90 %, 7 primary Track I backbones; one dot per backbone; values above 1.25 clipped)', fontsize=8.5)
fig.tight_layout()
save(fig, 4, 'm12_vs_advanced', D4)

# ---------------------------------------------------------------- 5 coverage by disagreement decile
st = rd(RES, 'cfgA', 'tables', 'fv_strata_main.csv')
so = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_strata_main.csv'))
so = so[so.group == 'london']
BB5 = ['F03', 'F07a', 'AV-P6', 'C2N']
D5 = pd.concat([st.assign(source='full London (A)'), so.assign(source='original 200 (B)')])
D5 = D5[(D5.stratum == 'd') & (D5.level == 0.9) & D5.method.isin(CORE) & D5.bb.isin(BB5)]
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
for i, s in enumerate(('original 200 (B)', 'full London (A)')):
    for j, bbx in enumerate(BB5):
        a = ax[i, j]
        for mth in CORE:
            g = D5[(D5.source == s) & (D5.bb == bbx) & (D5.method == mth)].sort_values('bin')
            a.plot(g.bin + 1, 100 * g['cov'], marker=CMK[mth], ms=3, color=CCOL[mth], lw=1.2, label=CLAB[mth])
        a.axhline(90, color='#191919', lw=0.7)
        a.set_xticks(range(1, 11))
        a.set_title(f'{bbx} | {s}', fontsize=7)
        if j == 0:
            a.set_ylabel('coverage (%)')
        if i == 1:
            a.set_xlabel('disagreement decile')
ax[0, 0].legend(frameon=False, fontsize=6)
fig.tight_layout()
save(fig, 5, 'coverage_by_disagreement', D5)

# ---------------------------------------------------------------- 6 width across states
D6 = st[(st.level == 0.9) & st.method.isin(CORE) & (st.bb == 'AV-P6') & st.stratum.isin(['d', 'level', 'ramp', 'vol'])]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
for j, k in enumerate(['level', 'd', 'ramp', 'vol']):
    for mth in CORE:
        g = D6[(D6.stratum == k) & (D6.method == mth)].sort_values('bin')
        ax[j].plot(g.bin + 1, g.width, marker=CMK[mth], ms=3, color=CCOL[mth], lw=1.2, label=CLAB[mth])
    ax[j].set_xticks(range(1, 11))
    ax[j].set_xlabel({'level': 'forecast level decile', 'd': 'disagreement decile', 'ramp': 'forecast ramp decile',
                      'vol': 'historical volatility decile'}[k])
ax[0].set_ylabel('mean width (std. units)'); ax[0].legend(frameon=False, fontsize=6)
fig.suptitle('Interval width across forecast-time states (AV-P6, 90 %, full London, Config A)', fontsize=8.5)
fig.tight_layout()
save(fig, 6, 'width_by_state', D6)

# ---------------------------------------------------------------- 7 household coverage distributions
hh = rd(RES, 'tables', 'hh_coverage.csv.gz')
if hh is not None:
    h = hh[(hh.config == 'A') & (hh.level == 0.9) & hh.method.isin(CORE)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    rows = []
    for j, bbx in enumerate(['F07a', 'AV-P6', 'C2N']):
        for mth in CORE:
            for sub, ls in ((False, '-'), (True, ':')):
                v = np.sort(100 * h[(h.bb == bbx) & (h.method == mth) & ((h.in200) if sub else True)]['cov'].values)
                if len(v) == 0:
                    continue
                q = np.linspace(0, 1, len(v))
                ax[j].plot(v, q, ls=ls, color=CCOL[mth], lw=1.2, label=f'{CLAB[mth]}' if not sub else None)
                qs = np.quantile(v, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
                rows.append(dict(bb=bbx, method=mth, households='original 200' if sub else 'all', n=len(v),
                                 **{f'q{int(p * 100):02d}': x for p, x in zip([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], qs)},
                                 share_within5=float((np.abs(v - 90) <= 5).mean())))
        ax[j].axvline(90, color='#191919', lw=0.7); ax[j].set_xlim(60, 100); ax[j].set_title(bbx)
        ax[j].set_xlabel('household test coverage (%)')
    ax[0].set_ylabel('cumulative share of household-windows'); ax[0].legend(frameon=False, fontsize=6, loc='upper left')
    fig.suptitle('Household coverage distribution, 90 % (solid: all households; dotted: original 200 within the full calibration)', fontsize=8)
    fig.tight_layout()
    save(fig, 7, 'household_coverage', pd.DataFrame(rows))

# ---------------------------------------------------------------- 8 native FM raw vs calibrated
m = met_('cfgA')
D8 = m[m.bb.isin(TRACK2) & m.method.isin(['M00', 'M04', 'M01', 'M03', 'M12'])][['bb', 'level', 'method', 'cov', 'rmsce', 'IS', 'width']]
NM = ['M00', 'M04', 'M01', 'M03', 'M12']
NCOL = dict(zip(NM, [GREY, PAL[1], PAL[0], PAL[2], PAL[6]]))
NMK = dict(zip(NM, ['x', 'v', 'o', '^', 'D']))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for bbx, ls in (('C2N', '-'), ('TFN', '--')):
    for mth in NM:
        g = D8[(D8.bb == bbx) & (D8.method == mth)].sort_values('level')
        ax[0].plot(100 * g.level, 100 * g['cov'] - 100 * g.level, ls=ls, marker=NMK[mth], color=NCOL[mth], ms=4,
                   label={'M00': 'M00 native', 'M04': 'M04 native + B'}.get(mth, mth) if bbx == 'C2N' else None)
        ax[1].plot(100 * g.level, 100 * g.rmsce, ls=ls, marker=NMK[mth], color=NCOL[mth], ms=4)
        ax[2].plot(100 * g.level, g.IS, ls=ls, marker=NMK[mth], color=NCOL[mth], ms=4)
ax[0].axhline(0, color='#191919', lw=0.7)
for a, t in zip(ax, ('coverage - nominal (pp)', 'household RMSCE (pp)', 'interval score')):
    a.set_title(t); a.set_xlabel('nominal level (%)'); a.set_xticks([60, 80, 90])
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, ncol=5, loc='lower center')
fig.suptitle('Native FM intervals: raw (M00) vs calibrated (solid: Chronos-2, dashed: TimesFM-2.5; TFN at 90 % = 80 % base for 90 % construction)', fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, 8, 'native_fm', D8)

# ---------------------------------------------------------------- 9 family weights
fw = rd(RES, 'tables', 'family_weights.csv')
fwh = rd(RES, 'tables', 'family_weights_hh.csv')
if fw is not None and fwh is not None:
    f = fw[(fw.config == 'A') & (fw.pool == 'P6') & (fw.family != 'meta')]
    fs = f[f.slot != 'all'].groupby(['slot', 'family']).mean_w.sum().reset_index()
    fs = fs.groupby(['slot', 'family']).mean_w.mean().reset_index()
    fs['mean_w'] /= 6
    fwin = f[f.slot == 'all'].groupby(['window', 'family']).mean_w.sum().reset_index()
    hq = fwh[(fwh.config == 'A') & (fwh.pool == 'P6')]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    famc = {'FM': PAL[2], 'LightGBM': PAL[0], 'linear': PAL[1]}
    for k, c in famc.items():
        g = fs[fs.family == k].copy(); g['slot'] = g.slot.astype(int)
        g = g.sort_values('slot'); ax[0].plot(g.slot * 3 + 1.5, g.mean_w, color=c, marker='o', ms=3, label=k)
        g = fwin[fwin.family == k]; ax[1].plot(g.window, g.mean_w, color=c, marker='o', ms=3)
        g = hq[hq.family == k]
        ax[2].errorbar(g.window + {'FM': -0.15, 'LightGBM': 0, 'linear': 0.15}[k], g.q50, yerr=[g.q50 - g.q05, g.q95 - g.q50],
                       fmt='o', ms=3, color=c, elinewidth=0.8)
    ax[0].set_xlabel('hour of day (slot centre)'); ax[0].set_ylabel('mean AdaptV weight'); ax[0].set_title('by slot')
    ax[1].set_xlabel('window'); ax[1].set_title('by window'); ax[2].set_xlabel('window')
    ax[2].set_title('household median and 5-95 % range')
    ax[0].legend(frameon=False)
    fig.suptitle('AdaptV(P6) family weights, full London (Config A)', fontsize=8.5)
    fig.tight_layout()
    save(fig, 9, 'family_weights', pd.concat([fs.assign(panel='slot'), fwin.assign(panel='window'), hq.assign(panel='household')]))

# ---------------------------------------------------------------- 10 feature ablations
FEAT = [('L-yud+B', 'L-yu+B'), ('L-yd+B', 'A1+B'), ('L-d+B', 'L-u+B'), ('L-nud+B', 'L-nu+B'), ('L-yunud+B', 'L-yunu+B'),
        ('M12', 'A1+B'), ('M12', 'CC+B'), ('S-fitd+B', 'M03')]
rows = []
for src, lab in (('cfgA', 'full London (A)'), ('orig200', 'original 200 (B)')):
    C = cmp_(src)
    for a, b in FEAT:
        for _, r in sel(C, a, b, 0.9).iterrows():
            rows.append(dict(source=lab, contrast=f'{a} vs {b}', bb=r.bb, IS=r.IS_est, lo=r.IS_lo, hi=r.IS_hi,
                             sce=100 * r.sce_est, met=r.met_any))
D10 = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
labs = [f'{a} vs {b}' for a, b in FEAT]
bbs10 = ['F03', 'F07a', 'AV-P6', 'C2N', 'TFN']
for j, s in enumerate(('original 200 (B)', 'full London (A)')):
    for i, bbx in enumerate(bbs10):
        g = D10[(D10.source == s) & (D10.bb == bbx)].set_index('contrast').reindex(labs)
        ax[j].scatter(g.IS, np.arange(len(labs)) + (i - 2) * 0.12, color=PAL[i], s=12, marker='osD^v'[i], label=bbx)
    ax[j].axvline(1, color='#191919', lw=0.8); ax[j].set_title(s); ax[j].set_xlabel('IS ratio')
    ax[j].set_yticks(range(len(labs)), labs); ax[j].invert_yaxis()
ax[1].legend(frameon=False, fontsize=6)
fig.suptitle('Feature and disagreement ablations (90 %)', fontsize=8.5)
fig.tight_layout()
save(fig, 10, 'feature_ablation', D10)

# ---------------------------------------------------------------- 11 calibration vs N
NSET = [('cfgA_n200', 200), ('cfgA_n500', 500), ('cfgA_n1000', 1000), ('cfgA_n2000', 2000), ('cfgA', 3960)]
rows = []
for root, n in NSET:
    C = cmp_(root)
    for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01')):
        for _, r in sel(C, a, b, 0.9, ['C2N', 'F03', 'F07a', 'AV-P6']).iterrows():
            rows.append(dict(N=n, contrast=f'{a} vs {b}', bb=r.bb, IS=r.IS_est, lo=r.IS_lo, hi=r.IS_hi,
                             rmsce=100 * r.rmsce_est, sce=100 * r.sce_est))
D11 = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for i, bbx in enumerate(['C2N', 'F03', 'F07a', 'AV-P6']):
    for j, (ct, k) in enumerate((('M12 vs M03', 'IS'), ('M12 vs M01', 'IS'), ('M12 vs M03', 'sce'))):
        g = D11[(D11.bb == bbx) & (D11.contrast == ct)].sort_values('N')
        if k == 'IS':
            ax[j].errorbar(g.N, g.IS, yerr=[g.IS - g.lo, g.hi - g.IS], color=PAL[i], marker='osD^'[i], ms=3, label=bbx,
                           elinewidth=0.8, capsize=0)
        else:
            ax[j].plot(g.N, g.sce, color=PAL[i], marker='osD^'[i], ms=3)
for a, t in zip(ax, ('IS ratio M12 / M03', 'IS ratio M12 / M01', 'dSCE_max M12 - M03 (pp)')):
    a.set_xscale('log'); a.set_xticks([200, 500, 1000, 2000, 3960], ['200', '500', '1k', '2k', 'all'])
    a.set_title(t); a.set_xlabel('households (nested)')
    a.axhline(1 if 'ratio' in t else 0, color='#191919', lw=0.7)
ax[2].legend(frameon=False, fontsize=6, loc='center right')
fig.suptitle('Calibration vs N (Config A, 90 %; forecasts fixed)', fontsize=8.5)
fig.tight_layout()
save(fig, 11, 'calibration_vs_n', D11)

# ---------------------------------------------------------------- 12 runtime and memory vs N
ct = rd(RES, 'tables', 'compute_tasks.csv')
cc = rd(RES, 'tables', 'compute_components.csv')
if ct is not None and cc is not None:
    ct = ct[ct.root.isin(['cfgA_n200', 'cfgA_n500', 'cfgA_n1000', 'cfgA_n2000', 'cfgA']) & ct.bb.isin(['C2N', 'F03', 'F07a', 'AV-P6'])
            & (ct.level == 0.9) & ct.target.isin(['run_cell', 'fv_cell'])]
    ct['N'] = ct.N_label.replace({'all': 3960}).astype(int)
    ct = ct[~ct.extra.astype(str).str.contains('lag')]
    ct['scope'] = np.where(ct.extra.astype(str).str.contains('full|abl 1'), 'original scope (full set / ablations)', 'core')
    g12 = ct.groupby(['N', 'target', 'scope']).agg(wall=('wall_s', 'median'), cpu=('cpu_s', 'median'),
                                          rss=('maxrss_worker_gb', 'max'), rssp=('maxrss_parent_gb', 'max')).reset_index()
    c2 = cc[cc.root.isin(['cfgA_n200', 'cfgA_n500', 'cfgA_n1000', 'cfgA_n2000', 'cfgA']) & cc.bb.isin(['C2N', 'F03', 'F07a', 'AV-P6']) & (cc.level == 0.9)].copy()
    c2['Nn'] = c2.N_label.replace({'all': 3960}).astype(int)
    g12b = c2.groupby('Nn')[['M09_fixed', 'A1_grid6', 'layerB_M12', 'M01_calibrate']].median().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for i, (t, lab) in enumerate((('run_cell', 'run_cell (tuning grids)'), ('fv_cell', 'fv_cell (all methods)'))):
        g = g12[(g12.target == t) & (g12.scope == 'core')]
        ax[0].plot(g.N, g.wall, marker='os'[i], color=PAL[i], label=lab + ', core')
        ax[1].plot(g.N, g.cpu, marker='os'[i], color=PAL[i])
        ax[2].plot(g.N, g.rss, marker='os'[i], color=PAL[i])
        g = g12[(g12.target == t) & (g12.scope != 'core')]
        ax[0].plot(g.N, g.wall, marker='os'[i], color=PAL[i], mfc='white', ls='none', label=lab + ', original scope (N = all)')
        ax[1].plot(g.N, g.cpu, marker='os'[i], color=PAL[i], mfc='white', ls='none')
        ax[2].plot(g.N, g.rss, marker='os'[i], color=PAL[i], mfc='white', ls='none')
    ax[0].plot(g12b.Nn, g12b.M09_fixed, marker='D', color=PAL[6], label='M12 Layer A at fixed (tau, lam)')
    ax[0].plot(g12b.Nn, g12b.layerB_M12.clip(lower=1e-3), marker='^', color=PAL[2], label='Layer B')
    for a, t in zip(ax, ('wall time (s, 16-24 workers)', 'CPU time (s, all workers)', 'peak worker RSS (GB)')):
        a.set_xscale('log'); a.set_yscale('log'); a.set_title(t); a.set_xlabel('households')
        a.set_xticks([200, 500, 1000, 2000, 3960], ['200', '500', '1k', '2k', 'all'])
    ax[0].legend(frameon=False, fontsize=5.5)
    fig.suptitle('Runtime and memory per window vs N (median over C2N, F03, F07a, AV-P6 at 90 %; log axes)', fontsize=8.5)
    fig.tight_layout()
    save(fig, 12, 'runtime_memory', pd.concat([g12.assign(kind='task'), g12b.assign(kind='component')]))

# ---------------------------------------------------------------- 13 energy loss and risk strata
dc = rd(RES, 'cfgA', 'tables', 'fv_decision_compare.csv')
if dc is not None:
    dc = dc[(dc.group == 'london') & dc.bb.isin(PRIMARY)]
    arms = ['M01', 'M03', 'M09', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC+B', 'M14']
    g13 = dc[dc.arm.isin(arms)].groupby(['tau', 'arm']).ratio.agg(['median', 'min', 'max']).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for i, t in enumerate((0.8, 0.9, 0.95)):
        g = g13[g13.tau == t].set_index('arm').reindex(arms)
        x = np.arange(len(arms)) + (i - 1) * 0.25
        ax[0].errorbar(x, g['median'], yerr=[g['median'] - g['min'], g['max'] - g['median']], fmt='osD'[i], color=PAL[i],
                       ms=3.5, elinewidth=0.8, capsize=0, label=f'tau = {t}')
    ax[0].axhline(1, color='#191919', lw=0.8); ax[0].set_xticks(range(len(arms)), arms, rotation=35, ha='right')
    ax[0].set_title('provisioning loss, arm / M12 (median, min-max over backbones)'); ax[0].legend(frameon=False, fontsize=6)
    s = st[(st.level == 0.9) & st.bb.isin(PRIMARY) & st.method.isin(CORE)]
    top = pd.concat([s[s.stratum.isin(['d', 'level', 'ramp']) & (s.bin == 9)].assign(lab=lambda x: x.stratum.map(
        {'d': 'top disagr.', 'level': 'top level', 'ramp': 'top ramp'})),
        s[(s.stratum == 'slot') & (s.bin == 2)].assign(lab='morning'), s[(s.stratum == 'slot') & (s.bin == 6)].assign(lab='evening')])
    g13b = top.groupby(['lab', 'method'])['cov'].median().reset_index()
    labs13 = ['top disagr.', 'top level', 'top ramp', 'morning', 'evening']
    for i, mth in enumerate(CORE):
        g = g13b[g13b.method == mth].set_index('lab').reindex(labs13)
        ax[1].scatter(np.arange(5) + (i - 1.5) * 0.12, 100 * g['cov'], color=CCOL[mth], marker=CMK[mth], s=14, label=CLAB[mth])
    ax[1].axhline(90, color='#191919', lw=0.8); ax[1].set_xticks(range(5), labs13); ax[1].set_ylabel('coverage (%)')
    ax[1].set_title('coverage in forecast-time risk strata (90 %)'); ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, 13, 'energy_risk', pd.concat([g13.assign(panel='loss'), g13b.assign(panel='strata')]))

# ---------------------------------------------------------------- 14 temperature
CA, CB = cmp_('cfgA'), cmp_('cfgB')
rows = []
for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'AgACI'), ('M12', 'CC+B')):
    for lev in (0.9, 0.8):
        m = sel(CA, a, b, lev).merge(sel(CB, a, b, lev), on='bb', suffixes=('_A', '_B'))
        for _, r in m.iterrows():
            rows.append(dict(contrast=f'{a} vs {b}', level=lev, bb=r.bb, IS_A=r.IS_est_A, IS_B=r.IS_est_B,
                             met_A=r.met_any_A, met_B=r.met_any_B))
D14 = pd.DataFrame(rows)
pt = []
for cfg in 'AB':
    d = rd(RES, f'cfg{cfg}', 'point', 'methods_dataset.csv')
    if d is not None:
        d = d[d.method.str.startswith('single:') | (d.method == 'AdaptV')].drop_duplicates(['pool', 'method'])
        d = d[(d.method != 'AdaptV') | d.pool.isin(['P0', 'P6'])]
        d = d[~d.method.str.contains('fm:')]
        d['lab'] = np.where(d.method == 'AdaptV', 'AdaptV(' + d.pool + ')', d.method.str.replace('single:', ''))
        pt.append(d.drop_duplicates('lab')[['lab', 'nmse']].assign(config=cfg))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for i, ct_ in enumerate(D14.contrast.unique()):
    g = D14[D14.contrast == ct_]
    ax[0].scatter(g.IS_A, g.IS_B, s=12, color=PAL[i], marker='osD^vP'[i], label=ct_)
lim = [D14[['IS_A', 'IS_B']].min().min() - 0.01, min(D14[['IS_A', 'IS_B']].max().max() + 0.01, 1.25)]
ax[0].plot(lim, lim, color=GREY, lw=0.7); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel('IS ratio, Config A (persistence temperature)'); ax[0].set_ylabel('IS ratio, Config B (realised, oracle)')
ax[0].legend(frameon=False, fontsize=5.5)
if pt:
    P = pt[0].merge(pt[1], on='lab', suffixes=('_A', '_B')) if len(pt) == 2 else pt[0]
    y = np.arange(len(P))
    ax[1].barh(y - 0.2, P.nmse_A, height=0.4, color=PAL[6], label='Config A')
    ax[1].barh(y + 0.2, P.nmse_B, height=0.4, color=PAL[0], label='Config B (oracle)')
    ax[1].set_yticks(y, P.lab); ax[1].set_xlabel('nMSE'); ax[1].legend(frameon=False, fontsize=6); ax[1].grid(axis='y', visible=False)
    P.to_csv(os.path.join(DAT, 'Fig14_point_AB.csv'), index=False)
fig.suptitle('Temperature configuration: calibration contrasts and point accuracy (A primary, B oracle)', fontsize=8.5)
fig.tight_layout()
save(fig, 14, 'temperature', D14)

# ---------------------------------------------------------------- 15 cross-dataset
rows = []
for src, lab in (('cfgA', 'London full (A)'), ('orig200', 'London 200'), ('ausgrid', 'Ausgrid'), ('ssen', 'SSEN (external)')):
    C = cmp_(src)
    for a, b in (('M12', 'M03'), ('M12', 'M01')):
        g = sel(C, a, b, 0.9)
        g = g[~g.bb.isin(['F07m', 'AV-P3'])]
        for _, r in g.iterrows():
            rows.append(dict(set=lab, contrast=f'{a} vs {b}', bb=r.bb, IS=r.IS_est, lo=r.IS_lo, hi=r.IS_hi,
                             rmsce=100 * r.rmsce_est, met=r.met_any))
D15 = pd.DataFrame(rows)
sets = ['London full (A)', 'London 200', 'Ausgrid', 'SSEN (external)']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for j, ct_ in enumerate(('M12 vs M03', 'M12 vs M01')):
    for x, s in enumerate(sets):
        g = D15[(D15.set == s) & (D15.contrast == ct_)]
        jit = np.linspace(-0.25, 0.25, max(len(g), 1))
        ax[j].scatter(x + jit[:len(g)], g.IS.clip(upper=1.2), s=12, color=[PAL[6] if m else GREY for m in g.met],
                      marker='D', linewidths=0)
        ax[j].plot([x - 0.3, x + 0.3], [g.IS.median()] * 2, color='#191919', lw=1.2)
    ax[j].axhline(1, color='#191919', lw=0.6, ls=':'); ax[j].set_xticks(range(4), sets, rotation=20, ha='right')
    ax[j].set_title(f'IS ratio {ct_} (90 %; dot = backbone; bar = median)')
ax[0].scatter([], [], color=PAL[6], marker='D', label='rule met'); ax[0].scatter([], [], color=GREY, marker='D', label='not met')
ax[0].legend(frameon=False, fontsize=6)
fig.text(0.01, -0.02, 'Full London overlaps the 200-household windows and households (not independent); SSEN is the independent external validation. Values above 1.2 clipped.', fontsize=6, color=GREY)
fig.tight_layout()
save(fig, 15, 'cross_dataset', D15)
