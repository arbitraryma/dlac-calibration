"""Final-validation figures F01-F10 (PNG, 200 dpi) + the plotted numbers (figures/data/F??_*.csv).
Colours: fixed method -> hue map from the validated reference categorical palette (never re-cycled):
M12 blue, M03 orange, M09 aqua, M14 violet, M01 grey (neutral reference), baselines yellow / magenta / green / red."""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIL = os.path.dirname(FV)
R = lambda *p: os.path.join(FV, 'results', *p)
TB = lambda *p: os.path.join(PIL, 'results', 'tables', *p)
OUT = os.path.join(FV, 'figures')
DAT = os.path.join(OUT, 'data')
os.makedirs(DAT, exist_ok=True)

COL = {'M12': '#257de0', 'M03': '#f47230', 'M09': '#00b894', 'M14': '#6a4ce2', 'M01': '#8a8a8a',
       'M05': '#f2a600', 'AgACI': '#f2a600', 'M06': '#ee7fac', 'PID-SC': '#ee7fac', 'M07': '#008a17',
       'CC+B': '#ec4647', 'M00': '#191919', 'M04': '#666666', 'M02': '#008a17', 'point': '#191919'}
LAB = {'M00': 'native FM', 'M01': 'M01 global', 'M03': 'M03 global + B', 'M04': 'M04 native + B', 'M05': 'ACI',
       'AgACI': 'AgACI', 'M06': 'Conformal PID', 'PID-SC': 'PID + scorecaster', 'M07': 'CQR', 'CC+B': 'cond. conformal + B',
       'M09': 'M09 Layer A', 'M12': 'M12 = A + B', 'M14': 'M14 = A + pool + B', 'M02': 'M02 individual'}
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT, 'xtick.color': TXT2,
                     'ytick.color': TXT2, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 2, 'figure.dpi': 200})
PRIMARY = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'AV-P0', 'AV-P6']
CONF_P = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
MAIN_C = pd.read_csv(R('main', 'fv_compare_main.csv')); MAIN_C = MAIN_C[MAIN_C.source == 'fv']
EXT_C = pd.read_csv(R('ext', 'fv_compare_ext.csv')); EXT_C = EXT_C[EXT_C.source == 'fv']
NH_C = pd.read_csv(R('nhits', 'fv_compare_nhits.csv')); NH_C = NH_C[NH_C.source == 'fv']
DSN = {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN (external)'}


def save(fig, name, data=None):
    fig.savefig(os.path.join(OUT, f'{name}.png'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    if data is not None:
        data.to_csv(os.path.join(DAT, f'{name}.csv'), index=False)


# ---------------------------------------------------------------- F01 architecture
fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 40)


def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#bbbbbb', lw=1))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=9, fontweight='bold', color=TXT)
    ax.text(x + w / 2, y + h - 6.5, body, ha='center', va='top', fontsize=7.4, color=TXT2, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#888888', lw=1.2))


box(1, 22, 18, 16, 'Any forecaster', 'Track I: point forecast\n(Ridge, LightGBM, N-HiTS,\nChronos-2 / TimesFM mean,\nAdaptV combinations)\nTrack II: native FM\nquantiles', '#f5f5f5')
box(1, 1, 18, 17, 'Forecast-time state', 'level  y-hat\nresidual scale  u\ndisagreement  d =\nSD of 7 pool forecasts\nnative width  nu (FM)', '#f5f5f5')
box(24, 12, 22, 24, 'Global conformal', 'scores of all households,\nrecency window W,\nleave-one-household-out,\nslot-specific, ESS fallback\n(no retraining of the\nforecaster)', '#eef4fc')
box(51, 12, 22, 24, 'Layer A (state)', 'kernel-localised weighted\nquantile around the\nforecast-time state\n(tau, lambda tuned on days\n14-27); ESS >= 100 and\nglobal fallback', '#e6f7f3')
box(78, 12, 21, 24, 'Layer B (household)', 'per-household, per-tail\noffset theta:\nlo - theta u,  hi + theta u\ntheta += eta (miss - a/2)\nfeedback after outcome\n(day-ahead lag)', '#fdf0e8')
arrow(19, 30, 24, 26); arrow(19, 10, 51, 16); arrow(46, 24, 51, 24); arrow(73, 24, 78, 24)
ax.text(88.5, 6.5, 'M12 = global + A + B\n(final candidate; post-confirmatory)', ha='center', fontsize=8, color='#257de0', fontweight='bold')
ax.text(62, 6.5, 'removed: adaptive partial\npooling (M14), shrinkage', ha='center', fontsize=7.4, color=TXT2, style='italic')
save(fig, 'F01_architecture')

# ---------------------------------------------------------------- F02 coverage across disagreement deciles
st = pd.read_csv(R('main', 'fv_strata_main.csv'))
ste = pd.read_csv(R('ext', 'fv_strata_ext.csv'))
st['src'] = 'main'; ste['src'] = 'ext'
S = pd.concat([st, ste])
panels = [('london', 'F01'), ('ausgrid', 'F07a'), ('london', 'TFN'), ('ssen', 'F01')]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
rows = []
for ax, (g, b) in zip(axs, panels):
    d = S[(S.group == g) & (S.bb == b) & (S.level == 0.9) & (S.stratum == 'd')]
    ms = ['M00', 'M01', 'M03', 'M12'] if b in ('C2N', 'TFN') else ['M01', 'M03', 'M09', 'M12']
    for m in ms:
        x = d[d.method == m].sort_values('bin')
        if x.empty:
            continue
        ax.plot(x.bin + 1, 100 * x['cov'], marker='o', ms=3.5, color=COL[m], label=LAB[m] if m != 'M00' else 'TFN native 0.1-0.9 (not 90 %)')
        rows += [dict(dataset=g, bb=b, method=m, decile=int(r.bin) + 1, coverage=r['cov']) for _, r in x.iterrows()]
    ax.axhline(90, color='#aaaaaa', lw=1, ls='--')
    ax.set_title(f'{DSN[g]} - {b}'); ax.set_xlabel('disagreement decile')
    ax.set_xticks([1, 5, 10])
axs[0].set_ylabel('coverage, %  (nominal 90)')
h, l = [], []
for ax in axs:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.12))
save(fig, 'F02_coverage_by_disagreement', pd.DataFrame(rows))

# ---------------------------------------------------------------- F03 household coverage distributions
hh = pd.read_csv(R('figdata', 'hh_coverage.csv.gz'))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
rows = []
for ax, g in zip(axs, ['london', 'ausgrid', 'ssen']):
    d = hh[(hh.group == g) & (hh.bb == 'F07a') & (hh.level == 0.9)]
    for m in ['M01', 'M09', 'M03', 'M12']:
        v = np.sort(100 * d[d.method == m]['cov'].values)
        if not len(v):
            continue
        ax.plot(v, np.linspace(0, 1, len(v)), color=COL[m], label=LAB[m], lw=1.8)
        q = np.quantile(v, [.05, .25, .5, .75, .95])
        rows.append(dict(dataset=g, bb='F07a', method=m, n=len(v), p05=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4],
                         within5=float(np.mean(np.abs(v - 90) <= 5))))
    ax.axvline(90, color='#aaaaaa', lw=1, ls='--')
    ax.set_xlim(75, 100); ax.set_title(f'{DSN[g]}'); ax.set_xlabel('household realised coverage, %')
axs[0].set_ylabel('cumulative share of households')
fig.suptitle('Household realised coverage over 28 test days, Chronos-2 mean point forecast (F07a), 90 %', fontsize=8.5, color=TXT2, y=1.03)
axs[0].legend(loc='upper left')
save(fig, 'F03_household_coverage', pd.DataFrame(rows))

# ---------------------------------------------------------------- F04 interval-score improvement by backbone and dataset
rows = []
for src, C_, bbs in (('London', MAIN_C[MAIN_C.group == 'london'], CONF_P + ['F07m', 'AV-P3', 'TFN', 'C2N']),
                     ('Ausgrid', MAIN_C[MAIN_C.group == 'ausgrid'], CONF_P + ['F07m', 'AV-P3', 'TFN', 'C2N']),
                     ('London', NH_C[NH_C.group == 'london'], ['F06', 'AV-P2', 'AV-P7']),
                     ('Ausgrid', NH_C[NH_C.group == 'ausgrid'], ['F06', 'AV-P2', 'AV-P7']),
                     ('SSEN (external)', EXT_C, PRIMARY + ['F07m', 'AV-P3', 'AV-P2', 'AV-P7', 'TFN', 'C2N'])):
    for b in bbs:
        for B_ in ('M03', 'M01'):
            r = C_[(C_.bb == b) & (C_.level == 0.9) & (C_.A == 'M12') & (C_.B_ == B_)]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(dataset=src, bb=b, vs=B_, est=r.IS_est, lo=r.IS_lo, hi=r.IS_hi))
F4 = pd.DataFrame(rows)
order = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'AV-P0', 'AV-P2', 'AV-P3', 'AV-P6', 'AV-P7', 'C2N', 'TFN']
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
for ax, ds in zip(axs, ['London', 'Ausgrid', 'SSEN (external)']):
    for k, (B_, off) in enumerate((('M03', -0.17), ('M01', 0.17))):
        d = F4[(F4.dataset == ds) & (F4.vs == B_)].set_index('bb').reindex(order).dropna()
        y = np.array([order.index(b) for b in d.index]) + off
        ax.errorbar(100 * (d.est - 1), y, xerr=[100 * (d.est - d.lo).clip(lower=0), 100 * (d.hi - d.est).clip(lower=0)], fmt='o', ms=4,
                    color=COL[B_], label=f'M12 vs {LAB[B_]}', elinewidth=1)
    ax.axvline(0, color='#aaaaaa', lw=1)
    ax.set_title(ds)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order); axs[0].invert_yaxis()
axs[0].legend(loc='lower left', fontsize=8)
fig.supxlabel('interval score change, %  (negative = M12 better; 95 % basic block-bootstrap CI; 90 %)', fontsize=9, color=TXT)
save(fig, 'F04_is_improvement', F4)

# ---------------------------------------------------------------- F05 conditional calibration vs width
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
rows = []
for g, mk in (('london', 'o'), ('ausgrid', 's')):
    d = st[(st.group == g) & st.bb.isin(CONF_P) & (st.level == 0.9) & (st.stratum == 'd')]
    for m in ['M01', 'M03', 'M12']:
        x = d[d.method == m].groupby('bin')[['cov', 'width', 'IS']].median().reset_index()
        axs[0].plot(x.bin + 1, x.width, marker=mk, ms=3.5, color=COL[m], label=f'{LAB[m]} ({DSN[g]})', ls='-' if g == 'london' else ':')
        axs[1].plot(x.bin + 1, 100 * x['cov'], marker=mk, ms=3.5, color=COL[m], ls='-' if g == 'london' else ':')
        rows += [dict(dataset=g, method=m, decile=int(r.bin) + 1, width=r.width, coverage=r['cov'], IS=r.IS) for _, r in x.iterrows()]
axs[0].set_title('mean width by disagreement decile'); axs[0].set_xlabel('disagreement decile'); axs[0].set_ylabel('width (standardised)')
axs[1].set_title('coverage by disagreement decile'); axs[1].set_xlabel('disagreement decile'); axs[1].set_ylabel('coverage, %')
axs[1].axhline(90, color='#aaaaaa', lw=1, ls='--')
axs[0].legend(fontsize=7, loc='upper left')
fig.suptitle('Median over the 7 primary Track I backbones, 90 % (solid: London, dotted: Ausgrid)', fontsize=8.5, color=TXT2, y=1.02)
save(fig, 'F05_conditional_calibration_width', pd.DataFrame(rows))

# ---------------------------------------------------------------- F06 online calibration trajectories
tr = pd.read_csv(R('figdata', 'trajectory.csv.gz'))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
rows = []
for ax, g in zip(axs, ['london', 'ausgrid', 'ssen']):
    d = tr[(tr.group == g) & tr.bb.isin(PRIMARY)]
    for m in ['M01', 'M09', 'M03', 'M12']:
        x = d[d.method == m].groupby('day').rmsce_cum.median()
        ax.plot(x.index + 1, 100 * x.values, color=COL[m], label=LAB[m])
        rows += [dict(dataset=g, method=m, day=int(k) + 1, rmsce_cum=v) for k, v in x.items()]
    ax.set_title(DSN[g]); ax.set_xlabel('test day')
axs[0].set_ylabel('household RMSCE of cumulative\ncoverage, pp (median over backbones)')
axs[0].legend(loc='upper right', fontsize=8)
save(fig, 'F06_online_trajectories', pd.DataFrame(rows))

# ---------------------------------------------------------------- F07 cold-start adaptation curves
cd = pd.concat([pd.read_csv(f) for f in glob.glob(R('cold', '*.csv'))])
cd['ds'] = cd.cell.str.split('_').str[0]
cd['D'] = cd.D.astype(str)
fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.4), sharex=True)
rows = []
for i, b in enumerate(['C2N', 'AV-P6']):
    for j, D in enumerate(['0', '7', 'none']):
        ax = axs[i, j]
        d = cd[(cd.bb == b) & (cd.D == D)]
        for m in ['M01', 'M02', 'M03', 'M12', 'M14']:
            x = d[d.method == m].groupby('horizon').apply(lambda z: np.sqrt(np.average(z.rmsce ** 2, weights=z.n_targets)))
            if x.empty:
                continue
            ax.plot(x.index, 100 * x.values, marker='o', ms=3, color=COL[m], label=LAB[m])
            rows += [dict(bb=b, D=D, method=m, horizon=int(k), rmsce=v) for k, v in x.items()]
        ax.set_xscale('log'); ax.set_xticks([1, 3, 7, 14, 28]); ax.set_xticklabels(['1', '3', '7', '14', '28'])
        ax.set_title(f'{b}, own history D = {D if D != "none" else "none (unseen)"}')
        if i == 1:
            ax.set_xlabel('first h test days')
    axs[i, 0].set_ylabel('target RMSCE, pp')
h, l = [], []
for a_ in axs.flat:
    for hh_, ll_ in zip(*a_.get_legend_handles_labels()):
        if ll_ not in l:
            h.append(hh_); l.append(ll_)
fig.legend(h, l, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.05))
fig.suptitle('Cold-start targets (30 % of households), London + Ausgrid pooled, 90 %', fontsize=8.5, color=TXT2)
save(fig, 'F07_cold_start', pd.DataFrame(rows))

# ---------------------------------------------------------------- F08 decision loss
DC = pd.read_csv(TB('fv_decision_compare.csv'))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
arms = ['M01', 'M03', 'M05', 'M06', 'PID-SC', 'M07', 'CC+B', 'M14']
rows = []
for ax, g in zip(axs, ['london', 'ausgrid', 'ssen']):
    d = DC[(DC.group == g) & DC.bb.isin(PRIMARY)]
    for k, a in enumerate(arms):
        for t, mk in ((0.8, 'o'), (0.9, 's'), (0.95, 'D')):
            x = d[(d.arm == a) & (d.tau == t)]
            if x.empty:
                continue
            med = 100 * (x.ratio.median() - 1)
            ax.plot(med, k + {0.8: -0.2, 0.9: 0, 0.95: 0.2}[t], mk, color=COL[a], ms=4.5, mfc='white' if t == 0.8 else COL[a])
            rows.append(dict(dataset=g, arm=a, tau=t, median_ratio=x.ratio.median(), n=len(x), worse=int((x.diff_lo > 0).sum())))
    ax.axvline(0, color='#aaaaaa', lw=1)
    ax.set_title(DSN[g])
axs[0].set_yticks(range(len(arms))); axs[0].set_yticklabels([LAB[a] for a in arms]); axs[0].invert_yaxis()
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker=m, ls='', color='#666666', mfc=f) for m, f in (('o', 'white'), ('s', '#666666'), ('D', '#666666'))],
           ['tau 0.8 (4:1)', 'tau 0.9 (9:1)', 'tau 0.95 (19:1)'], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.14))
fig.supxlabel('decision loss of the arm relative to M12, %  (positive = M12 lower loss; median over primary backbones)', fontsize=9, color=TXT)
save(fig, 'F08_decision_loss', pd.DataFrame(rows))

# ---------------------------------------------------------------- F09 external validation
rows = []
for b in PRIMARY + ['C2N', 'TFN']:
    for B_ in ['M03', 'M01', 'M05', 'AgACI', 'M06', 'PID-SC', 'CC+B']:
        r = EXT_C[(EXT_C.bb == b) & (EXT_C.level == 0.9) & (EXT_C.A == 'M12') & (EXT_C.B_ == B_)]
        if len(r):
            r = r.iloc[0]
            rows.append(dict(bb=b, vs=B_, IS=r.IS_est, IS_lo=r.IS_lo, IS_hi=r.IS_hi, sce=r.sce_est, rmsce=r.rmsce_est, met=r.met_any))
F9 = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
bbs = PRIMARY + ['C2N', 'TFN']
for k, B_ in enumerate(['M03', 'M01', 'AgACI', 'PID-SC', 'CC+B']):
    d = F9[F9.vs == B_].set_index('bb').reindex(bbs)
    y = np.arange(len(bbs)) + (k - 2) * 0.12
    axs[0].plot(100 * (d.IS - 1), y, 'o', ms=3.8, color=COL[B_], label=LAB[B_])
    axs[1].plot(100 * d.sce, y, 'o', ms=3.8, color=COL[B_])
axs[0].axvline(0, color='#aaaaaa', lw=1); axs[1].axvline(0, color='#aaaaaa', lw=1)
axs[0].axvline(-1, color='#aaaaaa', lw=0.8, ls=':'); axs[1].axvline(-1, color='#aaaaaa', lw=0.8, ls=':')
axs[0].set_yticks(range(len(bbs))); axs[0].set_yticklabels(bbs); axs[0].invert_yaxis()
axs[0].set_xlabel('IS change, M12 vs baseline, %'); axs[1].set_xlabel('SCE_max change, M12 vs baseline, pp')
axs[0].set_title('SSEN: interval score (90 %)'); axs[1].set_title('SSEN: worst disagreement-decile error')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.07))
fig.text(0.5, -0.12, 'ACI and Conformal PID are in the data file (their IS contrasts differ from AgACI by 0.2 % and 1.1 % at most). Dotted lines: IS ratio 0.99 and SCE -1 pp thresholds.', ha='center', fontsize=7.5, color=TXT2)
save(fig, 'F09_external_validation', F9)

# ---------------------------------------------------------------- F10 calibration performance vs compute
cp = pd.read_csv(TB('fv_compute.csv'))
cp = cp[(cp.level == 0.9) & (cp.track == 'I')]
tim = {'M01': cp.t_M01.median(), 'M03': cp.t_M01.median(), 'M05': cp.t_M01.median() + cp.t_ACI_all.median(),
       'AgACI': cp.t_M01.median() + cp.t_AgACI.median(), 'PID-SC': cp.t_M01.median() + cp.t_PIDSC.median(),
       'CC+B': cp.t_CC.median(), 'M12': cp.t_M12_tuned_est.median(), 'M14': cp.t_M12_tuned_est.median() + cp.t_M14_extra.median()}
ISr = {}
for m in tim:
    if m == 'M01':
        ISr[m] = 1.0
        continue
    if m == 'M12':
        x = MAIN_C[(MAIN_C.level == 0.9) & (MAIN_C.A == 'M12') & (MAIN_C.B_ == 'M01') & MAIN_C.bb.isin(CONF_P)]
        ISr[m] = x.IS_est.median(); continue
    x = MAIN_C[(MAIN_C.level == 0.9) & (MAIN_C.A == 'M12') & (MAIN_C.B_ == m) & MAIN_C.bb.isin(CONF_P)]
    y = MAIN_C[(MAIN_C.level == 0.9) & (MAIN_C.A == 'M12') & (MAIN_C.B_ == 'M01') & MAIN_C.bb.isin(CONF_P)]
    if m == 'M14':
        z = MAIN_C[(MAIN_C.level == 0.9) & (MAIN_C.A == 'M14') & (MAIN_C.B_ == 'M12') & MAIN_C.bb.isin(CONF_P)]
        ISr[m] = y.IS_est.median() * z.IS_est.median(); continue
    ISr[m] = y.IS_est.median() / x.IS_est.median()
F10 = pd.DataFrame([dict(method=m, seconds=tim[m], IS_vs_M01=ISr[m]) for m in tim])
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for _, r in F10.iterrows():
    ax.plot(r.seconds, 100 * (r.IS_vs_M01 - 1), 'o', ms=7, color=COL[r.method], mec='white', mew=1.5)
    if r.method in ('M05', 'AgACI'):
        continue
    off = {'M01': (6, 8), 'M03': (6, -10), 'M05': (6, 2), 'AgACI': (6, 14), 'PID-SC': (6, 4), 'CC+B': (-20, 8), 'M12': (-50, -14), 'M14': (8, 4)}[r.method]
    ax.annotate('M01 global, ACI, AgACI' if r.method == 'M01' else LAB[r.method], (r.seconds, 100 * (r.IS_vs_M01 - 1)), xytext=off, textcoords='offset points', fontsize=7.5, color=TXT)
ax.set_xscale('log'); ax.set_xlabel('calibration seconds per window (1 core, median; log scale)')
ax.set_ylabel('IS vs global conformal, %\n(median, confirmatory Track I, 90 %)')
ax.axhline(0, color='#aaaaaa', lw=1)
save(fig, 'F10_performance_vs_cost', F10)
print('figures written')
