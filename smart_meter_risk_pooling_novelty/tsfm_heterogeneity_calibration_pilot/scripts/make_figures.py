"""Figures 1-14 (results/figures/*.png) from results/tables, results/figdata, results/cold, results/sim, results/info.
All confirmatory-cell figures pool the 12 held-out cells (London 6 + Ausgrid 6 windows); 90 % unless stated."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, 'results')
OUT = os.path.join(R, 'figures'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.edgecolor': '#888888',
                     'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
# fixed method -> colour (categorical order, never cycled); grey for raw
COL = {'M00': '#8c8c8c', 'M01': '#2a6fdb', 'M04': '#7fb2f0', 'M03': '#7fb2f0', 'M05': '#1b9e77', 'M06': '#66a61e',
       'M07': '#a6761d', 'M12': '#e6862a', 'M14': '#b2182b', 'M15': '#7b3294', 'M10': '#c2a5cf', 'EBq': '#5e3c99'}
LAB = {'M00': 'raw native (M00)', 'M01': 'pooled conformal (M01)', 'M04': 'raw + Layer B (M04)',
       'M03': 'M01 + Layer B (M03)', 'M05': 'ACI (M05)', 'M06': 'Conformal PID (M06)', 'M07': 'CQR (M07)',
       'M12': 'Layer A + B (M12)', 'M14': 'Layer A + pooling + B (M14)', 'M15': 'HA shrinkage + B (M15)',
       'M10': 'partial pooling (M10)', 'EBq': 'quantile shrinkage (EBq)'}
ALIAS = {'M04': 'M00+B', 'M03': 'M01+B', 'M12': 'M09+B', 'M14': 'M11+B', 'M13': 'M10+B'}
BBL = {'C2N': 'Chronos-2 (native)', 'TFN': 'TimesFM-2.5 (native*)', 'F01': 'Ridge G', 'F02': 'Ridge L',
       'F03': 'LightGBM G', 'F05': 'LightGBM L', 'F06': 'N-HiTS G', 'F07a': 'Chronos-2 q-avg pt', 'F07m': 'Chronos-2 median pt',
       'F08': 'TimesFM-2.5 mean pt', 'AV-P0': 'AdaptV P0', 'AV-P3': 'AdaptV P3', 'AV-P6': 'AdaptV P6',
       'AV-P2': 'AdaptV P2', 'AV-P7': 'AdaptV P7'}
DSL = {'london': 'London (LCL)', 'ausgrid': 'Ausgrid'}


def mname(m):
    return ALIAS.get(m, m)


def save(fig, n, name):
    fig.savefig(os.path.join(OUT, f'fig{n:02d}_{name}.png'))
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(11, 2.3)); ax.axis('off'); ax.grid(False)
    steps = [('Frozen forecaster', 'FM native quantiles\nor point forecast ŷ'),
             ('Scores', 'R⁻=(L⁰−y)/u, R⁺=(y−U⁰)/u\nscale u: hist / native / fit'),
             ('Layer A', 'kernel localisation on\nstates (ν, d, ŷ)'),
             ('Partial pooling', 'F̃ = (1−ρ)F̂ᵢ + ρF̂_G,−i\nρ = κ/(n*+κ)  or  ρ_HA'),
             ('Layer B', 'per-household, per-tail\nθ ← θ + η(miss − α/2)'),
             ('Interval', '[L⁰ − u(q̂⁻+θ⁻),\n U⁰ + u(q̂⁺+θ⁺)]')]
    for i, (t, s) in enumerate(steps):
        x = i * 1.8
        ax.add_patch(FancyBboxPatch((x, 0), 1.5, 1, boxstyle='round,pad=0.02,rounding_size=0.08', fc='#f3f6fb',
                                    ec='#2a6fdb' if i in (2, 3, 4) else '#888888', lw=1.2))
        ax.text(x + 0.75, 0.72, t, ha='center', va='center', fontweight='bold')
        ax.text(x + 0.75, 0.33, s, ha='center', va='center', fontsize=7.5)
        if i < len(steps) - 1:
            ax.annotate('', (x + 1.78, 0.5), (x + 1.52, 0.5), arrowprops=dict(arrowstyle='->', color='#555555'))
    ax.text(0, -0.25, 'Calibration data for day k: scores of days [k−W, k) of all households (batched day-ahead feedback); '
            'all tuning on validation days 14–27; evaluation on test days 28–55.', fontsize=7.5, color='#444444')
    ax.set_xlim(-0.1, 10.7); ax.set_ylim(-0.35, 1.1)
    save(fig, 1, 'workflow')


def main():
    M = pd.read_csv(os.path.join(R, 'tables/confirmatory_methods.csv'))
    T = pd.read_csv(os.path.join(R, 'tables/confirmatory_tests.csv'))
    bins = pd.read_csv(os.path.join(R, 'figdata/confirmatory_bins.csv.gz'))
    hh = pd.read_csv(os.path.join(R, 'figdata/confirmatory_hh.csv.gz'))
    daily = pd.read_csv(os.path.join(R, 'figdata/confirmatory_daily.csv.gz'))
    fig1()
    FM = ['C2N', 'TFN']
    # ---- fig 2: raw vs calibrated (coverage split into tails, width)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    meths = ['M00', 'M04', 'M01', 'M12', 'M14']
    for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
        ax = axes[j]
        sub = hh[(hh.dataset == ds) & (hh.bb == bb) & (hh.level == 0.9)]
        for i, m in enumerate(meths):
            s = sub[sub.method == mname(m)]
            lo, hi = s.miss_lo.mean() * 100, s.miss_hi.mean() * 100
            ax.barh(i, lo, color='#2a6fdb', height=0.6); ax.barh(i, hi, left=lo, color='#e6862a', height=0.6)
            ax.text(lo + hi + 0.3, i, f'{100 - lo - hi:.1f}% cov, w={s.width.mean():.2f}', va='center', fontsize=7)
        ax.axvline(10, color='#333333', ls='--', lw=0.8)
        ax.set_yticks(range(len(meths))); ax.set_yticklabels([LAB[m] for m in meths])
        ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5); ax.set_xlim(0, 30); ax.set_xlabel('miss rate (%)')
    axes[0].barh([], [], color='#2a6fdb', label='below lower bound'); axes[0].barh([], [], color='#e6862a', label='above upper bound')
    axes[0].legend(loc='lower right', fontsize=7)
    fig.suptitle('Fig. 2  Raw vs calibrated FM intervals at 90 % (held-out cells): tail misses, coverage and mean width '
                 '(standardised units); dashed = nominal 10 % miss. *TimesFM base is its 80 % pair', fontsize=9)
    save(fig, 2, 'raw_vs_calibrated')
    # ---- fig 3: household coverage distributions
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
    meths = ['M00', 'M01', 'M04', 'M03', 'M12', 'M14']
    for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
        ax = axes[j]
        sub = hh[(hh.dataset == ds) & (hh.bb == bb) & (hh.level == 0.9)]
        data = [sub[sub.method == mname(m)].cover.values * 100 for m in meths]
        bp = ax.boxplot(data, vert=True, widths=0.6, patch_artist=True, showfliers=False, whis=(5, 95))
        for p, m in zip(bp['boxes'], meths):
            p.set_facecolor(COL[m]); p.set_alpha(0.75)
        for med in bp['medians']:
            med.set_color('#222222')
        ax.axhline(90, color='#333333', ls='--', lw=0.8); ax.axhspan(85, 95, color='#cccccc', alpha=0.25, lw=0)
        ax.set_xticks(range(1, len(meths) + 1)); ax.set_xticklabels(meths, rotation=0, fontsize=7.5)
        ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5)
    axes[0].set_ylabel('household test coverage (%)')
    fig.suptitle('Fig. 3  Individual (household) coverage, held-out cells, 90 %: boxes = IQR, whiskers = 5–95 %; '
                 'band = ±5 pp', fontsize=9)
    save(fig, 3, 'household_coverage')

    # ---- fig 4 / 5: coverage across deciles of d / nu
    def decile_fig(axis, n, name, title, bbs=FM):
        fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
        meths = ['M00', 'M01', 'M04', 'M12', 'M14']
        for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in bbs]):
            ax = axes[j]
            sub = bins[(bins.dataset == ds) & (bins.bb == bb) & (bins.level == 0.9) & (bins.axis == axis)]
            for m in meths:
                s = sub[sub.method == mname(m)].groupby('bin')[['covered', 'n']].sum()
                if s.empty:
                    continue
                ax.plot(s.index + 1, s.covered / s.n * 100, marker='o', ms=3.5, lw=1.6, color=COL[m], label=LAB[m])
            ax.axhline(90, color='#333333', ls='--', lw=0.8)
            ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5); ax.set_xlabel(f'{title.split()[-1] if "(" not in title else "ν"} decile (1 = lowest)')
            ax.set_xticks(range(1, 11))
        axes[0].set_ylabel('coverage (%)'); axes[0].legend(fontsize=6.5, loc='lower left')
        fig.suptitle(f'Fig. {n}  Coverage across {title} deciles (thresholds from validation days), held-out cells, 90 %',
                     fontsize=9)
        save(fig, n, name)
    decile_fig('d', 4, 'coverage_by_disagreement', 'disagreement d')
    decile_fig('nu', 5, 'coverage_by_native_uncertainty', 'native uncertainty ν (Chronos-2 80 % width)')
    # ---- fig 6: interval score and width across backbones / methods (per-decile IS not stored)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    meths = ['M01', 'M03', 'M05', 'M06', 'M07', 'M12', 'M14']
    bbs = ['C2N', 'TFN', 'F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
    for ax, ds in zip(axes, ('london', 'ausgrid')):
        sub = M[(M.dataset == ds) & (M.level == 0.9)]
        ref = sub[sub.method == 'M01'].set_index('bb').wink
        for k, m in enumerate(meths):
            s = sub[sub.method == mname(m)].set_index('bb').wink.reindex(bbs)
            ax.scatter(np.arange(len(bbs)) + (k - 3) * 0.09, (s / ref.reindex(bbs) - 1) * 100, color=COL[m], s=18,
                       label=LAB[m], zorder=3)
        ax.axhline(0, color='#333333', lw=0.8)
        ax.set_xticks(range(len(bbs))); ax.set_xticklabels([BBL[b] for b in bbs], rotation=35, ha='right', fontsize=7.5)
        ax.set_ylabel('interval score vs M01 (%)'); ax.set_title(DSL[ds], fontsize=9)
    axes[1].legend(fontsize=6.5, ncol=2)
    fig.suptitle('Fig. 6  Interval (Winkler) score relative to pooled conformal M01, per backbone, held-out cells, 90 % '
                 '(lower = better)', fontsize=9)
    save(fig, 6, 'interval_score_by_backbone')
    # ---- fig 7: 2-D nu x d heatmaps
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
    for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
        for i, m in enumerate(['M01', 'M14']):
            ax = axes[i, j]; ax.grid(False)
            s = bins[(bins.dataset == ds) & (bins.bb == bb) & (bins.level == 0.9) & (bins.axis == 'nud') &
                     (bins.method == mname(m))].groupby('bin')[['covered', 'n']].sum()
            g = (s.covered / s.n * 100).reindex(range(9)).values.reshape(3, 3)
            im = ax.imshow(g - 90, cmap='RdBu', vmin=-6, vmax=6, origin='lower')
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f'{g[a, b]:.1f}', ha='center', va='center', fontsize=7.5)
            ax.set_xticks(range(3)); ax.set_xticklabels(['low d', 'mid', 'high d'], fontsize=7)
            ax.set_yticks(range(3)); ax.set_yticklabels(['low ν', 'mid', 'high ν'], fontsize=7)
            ax.set_title(f'{DSL[ds]} · {BBL[bb]}\n{LAB[m]}', fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.6, label='coverage − 90 (pp)')
    fig.suptitle('Fig. 7  Coverage (%) by native-uncertainty × disagreement terciles, held-out cells, 90 %', fontsize=9)
    save(fig, 7, 'nu_d_heatmaps')
    # ---- fig 8: cold start
    cf = glob.glob(os.path.join(R, 'cold', '*.csv'))
    if cf:
        C = pd.concat([pd.read_csv(f) for f in cf])
        C['dataset'] = C.cell.str.split('_').str[0]
        fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=False)
        cm = ['M00', 'M01', 'M02', 'M04', 'M10', 'M12', 'M14', 'M15']
        for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in ('C2N', 'AV-P6')]):
            ax = axes[j]
            sub = C[(C.dataset == ds) & (C.bb == bb) & (C.horizon == 28)]
            for m in cm:
                s = sub[sub.method == m].groupby('D').rmsce.mean() * 100
                if len(s):
                    ax.plot(s.index, s.values, marker='o', ms=3.5, color=COL.get(m, '#444444'), label=LAB.get(m, m))
            ax.set_xscale('symlog', linthresh=1); ax.set_xticks([0, 1, 3, 7, 14, 28]); ax.set_xticklabels([0, 1, 3, 7, 14, 28])
            ax.set_xlabel('own feedback days before test (D)'); ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5)
        axes[0].set_ylabel('target-household RMSCE (pp)'); axes[0].legend(fontsize=6, loc='upper right')
        fig.suptitle('Fig. 8  Cold start: calibration of 30 % held-out target households over the 28 test days, 90 %',
                     fontsize=9)
        save(fig, 8, 'cold_start')
    # ---- fig 9 / 10: pooling intensity (simulation + real-data diagnostics)
    sims = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'sim', 'sim_S*.csv'))])
    info = pd.read_csv(os.path.join(R, 'tables/task_info.csv')) if os.path.exists(os.path.join(R, 'tables/task_info.csv')) else None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    s = sims[(sims.level == 0.9)]
    order = ['S1', 'S2', 'S4', 'S3', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']
    for k, N in enumerate((50, 200)):
        a = s[(s.N == N) & (s.method == 'HA')].groupby('setting').ha_rho_med.mean().reindex(order)
        o = s[(s.N == N) & (s.method == 'oracle-rho')].groupby('setting').oracle_rho.mean().reindex(order)
        axes[0].plot(range(len(order)), a.values, marker='o', color=['#2a6fdb', '#b2182b'][k], label=f'HA ρ (median), N={N}')
        axes[0].plot(range(len(order)), o.values, marker='x', ls=':', color=['#2a6fdb', '#b2182b'][k], label=f'oracle ρ, N={N}')
    axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels(order); axes[0].set_ylabel('pooling intensity ρ')
    axes[0].set_title('Simulation: estimated vs oracle ρ (S1 hom., S2 → S3 increasing heterogeneity)', fontsize=8)
    axes[0].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    if info is not None:
        ii = info[info.bb.isin(['C2N', 'TFN'])]
        for k, ds in enumerate(('london', 'ausgrid')):
            q = ii[ii.dataset == ds]
            axes[1].scatter(q.ess_i_med, q.kappa_M10 / (q.ess_i_med / q.deff + q.kappa_M10), color=['#2a6fdb', '#e6862a'][k],
                            s=18, label=f'{DSL[ds]}: PP-n ρ at median ESS')
        axes[1].set_xlabel('median individual kernel ESS (scores)'); axes[1].set_ylabel('ρ = κ/(n*+κ)')
        axes[1].set_title('Held-out tasks (FM, both levels): selected κ implies ρ', fontsize=8); axes[1].legend(fontsize=6.5)
    fig.suptitle('Fig. 9  Pooling intensity versus individual sample size', fontsize=9)
    save(fig, 9, 'pooling_vs_sample_size')
    if info is not None:
        fig, ax = plt.subplots(figsize=(5.5, 3.3))
        for k, bb in enumerate(['C2N', 'TFN', 'AV-P6', 'F03']):
            q = info[(info.bb == bb)]
            ax.scatter(q.tau2_med, q.rho_ha_med, s=16, color=['#2a6fdb', '#b2182b', '#e6862a', '#1b9e77'][k], label=BBL[bb])
        ax.set_xscale('symlog', linthresh=1e-3)
        ax.set_xlabel('estimated between-household heterogeneity τ̂² (median over slot-days, upper tail)')
        ax.set_ylabel('median HA ρ (upper tail)'); ax.legend(fontsize=7)
        ax.set_title('Fig. 10  HA pooling intensity vs estimated heterogeneity (held-out tasks)', fontsize=9)
        save(fig, 10, 'pooling_vs_heterogeneity')
    # ---- fig 11: shift recovery (daily coverage), C2N, both datasets
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), sharex=True)
    for i, bb in enumerate(['C2N', 'TFN']):
        for j, ds in enumerate(('london', 'ausgrid')):
            ax = axes[i, j]
            sub = daily[(daily.dataset == ds) & (daily.bb == bb) & (daily.level == 0.9)]
            for m in ['M00', 'M01', 'M04', 'M05', 'M06', 'M14']:
                s = sub[sub.method == mname(m)].groupby('day').cover.mean() * 100
                ax.plot(s.index, s.values, lw=1.3 if m != 'M14' else 2, color=COL[m], label=LAB[m])
            ax.axhline(90, color='#333333', ls='--', lw=0.8); ax.axvspan(8, 27.5, color='#eeeeee', lw=0)
            ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5)
            if i == 1:
                ax.set_xlabel('interval day (8–27 validation, 28–55 test)')
    fig.supylabel('daily coverage, mean over 6 cells (%)', fontsize=8.5)
    axes[0, 0].legend(fontsize=6.5, ncol=2, loc='lower right')
    fig.suptitle('Fig. 11  Daily coverage paths (adaptation and recovery), held-out cells, 90 %', fontsize=9)
    save(fig, 11, 'daily_coverage')
    # ---- fig 12: model-agnostic heatmap (M14 vs M01: RMSCE diff, IS ratio)
    bbs = ['C2N', 'TFN', 'F01', 'F03', 'F05', 'F07a', 'F07m', 'F08', 'AV-P0', 'AV-P3', 'AV-P6']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (metric, lab, cmap, v) in zip(axes, [('rmsce', 'RMSCE M14 − M01 (pp)', 'RdBu', 2),
                                                 ('sce', 'SCE_max(d) M14 − M01 (pp)', 'RdBu', 8),
                                                 ('wink', 'IS ratio M14 / M01 − 1 (%)', 'RdBu', 12)]):
        ax.grid(False)
        G = np.full((2, len(bbs)), np.nan)
        for a, ds in enumerate(('london', 'ausgrid')):
            for b, bb in enumerate(bbs):
                x = M[(M.dataset == ds) & (M.bb == bb) & (M.level == 0.9)].set_index('method')[metric]
                if 'M11+B' in x and 'M01' in x:
                    G[a, b] = (x['M11+B'] / x['M01'] - 1) * 100 if metric == 'wink' else (x['M11+B'] - x['M01']) * 100
        im = ax.imshow(G, cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto')
        for a in range(2):
            for b in range(len(bbs)):
                if np.isfinite(G[a, b]):
                    ax.text(b, a, f'{G[a, b]:.1f}', ha='center', va='center', fontsize=6.5)
        ax.set_yticks([0, 1]); ax.set_yticklabels(['London', 'Ausgrid'], fontsize=7.5)
        ax.set_xticks(range(len(bbs))); ax.set_xticklabels([BBL[b] for b in bbs], rotation=60, ha='right', fontsize=6.5)
        ax.set_title(lab + '\n(blue = M14 better)', fontsize=8)
    fig.suptitle('Fig. 12  Model-agnostic effect of the proposed stack (M14) vs pooled conformal (M01), held-out cells, 90 %',
                 fontsize=9, y=1.06)
    save(fig, 12, 'model_agnostic_heatmap')
    # ---- fig 13: coverage vs efficiency
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=False)
    meths = ['M00', 'M01', 'M03', 'M04', 'M05', 'M06', 'M07', 'M12', 'M14', 'M15', 'M10', 'EBq']
    for j, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
        ax = axes[j]
        sub = M[(M.dataset == ds) & (M.bb == bb) & (M.level == 0.9)].set_index('method')
        for m in meths:
            if mname(m) in sub.index:
                r = sub.loc[mname(m)]
                ax.scatter(r.rmsce * 100, r.wink, color=COL.get(m, '#444'), s=22, zorder=3)
                ax.annotate(m, (r.rmsce * 100, r.wink), fontsize=6, xytext=(2, 2), textcoords='offset points')
        ax.set_xlabel('RMSCE (pp)'); ax.set_title(f'{DSL[ds]} · {BBL[bb]}', fontsize=8.5)
    axes[0].set_ylabel('interval score')
    fig.suptitle('Fig. 13  Household calibration vs interval efficiency (lower-left is better), held-out cells, 90 %',
                 fontsize=9)
    save(fig, 13, 'calibration_vs_efficiency')
    # ---- fig 14: forest plot of matched comparisons (basic bootstrap CIs)
    comps = [('M04', 'M00', 'H1 raw+B vs raw'), ('M09', 'M01', 'H2 Layer A'), ('A7', 'A6', 'H3 +disagreement'),
             ('M10', 'M01', 'H4 pooling vs global'), ('M10', 'M02', 'H4 pooling vs individual'),
             ('M11', 'M09', 'H5 pooling after A'), ('M14', 'M12', 'H6 M14 vs M12'), ('M14', 'M04', 'H6 M14 vs raw+B'),
             ('M15', 'M14', 'H8 HA vs PP-n'), ('M14', 'M05', 'M14 vs ACI'), ('M14', 'M06', 'M14 vs PID')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    tt = T[(T.level == 0.9)]
    for ax, metric, lab in zip(axes, ('rmsce', 'sce', 'wink'), ('Δ RMSCE (pp)', 'Δ SCE_max over d-deciles (pp)',
                                                                 'IS ratio − 1 (%)')):
        y = 0
        yt, yl = [], []
        for A, Bm, nm in comps:
            for k, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
                r = tt[(tt.A == A) & (tt.B == Bm) & (tt.dataset == ds) & (tt.bb == bb) & (tt.metric == metric)]
                if r.empty:
                    continue
                r = r.iloc[0]
                sc = (lambda v: (v - 1) * 100) if metric == 'wink' else (lambda v: v * 100)
                cc = ['#2a6fdb', '#b2182b', '#7fb2f0', '#e6862a'][k]
                ax.hlines(y - k * 0.18, sc(r.ci_lo_basic), sc(r.ci_hi_basic), color=cc, lw=1.4)
                ax.plot(sc(r.effect), y - k * 0.18, 'o', ms=3, color=cc)
            yt.append(y - 0.27); yl.append(nm); y -= 1
        ax.axvline(0, color='#333333', lw=0.8); ax.set_xlabel(lab)
    axes[0].set_yticks(yt); axes[0].set_yticklabels(yl, fontsize=7.5)
    for k, (ds, bb) in enumerate([(d, b) for d in ('london', 'ausgrid') for b in FM]):
        axes[2].plot([], [], 'o', color=['#2a6fdb', '#b2182b', '#7fb2f0', '#e6862a'][k], label=f'{DSL[ds]} · {BBL[bb]}')
    fig.legend(*axes[2].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle('Fig. 14  Matched comparisons, A − B (negative = A better), 95 % basic block-bootstrap CIs '
                 '(segments) and plug-in estimates (dots), held-out cells, 90 %', fontsize=9)
    save(fig, 14, 'matched_comparisons')
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
