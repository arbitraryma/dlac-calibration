"""Figures for 04/05 and the PDF report -> results/figures/*.png (static; palette slots 1-3 + gray, direct labels)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T, F = 'results/tables', 'results/figures'
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#191919', '#666666'
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#eeeeee', 'grid.linewidth': 0.6, 'savefig.dpi': 170,
                     'figure.facecolor': 'white'})
SCOPES = [('london', 'London (w2, w6, w7)'), ('ausgrid_w3_w6', 'Ausgrid (w3, w6)'), ('ausgrid_w7', 'Ausgrid w7 (diagnostic)')]


def dotplot(pc, rows, fname, title, xlabel='ratio of mean normalised MSE (A / B); < 1 = A better'):
    """rows: list of (label, comparison-name); pooled CI per scope and V."""
    Vs = ['3', '7', '14', '28']
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.32 * len(rows) * 1.0 + 1.6), sharey=True)
    for ax, (sc, st) in zip(axes, SCOPES):
        for j, V in enumerate(Vs):
            for i, (lab, comp) in enumerate(rows):
                g = pc[(pc.scope == sc) & (pc.comparison == comp) & (pc.V.astype(str) == V)]
                if g.empty:
                    continue
                r = g.iloc[0]
                y = i + (j - 1.5) * 0.17
                col = [BLUE, AQUA, ORANGE, INK2][j]
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6, solid_capstyle='round')
                ax.plot(r.ratio, y, 'o', ms=4, color=col, mec='white', mew=0.8, label=f'V = {V}' if i == 0 else None)
        ax.axvline(1, color=INK, lw=0.8)
        ax.set_title(st, fontsize=9, color=INK, loc='left')
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, frameon=False, fontsize=8, loc='lower center', ncol=4)
    fig.savefig(os.path.join(F, fname), bbox_inches='tight')
    plt.close(fig)


def main():
    pc = pd.read_csv(os.path.join(T, 'pilot_comparisons_pooled.csv'))
    dotplot(pc, [('SAP vs Qin-static (rolling)', 'Q1 rolling vs static: SAP vs Qin-static'),
                 ('Slot-SAP vs SAP (slots)', 'Q1 slot vs series: Slot-SAP vs SAP'),
                 ('ridge→EW vs Slot-SAP', 'Q2 ridge->EW vs Slot-SAP'),
                 ('ridge→pooled w vs Slot-SAP', 'Q2 ridge->pooled w vs Slot-SAP'),
                 ('shrink→diag vs Slot-SAP', 'Q2 shrink->diag vs Slot-SAP'),
                 ('Ledoit–Wolf cov vs Slot-SAP', 'Q2 LW cov vs Slot-SAP'),
                 ('FGC global vs Slot-SAP', 'Q2 FGC global vs Slot-SAP'),
                 ('a-only (all-day) vs Slot-SAP', 'Q3 a-only (all-day) vs Slot-SAP')],
            'fig1_conventional.png', 'Figure 1. Rolling updates, slots and conventional regularisation (block-bootstrap 95% CI)')
    dotplot(pc, [('b-only global vs ridge→pooled w', 'Q3 b-only global vs ridge->pooled w'),
                 ('two-way global vs ridge→pooled w', 'Q3 two-way global vs ridge->pooled w'),
                 ('two-way cluster vs ridge→pooled w', 'Q3 two-way cluster (M12-U) vs ridge->pooled w'),
                 ('two-way global vs shrink→diag', 'Q3 two-way global vs shrink->diag'),
                 ('two-way global vs FGC global', 'Q3 two-way global vs FGC global')],
            'fig2_pooling_vs_conventional.png', 'Figure 2. Cross-household risk pooling vs the strongest conventional alternatives')
    dotplot(pc, [('riskK-primary vs global (b-only)', 'Q4 riskK-primary vs global (b-only, ref)'),
                 ('riskK-primary vs random K=30 (b-only)', 'Q4 riskK-primary vs randK30 (b-only, ref)'),
                 ('riskK-primary vs cluster (b-only)', 'Q4 riskK-primary vs cluster (b-only, ref)'),
                 ('riskS-primary vs global (b-only)', 'Q4 riskS-primary vs global (b-only, ref)'),
                 ('riskS-primary vs global (two-way)', 'Q4 riskS-primary vs global (two-way, ref)'),
                 ('riskS-primary vs cluster (two-way)', 'Q4 riskS-primary vs cluster (two-way, ref)'),
                 ('riskS (cur) vs global (two-way, cur)', 'Q4 riskS (cur) vs global (two-way, cur)'),
                 ('cluster vs global (two-way)', 'Q4 cluster vs global (two-way, cur)'),
                 ('cluster vs random partition', 'Q4 cluster vs random partition (two-way, cur)'),
                 ('ref-window target vs current', 'Q4 ref source vs cur source (global two-way)')],
            'fig3_neighbourhoods.png', 'Figure 3. Which households to pool with (matched target source and rule)')
    dotplot(pc, [('M17 household (κ=1) – global tgt', 'Q5 M17 household (hh_shr) vs shared (global target)'),
                 ('M17 household (pure) – global tgt', 'Q5 M17 household (pure) vs shared (global target)'),
                 ('M18 slot – global tgt', 'Q5 M18 slot vs shared (global target)'),
                 ('M19 tree – global tgt', 'Q5 M19 tree vs shared (global target)'),
                 ('M17 household (κ=1) – cluster tgt', 'Q5 M17 hh_shr vs shared (cluster target)'),
                 ('M18 slot – cluster tgt', 'Q5 M18 slot vs shared (cluster target)'),
                 ('M19 tree – cluster tgt', 'Q5 M19 tree vs shared (cluster target)')],
            'fig4_adaptive.png', 'Figure 4. Individualised vs globally shared shrinkage intensity')
    # neighbourhood sensitivity: every target vs global, two-way glob, ref source, V = 7 and 14
    pw = pd.read_csv(os.path.join(T, 'pilot_main.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.5), sharey=True)
    for ax, (sc, st) in zip(axes, SCOPES[:2]):
        g = pw[(pw.scope == sc) & pw.method.str.startswith('tw|') & pw.method.str.contains(':glob@')]
        g = g[g.V.isin([7, 14])]
        g = g.assign(fam=g.method.str.split(':').str[0])
        base = g[g.fam == 'tw|global|ref'].set_index('V').vs_slotsap
        g = g[g.method.str.contains('|ref:', regex=False)]
        g = g.assign(rel=g.vs_slotsap / g.V.map(base))
        order = g.groupby('fam').rel.mean().sort_values().index.tolist()
        for j, V in enumerate([7, 14]):
            h = g[g.V == V].set_index('fam').reindex(order)
            ax.plot(h.rel, np.arange(len(order)) + (j - 0.5) * 0.25, 'o', ms=3.5, color=[BLUE, ORANGE][j], label=f'V = {V}')
        ax.axvline(1, color=INK, lw=0.8)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([o.replace('tw|', '').replace('|ref', '') for o in order], fontsize=6.5)
        ax.invert_yaxis(); ax.set_title(st, fontsize=9, loc='left'); ax.set_xlabel('MSE relative to global target (two-way, ref source)')
    axes[0].legend(frameon=False)
    fig.suptitle('Figure 5. All 54 cross-household targets (two-way, reference-window source) relative to the global target', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'fig5_all_targets.png'), bbox_inches='tight'); plt.close(fig)
    # diagnostics
    st = pd.read_csv(os.path.join(T, 'diag_neighbour_stability.csv'))
    rd = pd.read_csv(os.path.join(T, 'diag_risk_distances.csv'))
    bd = pd.read_csv(os.path.join(T, 'diag_bias_drift.csv'))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for (ds, w), g in st.groupby(['dataset', 'window']):
        axes[0].plot(g.day_lag, g.jaccard_R3_K30, '-o', ms=3, lw=1.5, color=BLUE if ds == 'london' else ORANGE, alpha=0.5 + 0.5 * (w in (7,)))
    axes[0].set_title('Risk-neighbour stability (R3, K=30)', fontsize=9, loc='left'); axes[0].set_xlabel('days after first test day'); axes[0].set_ylabel('Jaccard with day-0 set')
    axes[0].text(25, 0.6, 'London', color=BLUE); axes[0].text(25, 0.5, 'Ausgrid', color=ORANGE)
    r3 = rd[rd.dist == 'R3']
    x = np.arange(len(r3))
    axes[1].bar(x - 0.2, r3.knn30_overlap_profile, 0.38, color=BLUE, label='risk-NN ∩ profile-NN')
    axes[1].bar(x + 0.2, r3.knn30_overlap_random, 0.38, color=GRAY, label='random expectation')
    axes[1].set_xticks(x); axes[1].set_xticklabels([f'{d[:3]} w{w}' for d, w in zip(r3.dataset, r3.window)], fontsize=7)
    axes[1].set_title('Overlap of 30 nearest neighbours', fontsize=9, loc='left'); axes[1].legend(frameon=False, fontsize=7)
    g = bd[(bd.dataset == 'ausgrid') & (bd.window == 7)]
    for j, (n, col) in enumerate([('linG', BLUE), ('gbmG', AQUA), ('gbmL', ORANGE)]):
        axes[2].plot(range(4), g[f'mse_{n}'], '-o', ms=3.5, color=col, label=n)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(['val 1-14', 'val 15-28', 'test 1-14', 'test 15-28'], fontsize=7)
    axes[2].set_title('Ausgrid w7: candidate MSE (std. scale)', fontsize=9, loc='left'); axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle('Figure 6. Diagnostics', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'fig6_diagnostics.png'), bbox_inches='tight'); plt.close(fig)
    # simulation: excess risk over the oracle (%), selected configurations (AR 0.5, V = 7)
    sp = os.path.join(T, 'sim_summary.csv')
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        meth = [('slot_sap:fixed', 'Slot-SAP (no shrinkage)'), ('shr_diag:glob', 'shrink→diag'), ('lw_Q:fixed', 'LW Q'),
                ('fgc_global:glob', 'FGC global'), ('ridge_pool:glob', 'ridge→pooled w'),
                ('tw|global|cur:b_only', 'b-only global'), ('tw|global|cur:glob', 'two-way global'),
                ('tw|cluster|cur:glob', 'two-way profile cluster'), ('tw|global|cur:hh_shr', 'M17 household (hh_shr)'),
                ('tw|riskK|R3|28|30|ref:b_only', 'M14 riskK (b-only)'), ('tw|riskS|R3|28|1.0|ref:b_only', 'M15 riskS (b-only)'),
                ('tw|riskS|R3|28|1.0|ref:glob', 'M16 riskS (two-way)'), ('tw|cluster|cur[true groups]:glob', 'two-way TRUE risk groups (oracle grouping)')]
        cfgs = [('dgp1_ar0.5_V7', 'DGP1\nhomog.'), ('dgp2_ar0.5_V7', 'DGP2\nclustered'), ('dgp3_ar0.5_V7', 'DGP3\ncontinuous'),
                ('dgp4_ar0.5_V7', 'DGP4\ndrift'), ('dgp5_shared_ar0.5_V7', 'DGP5\nshared break'), ('dgp5_hh_ar0.5_V7', 'DGP5\nhh break'),
                ('dgp1_ar0.5_V7_calib', 'DGP1\ncalibrated'), ('dgp2_ar0.5_V7_calib', 'DGP2\ncalibrated')]
        Z = np.full((len(meth), len(cfgs)), np.nan)
        for i, (m, _) in enumerate(meth):
            for j, (c, _) in enumerate(cfgs):
                g = s[(s.config == c) & (s.method == m)]
                if len(g):
                    Z[i, j] = 100 * g.rel_excess_mean.iloc[0]
        fig, ax = plt.subplots(figsize=(10, 5.6))
        from matplotlib.colors import LinearSegmentedColormap
        cm = LinearSegmentedColormap.from_list('seq', ['#eef5fd', '#257de0', '#0b3a75'])
        ax.imshow(Z, cmap=cm, aspect='auto', vmin=0, vmax=np.nanmax(Z))
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                if np.isfinite(Z[i, j]):
                    ax.text(j, i, f'{Z[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                            color='white' if Z[i, j] > 0.55 * np.nanmax(Z) else INK)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([l for _, l in cfgs], fontsize=7.5)
        ax.set_yticks(range(len(meth))); ax.set_yticklabels([l for _, l in meth], fontsize=7.5)
        ax.tick_params(length=0); ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title('Figure 7. Simulation (AR 0.5, V = 7): mean excess risk over the oracle simplex combination, % '
                     '(20 replications; lower is better)', fontsize=9.5, loc='left')
        fig.tight_layout(); fig.savefig(os.path.join(F, 'fig7_simulation.png'), bbox_inches='tight', dpi=150); plt.close(fig)
    print('figures written')


if __name__ == '__main__':
    main()
