"""Figures from stage-2 output (SlotRA-CV weights and per-household gains).

  (a) heatmap: average SlotRA-CV weight on Global vs Local candidates by 3-hour slot and test month
  (b) per-household weight trajectories over the test days for a few example households
  (c) gain of SlotRA-CV over SAP (and over best single) vs household mean load and variability

Usage: python figures.py [--config config.yaml] [--set linear+lgbm] [--V 7]
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates
from matplotlib.colors import LinearSegmentedColormap
from common import load_config

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
SEQ = LinearSegmentedColormap.from_list('seq', ['#f4f8fe', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#0e3d7e'])
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 200})
SLOT_LABELS = [f'{3*s:02d}-{3*s+3:02d}h' for s in range(8)]


def windows(cfg, ds):
    out = []
    for js in sorted(glob.glob(os.path.join(cfg['paths']['eval'], f'{ds}_w*.json')),
                     key=lambda p: int(p.split('_w')[-1].split('.')[0])):
        s = json.load(open(js))
        start = pd.Timestamp(s['t0']) + pd.Timedelta(days=s['td'])
        out.append((s, start, js.replace('.json', '')))
    return out


def fig_heatmap(cfg, datasets, cset, V, outdir):
    fig, axes = plt.subplots(len(datasets), 2, figsize=(9, 2.6 * len(datasets)), squeeze=False)
    for r, ds in enumerate(datasets):
        ws = windows(cfg, ds)
        if not ws:
            continue
        names = ws[0][0]['sets'][cset]['names']
        gcols = [i for i, n in enumerate(names) if n.endswith(':Global')]
        lcols = [i for i, n in enumerate(names) if n.endswith(':Local')]
        G, L, labels = [], [], []
        for s, start, stem in ws:
            wm = np.load(stem + '_weights.npz')[f'{cset}|{V}|wmean'].mean(0)     # (S, M)
            G.append(wm[:, gcols].sum(1)); L.append(wm[:, lcols].sum(1))
            labels.append(f'{start:%b %d}')
        for c, (A, title) in enumerate([(np.array(G).T, 'Global'), (np.array(L).T, 'Local')]):
            ax = axes[r, c]
            im = ax.imshow(A, aspect='auto', cmap=SEQ, vmin=0, vmax=max(0.6, float(A.max())))
            ax.set_yticks(range(8)); ax.set_yticklabels(SLOT_LABELS)
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_title(f'{ds}: mean weight on {title} candidates', loc='left')
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                            color='#ffffff' if A[i, j] > 0.45 else INK)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            ax.set_xlabel('test window start'); ax.set_ylabel('time-of-day slot')
    fig.suptitle(f'SlotRA-CV weights by time of day and season (set {cset}, V = {V})', x=0.01, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f'a_weight_heatmap_{cset}_V{V}.png'))
    plt.close(fig)


def fig_trajectories(cfg, ds, cset, V, outdir, window=None, n_hh=3, slots=(1, 6)):
    ws = windows(cfg, ds)
    if not ws:
        return
    s, start, stem = ws[window if window is not None else len(ws) // 2]
    names = s['sets'][cset]['names']
    wex = np.load(stem + '_weights.npz')[f'{cset}|{V}|wex']                  # (nt, nex, S, M)
    ex_ids = np.load(stem + '.npz', allow_pickle=True)['ex_ids']
    days = pd.date_range(start, periods=wex.shape[0], freq='D')
    n_hh = min(n_hh, wex.shape[1])
    fig, axes = plt.subplots(n_hh, len(slots), figsize=(4.2 * len(slots), 1.9 * n_hh), sharex=True, sharey=True,
                             squeeze=False)
    for h in range(n_hh):
        for c, sl in enumerate(slots):
            ax = axes[h, c]
            ax.stackplot(days, wex[:, h, sl, :].T, colors=SERIES[:len(names)], labels=names,
                         edgecolor='#ffffff', linewidth=0.6)
            ax.set_ylim(0, 1); ax.margins(x=0)
            ax.set_title(f'{ex_ids[h]} | slot {SLOT_LABELS[sl]}', loc='left', fontsize=8)
            ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=7))
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %d'))
    axes[0, -1].legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=7)
    fig.suptitle(f'{ds}: daily SlotRA-CV weights for example households ({cset}, V = {V}, test from {start:%Y-%m-%d})',
                 x=0.01, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f'b_trajectories_{ds}_{cset}_V{V}.png'))
    plt.close(fig)


def fig_gain(cfg, datasets, cset, V, outdir):
    fig, axes = plt.subplots(len(datasets), 2, figsize=(9, 2.8 * len(datasets)), squeeze=False)
    for r, ds in enumerate(datasets):
        rows = []
        for s, start, stem in windows(cfg, ds):
            f = np.load(stem + '.npz')
            best = s['best_single']
            slot, sap = f[f'{cset}|{V}|SlotRA-CV|mse'], f[f'{cset}|{V}|SAP|mse']
            rows.append(pd.DataFrame(dict(mean=f['mean_load'], cv=f['sd_load'] / np.maximum(f['mean_load'], 1e-6),
                                          g_sap=1 - slot / sap, g_best=1 - slot / f[f'single|{best}|mse'])))
        if not rows:
            continue
        d = pd.concat(rows)
        for c, (x, xl) in enumerate([('mean', 'mean half-hourly load in training window (kWh, log scale)'),
                                     ('cv', 'coefficient of variation of load (log scale)')]):
            ax = axes[r, c]
            ax.scatter(d[x], 100 * d.g_sap, s=4, color='#84b9f3', alpha=0.45, linewidths=0, rasterized=True)
            q = pd.qcut(np.log(d[x]), 10, duplicates='drop')
            ys = []
            for col, lab, color in [('g_sap', 'vs SAP', SERIES[0]), ('g_best', 'vs best single', SERIES[1])]:
                b = d.groupby(q, observed=True).agg(x=(x, 'median'), y=(col, 'mean'))
                ax.plot(b.x, 100 * b.y, '-o', color=color, lw=2, ms=4, label=f'decile mean, {lab}')
                ys.append(100 * b.y.values)
            ax.axhline(0, color='#c2c2c2', lw=1)
            ax.set_xscale('log'); ax.set_xlabel(xl); ax.set_ylabel('MSE gain of SlotRA-CV (%)')
            lo, hi = np.percentile(100 * d.g_sap, [2, 98])
            ys = np.concatenate(ys)
            ax.set_ylim(min(lo, ys.min() - 1, -5), max(hi, ys.max() + 1, 5))
            ax.grid(axis='y', color=GRID, lw=0.6)
            ax.set_title(f'{ds}', loc='left')
        axes[r, 0].legend(fontsize=7)
    fig.suptitle(f'Per-household gain vs load level and variability ({cset}, V = {V}; points = household x window)',
                 x=0.01, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f'c_gain_vs_load_{cset}_V{V}.png'))
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--set', default='linear+lgbm')
    ap.add_argument('--V', type=int, nargs='+', default=[7, 28])
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = cfg['paths']['figures']
    os.makedirs(out, exist_ok=True)
    dss = [d for d in cfg['datasets'] if glob.glob(os.path.join(cfg['paths']['eval'], f'{d}_w*.json'))]
    for V in a.V:
        fig_heatmap(cfg, dss, a.set, V, out)
        fig_gain(cfg, dss, a.set, V, out)
        for ds in dss:
            fig_trajectories(cfg, ds, a.set, V, out)
    print('figures ->', out, sorted(os.listdir(out)))
