"""Diagnostics (docs/04 §diagnostics). Part 1 needs only caches + raw data; part 2 reads pilot outputs.

  python scripts/diagnostics.py --config configs/pilot.yaml --raw ../ibex_run/data   (IBEX)
  python scripts/diagnostics.py --raw ../pilots/ibex_run/data                          (Mac)
-> results/tables/diag_*.csv
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from rpool.core import Cum, DAY, norm_Q, risk_embedding, pairwise_d2, knn_from_d2, simplex_qp

NV, NT = 28, 28
NAMES = ['linG', 'linL', 'gbmG', 'gbmK4', 'gbmL']


def profiles(raw, ds, ids, td):
    f = 'lcl2013.npz' if ds == 'london' else 'aus2012.npz'
    d = np.load(os.path.join(raw, f), allow_pickle=True)
    pos = {str(k): i for i, k in enumerate(d['ids'])}
    Y = d['Y'][[pos[str(k)] for k in ids]].astype(float)
    tr = Y[:, (td - 112) * DAY:(td - 28) * DAY]                       # training window only (past)
    prof = tr.reshape(len(Y), -1, DAY).mean(1)
    return (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-9)


def part1(cfg, raw, out):
    rows, stab, rank_rows, w7 = [], [], [], []
    for ds, sp in cfg['datasets'].items():
        for w in sp['windows']:
            c = np.load(os.path.join(cfg['cache_dir'], f'{ds}_w{w}.npz'), allow_pickle=True)
            E = c['E'].astype(float)
            N = len(E)
            cum = Cum(E)
            Sg = norm_Q(cum.Q(0, NV)[0])                              # reference = 28 validation days, at k = 28
            prof = profiles(raw, ds, c['ids'], int(c['td']))
            Pd = np.sqrt(((prof[:, None] - prof[None]) ** 2).sum(2))  # profile distance (N, N)
            iu = np.triu_indices(N, 1)
            same = (c['lab4'][:, None] == c['lab4'][None])[iu]
            for R in ('R1', 'R2', 'R3'):
                D = np.sqrt(pairwise_d2(risk_embedding(Sg, R)))       # (S, N, N)
                Dm = D.mean(0)                                        # slot-averaged risk distance
                r_s = stats.spearmanr(Pd[iu], Dm[iu]).statistic
                q = np.quantile(Dm[iu], [0.05, 0.25, 0.5, 0.75, 0.95])
                rows.append(dict(dataset=ds, window=w, dist=R, N=N, q05=q[0], q25=q[1], median=q[2], q75=q[3],
                                 q95=q[4], spearman_profile_vs_risk=r_s,
                                 within_cluster_median=np.median(Dm[iu][same]),
                                 between_cluster_median=np.median(Dm[iu][~same]),
                                 # overlap of 30 nearest risk neighbours with 30 nearest profile neighbours
                                 knn30_overlap_profile=np.mean([len(set(np.argsort(Dm[i] + np.eye(N)[i] * 1e9)[:30]) &
                                                                    set(np.argsort(Pd[i] + np.eye(N)[i] * 1e9)[:30])) / 30
                                                                for i in range(N)]),
                                 knn30_overlap_random=30 / (N - 1)))
            # stability of R3 / V_ref = 28 neighbourhoods over the test period
            def nb(k):
                S2 = norm_Q(cum.Q(max(0, k - 28), k)[0])
                return knn_from_d2(pairwise_d2(risk_embedding(S2, 'R3')), 30)
            n0 = nb(28)
            for k in (29, 35, 42, 55):
                nk = nb(k)
                jac = np.mean([len(set(n0[i, s]) & set(nk[i, s])) / len(set(n0[i, s]) | set(nk[i, s]))
                               for i in range(N) for s in range(8)])
                stab.append(dict(dataset=ds, window=w, day_lag=k - 28, jaccard_R3_K30=jac,
                                 random_expected=(30 / (N - 1)) / (2 - 30 / (N - 1))))
            # candidate rankings on validation (all-day risk) and in test
            for part, (lo, hi) in (('validation', (0, NV)), ('test', (NV, NV + NT))):
                Qa = cum.Q(lo, hi)[1]
                dg = np.einsum('nkk->nk', Qa)
                best = np.argmin(dg, 1)
                W = simplex_qp(norm_Q(Qa))
                ranks = stats.rankdata(dg, axis=1)
                kw = (12 * ((ranks.sum(0) - N * 3) ** 2).sum()) / (N ** 2 * (5 ** 3 - 5))   # Kendall's W
                rank_rows.append(dict(dataset=ds, window=w, part=part, kendall_W=kw,
                                      **{f'best_share_{n}': float((best == j).mean()) for j, n in enumerate(NAMES)},
                                      **{f'meanw_{n}': float(W[:, j].mean()) for j, n in enumerate(NAMES)}))
            # bias / variance decomposition and drift (Ausgrid w7 diagnostic, all windows for contrast)
            for part, sl in (('val_first14', slice(0, 14 * DAY)), ('val_last14', slice(14 * DAY, NV * DAY)),
                             ('test_first14', slice(NV * DAY, (NV + 14) * DAY)), ('test_last14', slice((NV + 14) * DAY, None))):
                e = E[:, sl]
                mu = e.mean(1)                                      # per household mean error (N, M)
                ms = (e ** 2).mean(1)
                w7.append(dict(dataset=ds, window=w, part=part,
                               **{f'mse_{n}': float(ms[:, j].mean()) for j, n in enumerate(NAMES)},
                               **{f'bias_{n}': float(mu[:, j].mean()) for j, n in enumerate(NAMES)},
                               **{f'biasshare_{n}': float((mu[:, j] ** 2).sum() / ms[:, j].sum()) for j, n in enumerate(NAMES)},
                               ew_mse=float((e.mean(2) ** 2).mean()), ew_biasshare=float((e.mean(2).mean(1) ** 2).sum() / (e.mean(2) ** 2).mean(1).sum())))
            print(ds, w, 'part1 done', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'diag_risk_distances.csv'), index=False)
    pd.DataFrame(stab).to_csv(os.path.join(out, 'diag_neighbour_stability.csv'), index=False)
    pd.DataFrame(rank_rows).to_csv(os.path.join(out, 'diag_candidate_rankings.csv'), index=False)
    pd.DataFrame(w7).to_csv(os.path.join(out, 'diag_bias_drift.csv'), index=False)


def part2(cfg, out):
    """gain of two-way global vs Slot-SAP by household heterogeneity and serial dependence; chosen (a, b)."""
    rows, ch = [], []
    for ds, sp in cfg['datasets'].items():
        for w in sp['windows']:
            c = np.load(os.path.join(cfg['cache_dir'], f'{ds}_w{w}.npz'), allow_pickle=True)
            E = c['E'].astype(float); tvar = c['tvar'].astype(float)
            cum = Cum(E)
            Sg = norm_Q(cum.Q(0, NV)[0])
            het = np.sqrt(((Sg - (Sg.sum(0, keepdims=True) - Sg) / (len(Sg) - 1)) ** 2).sum((2, 3))).mean(1)
            e = E[:, :NV * DAY].mean(2); e = e - e.mean(1, keepdims=True)
            rho = (e[:, 1:] * e[:, :-1]).sum(1) / (e ** 2).sum(1)
            for V in cfg['V_grid']:
                root = os.path.join(cfg['out_dir'], f'{ds}_w{w}', f'V{V}')
                fa, fb = os.path.join(root, 'fam_tw__global__cur.npz'), os.path.join(root, 'fam_slot_sap.npz')
                if not (os.path.exists(fa) and os.path.exists(fb)):
                    continue
                A, B = np.load(fa), np.load(fb)
                ra = A['glob|sse_s'].sum(1) / B['fixed|sse_s'].sum(1)
                for name, x in (('heterogeneity', het), ('rho1', rho)):
                    qs = np.quantile(x, [0, 1 / 3, 2 / 3, 1])
                    for b in range(3):
                        m = (x >= qs[b]) & (x <= qs[b + 1])
                        rows.append(dict(dataset=ds, window=w, V=V, feature=name, tercile=b + 1,
                                         mean_ratio=float(A['glob|sse_s'].sum(1)[m].dot(1 / tvar[m]) /
                                                          B['fixed|sse_s'].sum(1)[m].dot(1 / tvar[m])),
                                         median_hh_ratio=float(np.median(ra[m])), win=float((ra[m] < 1).mean())))
                for fam in ('tw__global__cur', 'tw__cluster__cur', 'tw__riskS__R3__28__1.0__ref'):
                    fp = os.path.join(root, f'fam_{fam}.npz')
                    if not os.path.exists(fp):
                        continue
                    f = np.load(fp); grid = list(f['grid'])
                    for rule in ('glob', 'slot', 'hh', 'hh_shr', 'b_only'):
                        cc = f[f'{rule}|choice']
                        vals, cnt = np.unique(cc, return_counts=True)
                        for v, n in zip(vals, cnt):
                            ch.append(dict(dataset=ds, window=w, V=V, family=fam, rule=rule, theta=grid[v],
                                           share=n / cc.size))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'diag_gain_by_feature.csv'), index=False)
    pd.DataFrame(ch).to_csv(os.path.join(out, 'diag_shrinkage_choices.csv'), index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/pilot.yaml')
    ap.add_argument('--raw', default='../ibex_run/data')
    ap.add_argument('--out', default='results/tables')
    ap.add_argument('--part', type=int, nargs='+', default=[1, 2])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    if 1 in a.part:
        part1(cfg, a.raw, a.out)
    if 2 in a.part:
        part2(cfg, a.out)
