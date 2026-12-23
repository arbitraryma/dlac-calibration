# FLV: copy of final_validation/scripts/fv_cold_analysis.py with path-only changes (3 lines); input/output under full_london_validation/results/cfgA.
"""Cold-start (H9) analysis of results/fv_cold/*.npz (written by fv_cold.py).

The preregistration (2080e93, section 11 and the H-table) names H9's metric (target-household RMSCE over deployment
days 1-7 and 1-28) but no comparison. The operationalisation used here is documented as deviation FV-D3 in
FINAL_STATISTICAL_INFERENCE_AUDIT.md. Note: it was written after the descriptive per-D table had been printed.
  - Primary: M14 (the original full method) vs M03 (global + B), target RMSCE, horizons 7 and 28, per D, per
    dataset x backbone. Threshold 0.5 pp; 95 % basic CI excluding 0; IS guardrail (IS ratio upper bound < 1.01).
  - Secondary: M12 vs M03, M12 vs M01, M14 vs M01, M03 vs M01, M05 vs M01, M02 vs M01 (D >= 3), and the unseen
    household ('none', never any own feedback).
Inference: target-household cluster bootstrap within each cell (B = 2000; cells resampled independently, households
pooled). The test days are a fixed deployment sequence, so days are not resampled; this ignores day-level common
shocks, which the paired day-block bootstrap of the main analysis addresses (see audit).
"""
import glob
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'cfgA')  # FLV path-only change
LEV = 0.9
SH = 48  # S x H half-hours per day
B = 2000
PAIRS = [('M14', 'M03'), ('M12', 'M03'), ('M12', 'M01'), ('M14', 'M01'), ('M03', 'M01'), ('M05', 'M01'),
         ('M02', 'M01'), ('M12', 'M05'), ('M14', 'M12')]
DS = ['0', '1', '3', '7', '14', '28', 'none']


def load():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, 'fv_cold/*_0.9.npz'))):
        cell, bb = os.path.basename(f).replace('_0.9.npz', '').rsplit('_', 1)
        if bb == 'P6':
            cell, bb = cell.rsplit('_', 1)[0], 'AV-P6'
        z = np.load(f)
        out[(cell, bb)] = {k: z[k] for k in z.files}
    return out


def per_target(z, D, m, h):
    k = f'{D}|{m}|mlo'
    if k not in z:
        return None
    miss = (z[k][:h] + z[f'{D}|{m}|mhi'][:h]).sum(0)          # (n_targets,)
    cov = 1 - miss / (h * SH)
    wk = z[f'{D}|{m}|wk'][:h].sum(0) / (h * SH)
    return cov, wk


def main():
    data = load()
    rng = np.random.default_rng(20261210)
    rows = []
    for bb in ['C2N', 'AV-P6']:
        for ds in ['london', 'ausgrid']:
            cells = sorted(c for (c, b) in data if b == bb and c.startswith(ds))
            if not cells:
                continue
            ntg = [len(data[(c, bb)]['tgt']) for c in cells]
            idx = [rng.integers(0, n, (B, n)) for n in ntg]     # common resampling for all pairs / D / h
            for D in DS:
                for h in (7, 28):
                    for a, b in PAIRS:
                        pa = [per_target(data[(c, bb)], D, a, h) for c in cells]
                        pb = [per_target(data[(c, bb)], D, b, h) for c in cells]
                        if any(x is None for x in pa + pb):
                            continue

                        def stat(sel):
                            ca = np.concatenate([p[0][s] for p, s in zip(pa, sel)])
                            cb = np.concatenate([p[0][s] for p, s in zip(pb, sel)])
                            wa = np.concatenate([p[1][s] for p, s in zip(pa, sel)])
                            wb = np.concatenate([p[1][s] for p, s in zip(pb, sel)])
                            ra = np.sqrt(np.mean((ca - LEV) ** 2)); rb = np.sqrt(np.mean((cb - LEV) ** 2))
                            return ra - rb, wa.mean() / wb.mean(), ra, rb, ca.mean(), cb.mean()
                        full = [np.arange(n) for n in ntg]
                        d0, r0, ra, rb, cva, cvb = stat(full)
                        bs = np.array([stat([ix[i] for ix in idx])[:2] for i in range(B)])
                        lo_d, hi_d = 2 * d0 - np.quantile(bs[:, 0], [0.975, 0.025])
                        lo_r, hi_r = 2 * r0 - np.quantile(bs[:, 1], [0.975, 0.025])
                        cen = bs[:, 0] - d0
                        p = max((np.abs(cen) >= abs(d0)).mean(), 1 / B)
                        rows.append(dict(bb=bb, dataset=ds, D=D, horizon=h, A=a, B_=b, n_cells=len(cells),
                                         n_targets=sum(ntg), rmsce_A=ra, rmsce_B=rb, d_rmsce=d0, ci_lo=lo_d,
                                         ci_hi=hi_d, p=p, p_floor=p <= 1 / B, is_ratio=r0, is_lo=lo_r,
                                         is_hi=hi_r, cov_A=cva, cov_B=cvb))
    df = pd.DataFrame(rows)
    df['met'] = (df.d_rmsce <= -0.005) & (df.ci_hi < 0) & (df.is_hi < 1.01)
    df['sig_harm'] = df.ci_lo > 0
    out = os.path.join(HERE, 'tables/fv_cold_h9.csv')  # FLV path-only change
    df.to_csv(out, index=False)
    prim = df[(df.A == 'M14') & (df.B_ == 'M03')]
    print(prim.pivot_table(index=['bb', 'dataset', 'horizon'], columns='D', values='met', aggfunc='first').to_string())
    print(prim.pivot_table(index=['bb', 'dataset', 'horizon'], columns='D', values='d_rmsce').round(4).to_string())
    print('wrote', out, len(df))


if __name__ == '__main__':
    sys.exit(main())
