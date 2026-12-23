"""Inference robustness for the key contrasts (FINAL_STATISTICAL_INFERENCE_AUDIT.md).

For each (group, backbone, level) and contrast (M12 vs M03, M12 vs M01, M14 vs M12, M12 vs AgACI):
  * day-block bootstrap with block length L in {3, 7, 14}, B = 5000 (the main analysis: L = 7, B = 1000);
  * two-way bootstrap: households resampled with replacement (cluster) x day blocks (L = 7), B = 5000;
  * bootstrap bias (mean of bootstrap estimates - point estimate), basic and percentile CIs, centred p-value floored
    at 1/B, and whether each CI contains the point estimate.
Writes <RES>/tables/fv_inference_robust.csv.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fv_aggregate import GROUPS, HERE, SH, load, block_counts  # noqa: E402

CONTRASTS = [('M12', 'M03'), ('M12', 'M01'), ('M14', 'M12'), ('M12', 'AgACI'), ('M04', 'M00')]
BBS = ['C2N', 'TFN', 'F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'AV-P0', 'AV-P6']


def cell_arrays(z, m):
    if f'{m}|mlo' not in z.files:
        return None
    return dict(miss=(z[f'{m}|mlo'].astype(float) + z[f'{m}|mhi'].astype(float)),        # (28, N)
                wk=z[f'{m}|wk'].astype(float))                                          # (28, N)


def stats(arrs, C, Wh, lev):
    """arrs: list over cells; C: (Bn, 28) day counts; Wh: (Bn, N) household weights (or None = 1)."""
    sq = n = cnum = den = wks = 0
    for a, Cc, Wc in zip(arrs, C, Wh):
        miss_hh = Cc @ a['miss']                             # (Bn, N)
        cov = 1 - miss_hh / (28 * SH)
        wkh = Cc @ a['wk']
        w = np.ones_like(cov) if Wc is None else Wc
        sq = sq + (w * (cov - lev) ** 2).sum(1)
        n = n + w.sum(1)
        cnum = cnum + (w * miss_hh).sum(1)
        wks = wks + (w * wkh).sum(1)
        den = den + w.sum(1) * 28 * SH
    return np.sqrt(sq / n), wks / den, 1 - cnum / den


def main():
    res = os.environ.get('HCAL_RESULTS', 'results')
    B = 5000
    rows = []
    for g in ('london', 'ausgrid', 'ssen'):
        for bb in BBS:
            for lev in (0.9, 0.8):
                zs = [load(res, 'fv', c, bb, lev) for c in GROUPS[g]]
                zs = [x[0] for x in zs if x is not None]
                if not zs:
                    continue
                for A, Bm in CONTRASTS:
                    aa = [cell_arrays(z, A) for z in zs]; bb_ = [cell_arrays(z, Bm) for z in zs]
                    if any(x is None for x in aa + bb_):
                        continue
                    one = [np.ones((1, 28)) for _ in zs]
                    ra, ia, ca = stats(aa, one, [None] * len(zs), lev)
                    rb, ib, cb = stats(bb_, one, [None] * len(zs), lev)
                    est = dict(rmsce=float(ra[0] - rb[0]), IS=float(ia[0] / ib[0]))
                    for scheme in ('L3', 'L7', 'L14', 'twoway'):
                        rng = np.random.default_rng(20261210)
                        L = {'L3': 3, 'L7': 7, 'L14': 14, 'twoway': 7}[scheme]
                        C = [block_counts(B, L, rng) for _ in zs]
                        if scheme == 'twoway':
                            Wh = [np.stack([np.bincount(rng.integers(0, z[f'{A}|mlo'].shape[1], z[f'{A}|mlo'].shape[1]),
                                                        minlength=z[f'{A}|mlo'].shape[1]) for _ in range(B)]).astype(float)
                                  for z in zs]
                        else:
                            Wh = [None] * len(zs)
                        ra_, ia_, _ = stats(aa, C, Wh, lev)
                        rb_, ib_, _ = stats(bb_, C, Wh, lev)
                        for met, bs in (('rmsce', ra_ - rb_), ('IS', ia_ / ib_)):
                            e = est[met]; null = 1.0 if met == 'IS' else 0.0
                            ql, qh = np.quantile(bs, [0.025, 0.975])
                            lo_b, hi_b = 2 * e - qh, 2 * e - ql
                            p = max(float((np.abs(bs - e) >= abs(e - null)).mean()), 1 / B)
                            rows.append(dict(group=g, bb=bb, level=lev, A=A, B_=Bm, scheme=scheme, metric=met,
                                             n_cells=len(zs), est=e, bias=float(bs.mean() - e), basic_lo=lo_b,
                                             basic_hi=hi_b, perc_lo=ql, perc_hi=qh, p=p, p_floor=p <= 1 / B,
                                             basic_contains_est=lo_b <= e <= hi_b,
                                             perc_contains_est=ql <= e <= qh))
                print(g, bb, lev, flush=True)
    out = os.path.join(HERE, res, 'tables', 'fv_inference_robust.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out, len(rows))


if __name__ == '__main__':
    main()
