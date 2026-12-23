"""Recompute the numbers added or changed in the V14 main text and supplement from stored results. Usage: python v14_verify_claims.py <analysis dir>"""
import sys, pandas as pd, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); D = ['london', 'ausgrid', 'ssen']
a, c = (pd.read_csv(A / f'{n}_base.csv') for n in ('arms', 'contrasts')); bad = 0
def ck(name, got, want, tol):
    global bad
    got, want = np.atleast_1d(got).astype(float), np.atleast_1d(want).astype(float); ok = got.shape == want.shape and (np.abs(got - want) <= tol + 1e-9).all(); bad += not ok
    print('ok ' if ok else 'BAD', name, got.round(3), want)
q = lambda bb, l, arm, m: np.array([a[(a.lev == l) & (a.bb == bb) & (a.ds == d) & (a.arm == arm)][m].iloc[0] for d in D])
mm = lambda x: [np.min(x), np.max(x)]; red = lambda bb, l, x, y, m: 100 * (1 - q(bb, l, x, m) / q(bb, l, y, m))
def con(bb, l, x, y): return c[(c.bb == bb) & (c.lev == l) & (c.arm == x) & (c.ref == y)].set_index('ds').loc[D]
N, T = ('C2N', .9), ('TFN', .8)
cov = q(*N, 'M00', 'cov'); cov = cov * 100 if cov.max() < 2 else cov
ck('C2 native coverage', mm(cov), [86.4, 88.5], .06); ck('C2 native RMSCE households', mm(q(*N, 'M00', 'rmsce')[:2]), [4.8, 4.9], .05)
ck('C2 RMSCE fall', q(*N, 'M01', 'rmsce') - q(*N, 'M12', 'rmsce'), [.47, .33, .08], .006)
ck('C2 SCE Global-CP', mm(q(*N, 'M01', 'sce')), [.5, .8], .05); ck('C2 SCE DLAC', mm(q(*N, 'M12', 'sce')), [.3, .5], .05)
ck('C2 IS change', -red(*N, 'M12', 'M01', 'IS'), [-.06, -.89, .02], .011)
ck('C2 RMSCE L2', q(*N, 'M03', 'rmsce'), [1.58, 1.71, 1.46], .006); ck('C2 RMSCE DLAC', q(*N, 'M12', 'rmsce'), [1.75, 1.88, 1.48], .006)
k = con(*N, 'M12', 'M01'); ck('C2 SCE both CI types exclude 0', ((k.sce_hi < 0) & (k.sce_phi < 0)), [1, 0, 0], 0); ck('C2 RMSCE both exclude 0', ((k.rmsce_hi < 0) & (k.rmsce_phi < 0)), [1, 1, 1], 0)
k = con(*N, 'M12', 'M03'); ck('C2 L1 increment SCE both exclude 0', ((k.sce_hi < 0) & (k.sce_phi < 0)), [0, 0, 0], 0)
ck('TF RMSCE Global-CP, DLAC', np.r_[q(*T, 'M01', 'rmsce')[:2], q(*T, 'M12', 'rmsce')[:2]], [4.9, 5.1, 2.3, 2.4], .055)
ck('TF RMSCE red.', red(*T, 'M12', 'M01', 'rmsce'), [53, 53, 10], .6); ck('TF SCE red.', mm(red(*T, 'M12', 'M01', 'sce')), [71, 80], .5); ck('TF SCE DLAC', mm(q(*T, 'M12', 'sce')), [1.0, 1.6], .05)
ck('TF IS red.', red(*T, 'M12', 'M01', 'IS'), [1.4, 2.5, .6], .05)
k = con(*T, 'M12', 'M01'); ck('TF all exclude null, both types', [((k[m + '_hi'] < n) & (k[m + '_phi'] < n)).sum() for m, n in (('IS', 1), ('rmsce', 0), ('sce', 0))], [3, 3, 3], 0)
ck('TF vs native RMSCE', red(*T, 'M12', 'M00', 'rmsce'), [33, 32, 15], .5); ck('TF vs native SCE', red(*T, 'M12', 'M00', 'sce'), [64, 78, 76], .5)
ck('TF native', np.r_[q(*T, 'M00', 'rmsce'), q(*T, 'M00', 'sce')], [3.4, 3.5, 2.5, 4.0, 7.3, 4.3], .055); ck('TF GCP SCE households', q(*T, 'M01', 'sce')[:2], [5.4, 8.3], .055)
ck('TF GCP+L2', np.r_[q(*T, 'M03', 'rmsce'), q(*T, 'M03', 'sce')], [2.1, 2.8, 1.9, 4.8, 7.6, 3.2], .055)
ck('TF L1 added SCE', mm(red(*T, 'M12', 'M03', 'sce')), [68, 79], .5); ck('TF L1 added IS', mm(red(*T, 'M12', 'M03', 'IS')), [.8, 2.4], .05)
r = q('F07a', .9, 'M12', 'IS') / q(*N, 'M01', 'IS'); ck('point vs native IS', 100 * (r - 1), [2.6, 1.9, .8], .055)
print('FAILURES', bad); sys.exit(bad > 0)
