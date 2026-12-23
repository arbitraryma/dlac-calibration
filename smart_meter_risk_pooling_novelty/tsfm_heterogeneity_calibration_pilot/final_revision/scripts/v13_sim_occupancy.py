"""Mechanism check for scenario S4 of fr_sim.py (same seeds, same data; nothing re-tuned): test coverage of units by occupancy of the
high state, for Global-CP and Global-CP + L1. Output: results/v13_sim_occupancy.csv"""
import os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(HERE, 'scripts'))
import fr_sim as S
def one(r):
    e, z = S.simulate(np.random.default_rng(1000 + r), **S.SCEN['S4 both, unequal occupancy']); uh = np.maximum(S.trailing_abs(e), 1e-3)
    X = np.c_[np.ones(e[8:28].size), np.log(uh[8:28]).ravel(), z[8:28].ravel()]
    b = np.linalg.lstsq(X, np.log(np.abs(e[8:28]).ravel() + 1e-6), rcond=None)[0]
    u9 = np.exp(b[0] + b[1] * np.log(uh) + b[2] * z); occ = z.mean((0, 2)); k = np.argsort(np.argsort(occ)) * 5 // S.N
    out = []
    for m, u, zz in (('Global-CP', uh, None), ('Global-CP + L1', u9, z)):
        c = 100 * ((e >= -u * S.pooled_q(-e / u, zz)) & (e <= u * S.pooled_q(e / u, zz)))[S.TEST].mean((0, 2))
        out.append(dict(rep=r, method=m, rmsce=np.sqrt(((c - 90) ** 2).mean()), **{f'cov_fifth{j + 1}': c[k == j].mean() for j in range(5)}))
    return out
if __name__ == '__main__':
    with ProcessPoolExecutor(8) as ex: d = pd.DataFrame([x for r in ex.map(one, range(20)) for x in r])
    d.to_csv(os.path.join(HERE, 'results', 'v13_sim_occupancy.csv'), index=False); print(d.groupby('method').mean().round(2).to_string())
