"""Risk-level simulation runner (job array). python scripts/run_sim.py --task 3 | --list
Each task = one configuration x 20 Monte Carlo replications -> results/sim/<cfg>.json (checkpointed per rep)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from rpool.core import Cum, norm_Q
from rpool.sim import run_rep

REPS = 20
CONFIGS = []
for dgp, ch in [(1, 'shared'), (2, 'shared'), (3, 'shared'), (4, 'shared'), (5, 'shared'), (5, 'hh')]:
    for ar in (0.0, 0.5):
        for V in (3, 7, 14, 28):
            CONFIGS.append(dict(dgp=dgp, change=ch, ar=ar, V=V, common=0.0, calib=False))
for dgp, ch in [(2, 'shared'), (5, 'shared')]:          # cross-household dependence sensitivity
    for V in (7, 14):
        CONFIGS.append(dict(dgp=dgp, change=ch, ar=0.5, V=V, common=0.3, calib=False))
for dgp in (1, 2):                                       # calibrated to empirical risk structure (London w2)
    for V in (7, 14):
        CONFIGS.append(dict(dgp=dgp, change='shared', ar=0.5, V=V, common=0.0, calib=True))


def cname(c):
    return (f"dgp{c['dgp']}{'' if c['dgp'] != 5 else '_' + c['change']}_ar{c['ar']}_V{c['V']}"
            f"{'_common' if c['common'] else ''}{'_calib' if c['calib'] else ''}")


def calibration(cache='results/cache/london_w2.npz'):
    """empirical candidate correlation and mean relative log-sd from the validation-day all-day risk matrices."""
    d = np.load(cache)
    E = d['E'][:, :28 * 48].astype(float)
    Q = np.einsum('ntk,ntl->nkl', E, E) / E.shape[1]
    sd = np.sqrt(np.einsum('nkk->nk', Q))
    C = Q / (sd[:, :, None] * sd[:, None, :])
    ls = np.log(sd) - np.log(sd).mean(1, keepdims=True)
    return dict(corr=np.median(C, 0), logsd=np.median(ls, 0), logsd_sd=ls.std(0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--reps', type=int, default=REPS)
    ap.add_argument('--out', default='results/sim')
    a = ap.parse_args()
    if a.list:
        for i, c in enumerate(CONFIGS):
            print(i, cname(c))
        sys.exit()
    c = CONFIGS[a.task]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, cname(c) + '.json')
    done = json.load(open(path)) if os.path.exists(path) else {}
    cal = None
    if c['calib']:
        cal = calibration()
        C = cal['corr']; C = 0.5 * (C + C.T); np.fill_diagonal(C, 1.0)
        cal['corr'] = C
        done['_calibration'] = {k: np.asarray(v).tolist() for k, v in cal.items()}
    T0 = time.time()
    for rep in range(a.reps):
        if str(rep) in done:
            continue
        seed = 10_000 * a.task + rep
        r = run_rep(c['dgp'], c['V'], seed, ar=c['ar'], common=c['common'], change=c['change'], calib=cal)
        done[str(rep)] = {m: {k: (v.tolist() if isinstance(v, np.ndarray) else (v if isinstance(v, str) else float(v)))
                              for k, v in x.items()} for m, x in r.items()}
        json.dump(done, open(path + '.tmp', 'w'))
        os.replace(path + '.tmp', path)
        print(f'[{time.time() - T0:6.0f}s] {cname(c)} rep {rep} done', flush=True)
