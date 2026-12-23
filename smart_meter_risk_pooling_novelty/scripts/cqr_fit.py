"""B4 base models for the MoE follow-up (docs/conformal/05_MOE_FOLLOWUP.md): pooled LightGBM quantile regressions
with the candidates' features and pooled hyper-parameters, trained on the same 84 training days per window.
  python scripts/cqr_fit.py --tag london_w3 [--n-jobs 16]
-> results/moe_followup/cqr/<tag>.npz : Q (N, 56, 48, 6) quantile forecasts (standardised scale) at QS for days 0..55,
   temp (56*48) half-hourly temperature, mean_load, sd_load, ids"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for cand in (os.path.join(os.path.dirname(HERE), 'pilots', 'ibex_run'), os.path.join(os.path.dirname(HERE), 'ibex_run')):
    if os.path.exists(os.path.join(cand, 'common.py')):
        IBEX_RUN = cand
        break
sys.path.insert(0, IBEX_RUN)
from common import load_config, load, test_days, standardise, live_mask, features, gbm_X, DAY  # noqa: E402

QS = [0.025, 0.05, 0.1, 0.9, 0.95, 0.975]

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())))
ap.add_argument('--sub', type=int, default=0, help='first-n households (local smoke only)')
a = ap.parse_args()
import lightgbm as lgb  # noqa: E402

T0 = time.time()
log = lambda s: print(a.tag, f'{time.time() - T0:.0f}s', s, flush=True)
ds, w = a.tag.split('_'); w = int(w[1:])
cache = np.load(os.path.join(HERE, f'results/cache_confirm/{a.tag}.npz'))
cwd = os.getcwd(); os.chdir(IBEX_RUN)
try:
    cfg = load_config('config.yaml')
    dsc = cfg['datasets'][ds]
    Y, ids, temp, off, dow, t0 = load(dsc['npz'], dsc['temp'], dsc['hol'])
finally:
    os.chdir(cwd)
W = cfg['windows']
td = test_days(cfg)[w]
assert td == int(cache['td'])
ts, nv, nt = td * DAY, W['val_days'] * DAY, W['test_days'] * DAY
v0 = ts - nv
tr0 = v0 - W['train_days'] * DAY
c0, c1 = tr0 - 7 * DAY, ts + nt
keep = live_mask(Y, [slice(tr0, v0), slice(v0, ts), slice(ts, c1)])
Y, ids = Y[keep], ids[keep]
pos = {str(k): i for i, k in enumerate(ids)}
order = [pos[str(i)] for i in cache['ids']]                       # cache households are a subset (same order)
Y = Y[order]
raw_tr = Y[:, tr0:v0]
mean_load, sd_load = raw_tr.mean(1), raw_tr.std(1)
assert np.allclose(mean_load, cache['mean_load']) and np.allclose(sd_load, cache['sd_load'])
Z = standardise(Y, slice(tr0, v0))[:, c0:c1]
temp_c, off_c, dow_c = temp[c0:c1], off[c0:c1], dow[c0:c1]
tr, ev = slice(tr0 - c0, v0 - c0), slice(v0 - c0, c1 - c0)
if a.sub:
    Z = Z[:a.sub]
N = len(Z)
Xg = gbm_X(features(Z, temp_c, off_c), dow_c)
F = Xg.shape[2]
log(f'N={N}, features done')
p = dict(cfg['lgbm']['pooled'])
p.update(random_state=w + cfg.get('seed_offset', 0), n_jobs=a.n_jobs, verbose=-1, deterministic=True,
         force_row_wise=True, subsample=1.0, colsample_bytree=1.0, objective='quantile')
Xtr, ytr = Xg[:, tr].reshape(-1, F), Z[:, tr].ravel().astype(np.float32)
Xev = Xg[:, ev].reshape(-1, F)
n_ev = ev.stop - ev.start
Q = np.zeros((N, n_ev, len(QS)), np.float32)
for j, q in enumerate(QS):
    m = lgb.LGBMRegressor(alpha=q, **p)
    m.fit(Xtr, ytr)
    Q[:, :, j] = m.predict(Xev).reshape(N, n_ev)
    log(f'quantile {q} done; train coverage {np.mean(ytr <= m.predict(Xtr)):.3f}')
Q = np.sort(Q, -1)                                                # no quantile crossing
os.makedirs(os.path.join(HERE, 'results/moe_followup/cqr'), exist_ok=True)
out = os.path.join(HERE, f'results/moe_followup/cqr/{a.tag}' + (f'_sub{a.sub}' if a.sub else '') + '.npz')
np.savez(out, Q=Q.reshape(N, 56, DAY, len(QS)), qs=np.array(QS), temp=temp[v0:c1].astype(np.float32),
         mean_load=mean_load[:N], sd_load=sd_load[:N], ids=cache['ids'][:N],
         zchk=np.abs(Z[:, ev] - np.load(os.path.join(HERE, f'results/conformal2/states/{a.tag}.npz'))['Z'].reshape(len(cache['ids']), -1)[:N]).max())
log(f'saved {out}')
