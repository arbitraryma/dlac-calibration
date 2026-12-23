"""External validation: pooled LightGBM quantile regressions (the M07 / CQR base), identical settings to
../../scripts/cqr_fit.py (stage-1 features, pooled hyper-parameters, 84 training days, QS), generic config.
  python ext_quant.py --config final_validation/configs/config_ssen.yaml --dataset ssen --window 0
-> results/external/cqr/<dataset>_w<k>.npz (Q (N, 56, 48, 6), qs, mean_load, sd_load, ids)"""
import argparse, os, sys, time
import numpy as np
IBEX_RUN = '/ibex/user/USER/ra_ms_sap/ibex_run'
sys.path.insert(0, IBEX_RUN)
from common import load_config, load, test_days, standardise, live_mask, features, gbm_X, DAY  # noqa: E402

QS = [0.025, 0.05, 0.1, 0.9, 0.95, 0.975]
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--dataset', required=True)
ap.add_argument('--window', type=int, required=True)
ap.add_argument('--n-jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())))
a = ap.parse_args()
import lightgbm as lgb  # noqa: E402
T0 = time.time()
cfg = load_config(a.config)
dsc = cfg['datasets'][a.dataset]
Y, ids, temp, off, dow, t0 = load(dsc['npz'], dsc['temp'], dsc['hol'])
W = cfg['windows']; w = a.window
td = test_days(cfg)[w]
ts, nv, nt = td * DAY, W['val_days'] * DAY, W['test_days'] * DAY
v0 = ts - nv; tr0 = v0 - W['train_days'] * DAY; c0, c1 = tr0 - 7 * DAY, ts + nt
keep = live_mask(Y, [slice(tr0, v0), slice(v0, ts), slice(ts, c1)])
Y, ids = Y[keep], ids[keep]
raw_tr = Y[:, tr0:v0]
mean_load, sd_load = raw_tr.mean(1), raw_tr.std(1)
Z = standardise(Y, slice(tr0, v0))[:, c0:c1]
Xg = gbm_X(features(Z, temp[c0:c1], off[c0:c1]), dow[c0:c1])
tr, ev = slice(tr0 - c0, v0 - c0), slice(v0 - c0, c1 - c0)
F = Xg.shape[2]; N = len(Z)
p = dict(cfg['lgbm']['pooled'])
p.update(random_state=w + cfg.get('seed_offset', 0), n_jobs=a.n_jobs, verbose=-1, deterministic=True,
         force_row_wise=True, subsample=1.0, colsample_bytree=1.0, objective='quantile')
Xtr, ytr = Xg[:, tr].reshape(-1, F), Z[:, tr].ravel().astype(np.float32)
Xev = Xg[:, ev].reshape(-1, F); n_ev = ev.stop - ev.start
Q = np.zeros((N, n_ev, len(QS)), np.float32)
for j, q in enumerate(QS):
    m = lgb.LGBMRegressor(alpha=q, **p).fit(Xtr, ytr)
    Q[:, :, j] = m.predict(Xev).reshape(N, n_ev)
    print(f'{time.time() - T0:.0f}s quantile {q}', flush=True)
Q = np.sort(Q, -1)
od = os.path.join(HERE, 'results/external/cqr'); os.makedirs(od, exist_ok=True)
np.savez(os.path.join(od, f'{a.dataset}_w{w}.npz'), Q=Q.reshape(N, 56, DAY, len(QS)), qs=np.array(QS),
         mean_load=mean_load, sd_load=sd_load, ids=ids, td=td)
print('saved', N, f'{time.time() - T0:.0f}s')
