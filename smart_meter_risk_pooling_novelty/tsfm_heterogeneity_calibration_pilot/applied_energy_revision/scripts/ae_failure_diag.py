"""Diagnosis of the extreme full-London household-window (post hoc, descriptive; nothing is re-tuned).

Re-runs, for one cell, the stored full-London calibration of Global-CP (M01), Global-CP + L2 (M03),
Global-CP + L1 (M09) and DLAC (M12) with the hyper-parameters the main run selected (results/<root>/raw json), under
the unchanged full-London routing and exact parallel engine (full_london_validation/scripts/flv_lib.py), checks
the reproduction against the stored Winkler sums, and saves every intermediate quantity for the target household:
point forecast, outcome, historical and fitted scale, disagreement, state, centroid, ESS, quantiles,
Layer-2 offsets and the four intervals; plus population reference quantiles.

  FLV_MODE=A FLV_N=all FLV_WORKERS=16 python applied_energy_revision/scripts/ae_failure_diag.py \
      --cell london_w0 --bb F05 --level 0.9 --hh MAC002612
-> applied_energy_revision/results/failure/<cell>_<bb>_<lev>_<hh>.npz / .json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, 'full_london_validation', 'scripts'))
import flv_lib as FLL  # noqa: E402  (sets HCAL_RESULTS before hcal is imported)
FLL.install(parallel=True)
sys.path.insert(0, os.path.join(HERE, 'scripts')); sys.path.insert(0, os.path.join(HERE, 'final_validation'))
sys.path.insert(0, os.path.join(HERE, 'final_validation', 'scripts'))
import fv_cell as FC  # noqa: E402
from hcal import cell as CL, online as OL, metrics as MT  # noqa: E402
from run_cell import iv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True); ap.add_argument('--bb', required=True)
    ap.add_argument('--level', type=float, default=0.9); ap.add_argument('--hh', required=True)
    ap.add_argument('--K', type=int, default=256)
    a = ap.parse_args()
    a.abl, a.lag = 0, 0
    t = FC.FVTask(a)
    T, c, info = t.T, t.T.c, t.info
    ids = [str(x) for x in c['ids']]
    i = ids.index(a.hh)
    W, uh, lev = t.W, t.uh, T.lev
    eta = {k: v[0] for k, v in info['eta'].items()}
    out, meta = {}, dict(cell=a.cell, bb=a.bb, level=a.level, hh=a.hh, index=i, N=int(c['N']), W=W,
                         eta_M01=eta['M01'], eta_M09=eta['M09'])
    # Global-CP and Global-CP + L2
    b1, q1, dg1 = T.calibrate(uh, W)
    lo1, hi1 = b1[1.0]
    lo3, hi3, th3 = OL.layer_b(lo1, hi1, T.Yi, iv(uh), lev, eta['M01'])
    # Global-CP + L1 and DLAC (state, fitted scale, centroids exactly as fv_cell)
    dpos = c['d'] + np.nanmedian(c['d'][1:28])
    u9 = CL.floor_scale(CL.fit_scale(T.e, [uh, dpos])[0])
    comps9 = {'d': c['d'], 'y': T.yhat}
    tau, lam = info['loc']['M09']['choice']
    Z = CL.states(c, comps9); cc = CL.centroids(Z, K=a.K)
    b9, q9, dg9 = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=info['deff'])
    ess_up = T.keep_ess
    lo9, hi9 = b9[1.0]
    lo12, hi12, th12 = OL.layer_b(lo9, hi9, T.Yi, iv(u9), lev, eta['M09'])
    # reproduction check against the stored arrays (Winkler sums per test day and household)
    ref = np.load(os.path.join(HERE, CL.RES, 'fv', a.cell, f'{a.bb}_{a.level}.npz'))
    for nm, (lo, hi) in dict(M01=(lo1, hi1), M03=(lo3, hi3), M09=(lo9, hi9), M12=(lo12, hi12)).items():
        wk = MT.winkler(*[x[MT.JTEST] for x in (*MT.cap_infinite(lo, hi)[:2], T.Yi)], lev).sum((2, 3))
        meta[f'repro_maxabs_wk_{nm}'] = float(np.abs(wk - ref[f'{nm}|wk']).max())
        out[f'{nm}_lo'], out[f'{nm}_hi'] = lo[:, i], hi[:, i]
        out[f'{nm}_wk_all_mean'] = wk.mean(); out[f'{nm}_wk_hh'] = wk[:, i]
    sd, mu = float(c['sd_load'][i]), float(c['mean_load'][i])
    out.update(Y=T.Y[:, i], yhat=T.yhat[:, i], e=T.e[:, i], uh=uh[:, i],
               u9=u9[:, i], d=c['d'][:, i], Z=Z[:, i], cidx=cc[1][:, i], th_M03=th3[:, :, i], th_M12=th12[:, :, i],
               q1m=q1['m'][1.0][:, i], q1p=q1['p'][1.0][:, i], q9m=q9['m'][1.0][:, i], q9p=q9['p'][1.0][:, i],
               ess_up=ess_up[:, i] if ess_up is not None and ess_up.ndim >= 2 else np.array([]))
    # population reference: quantiles over households of |e|, uh, u9, d on test days (standardised scale)
    J = slice(28, 56)
    for nm, x in (('abs_e', np.abs(T.e)), ('uh', uh if uh.shape[0] == 56 else None), ('u9', u9), ('d', c['d'])):
        if x is None or x.shape[0] != 56:
            continue
        per_hh = np.nanmean(x[J], axis=(0, 2, 3))
        meta[f'pop_{nm}_q50_q90_q99_max'] = [float(np.nanquantile(per_hh, q)) for q in (0.5, 0.9, 0.99, 1.0)]
        meta[f'hh_{nm}_mean_test'] = float(per_hh[i]); meta[f'hh_{nm}_rank_desc'] = int((per_hh > per_hh[i]).sum()) + 1
    meta.update(sd_load_kwh=sd, mean_load_kwh=mu, tau=tau, lam=lam, dg_M09=dg9, dg_M01=dg1,
                tvar=float(np.nanvar(T.Y[J, i])), shapes={k: list(np.shape(v)) for k, v in out.items()})
    od = os.path.join(HERE, 'applied_energy_revision', 'results', 'failure')
    os.makedirs(od, exist_ok=True)
    tag = f'{a.cell}_{a.bb}_{a.level}_{a.hh}'
    np.savez_compressed(os.path.join(od, tag + '.npz'), **out)
    json.dump(meta, open(os.path.join(od, tag + '.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in meta.items() if not k.startswith('dg')}, default=str, indent=1))


if __name__ == '__main__':
    main()
