"""Per-task selections and diagnostics from results/raw/<cell>/<bb>_<lev>.json (+ npz rho paths) -> tables/task_info.csv"""
import glob, json, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(os.path.join(HERE, 'results/raw/*_w[0-9]/*.json'))):
    cell = f.split('/')[-2]; bb, lev = os.path.basename(f)[:-5].rsplit('_', 1)
    d = json.load(open(f))
    z = np.load(f[:-5] + '.npz')
    a0 = d.get('A0_diag', {})
    loc = d.get('loc', {}).get('M09', {})
    rows.append(dict(cell=cell, dataset=cell.split('_')[0], window=int(cell.split('_w')[1]), bb=bb, level=float(lev),
                     N=d['N'], W=d['W'][0], deff=d['deff'], kappa_M10=d['M10_kappa'][0], kappa_M11=d['M11_kappa'][0],
                     ppval_rho=d['PPval_rho'][0], tau2_med=d['tau2_med'][1], tau2_med_lo=d['tau2_med'][0],
                     rho_ha_med=float(np.median(z['rho_ha_p'])), rho_ha_med_lo=float(np.median(z['rho_ha_m'])),
                     ess_i_med=a0.get('ess_i_med_p'), ess_g_med=a0.get('ess_g_med_p'),
                     m09_tau=(loc.get('choice') or [None, None])[0], m09_lam=(loc.get('choice') or [None, None])[1],
                     m09_fallback=(loc.get('diag') or {}).get('fallback_p'),
                     eta_M00=d['eta'].get('M00', [None])[0], eta_M01=d['eta']['M01'][0], eta_M09=d['eta']['M09'][0],
                     eta_M11=d['eta']['M11'][0], gamma_M05=d['M05_gamma'][0], pid=str(d['M06_lr_k'][0]),
                     max_identity_err=max(d['identity'].values()), seconds=d['seconds']))
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results/tables/task_info.csv'), index=False)
print(len(rows))
