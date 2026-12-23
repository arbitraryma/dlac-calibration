"""Compute and scalability measurements (protocol §10; T18, T19, Figure 12).

Collects, for every result root (cfgA, cfgB, cfgA_n<N>, cfgB_n<N> [profiling, dev window], equiv):
  * per task (runlog/*.json, written by flv_run.py): wall, CPU (parent + workers), peak RSS, workers, host;
  * per fv_cell task (fv/<cell>/<bb>_<lev>.json 'time'): component times (M01 calibrate, M09 at fixed (tau, lam),
    M11 all kappas, Layer B of M12, ACI/AgACI, PID-SC, CC), and N;
  * per run_cell task (raw/<cell>/<bb>_<lev>.json): selection-inclusive time, M09 ESS and fallback shares, infinite
    shares; crossings and infinite bounds of M12 from the fv arrays;
  * the original 200-household study's times (results/raw, results/fv) for reference.
  python full_london_validation/scripts/flv_compute.py -> results/tables/compute_tasks.csv, compute_components.csv
"""
import glob, json, os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)
ROOTS = {os.path.basename(p): p for p in glob.glob(os.path.join(FLV, 'results', 'cfg*')) + [os.path.join(FLV, 'results', 'equiv')]}
ROOTS['original200'] = os.path.join(HERE, 'results')


def nsub(name):
    return 'all' if '_n' not in name else name.split('_n')[1]


rows, comp = [], []
for name, root in ROOTS.items():
    for f in glob.glob(os.path.join(root, 'runlog', '*.json')):
        r = json.load(open(f))
        a = r['args']
        rows.append(dict(root=name, cfg=r['mode'], N_label=r['nsub'], target=r['target'], cell=a[a.index('--cell') + 1],
                         bb=a[a.index('--bb') + 1] if '--bb' in a else None,
                         level=float(a[a.index('--level') + 1]) if '--level' in a else None,
                         extra=' '.join(a[6:]), wall_s=r['wall'], cpu_s=r['cpu_self'] + r['cpu_children'],
                         workers=int(r['workers']), maxrss_parent_gb=r['maxrss_self_gb'],
                         maxrss_worker_gb=r['maxrss_child_gb'], host=r['host'], job=r['job']))
    for f in glob.glob(os.path.join(root, 'fv', 'london_w*', '*.json')):
        j = json.load(open(f))
        cell = f.split(os.sep)[-2]; bb, lev = os.path.basename(f)[:-5].rsplit('_', 1)
        if name == 'original200' and not cell.startswith('london'):
            continue
        t = j.get('time', {})
        d = dict(root=name, N_label=nsub(name) if name != 'original200' else '200', cell=cell, bb=bb, level=float(lev),
                 N=j.get('N'), fv_seconds_total=j.get('seconds_total'), peak_rss_gb=j.get('peak_rss_gb'),
                 M01_calibrate=t.get('M01_calibrate'), M09_fixed=t.get('M09_calibrate'),
                 M09_states=t.get('M09_states'), M11_all_kappas=t.get('M11_calibrate_all_kappas'),
                 layerB_M12=t.get('layerB_M09'), aci_experts=t.get('ACI_experts'), agaci=t.get('AgACI_aggregate'),
                 pidsc=t.get('PIDSC_tune'), cc_fit=t.get('CC_fit'), A1_grid6=t.get('A1_localise_grid6'))
        rf = os.path.join(root, 'raw', cell, f'{bb}_{lev}.json')
        if os.path.exists(rf):
            r = json.load(open(rf))
            d['run_cell_seconds'] = r.get('seconds')
            dg = r.get('loc', {}).get('M09', {}).get('diag', {})
            d['M09_fallback_lo'] = dg.get('fallback_m'); d['M09_fallback_hi'] = dg.get('fallback_p')
            d['M09_ess_g_med'] = np.nanmean([dg.get('ess_g_med_m', np.nan), dg.get('ess_g_med_p', np.nan)])
            d['M09_ess_i_med'] = np.nanmean([dg.get('ess_i_med_m', np.nan), dg.get('ess_i_med_p', np.nan)])
            d['M09_inf_share'] = max(float(v.get('1.0', 0)) for k, v in dg.items() if k.startswith('inf_')) if dg else None
            d['M09_tau_lam'] = str(r.get('loc', {}).get('M09', {}).get('choice'))
            d['W'] = r.get('W', [None])[0]
            d['eta_M09'] = r.get('eta', {}).get('M09', [None])[0]
        z = np.load(f[:-5] + '.npz')
        for m in ('M12', 'M03', 'M01', 'M09'):
            if f'{m}|cross' in z.files:
                d[f'cross_{m}'] = float(z[f'{m}|cross']); d[f'inf_{m}'] = float(z[f'{m}|inf'])
        comp.append(d)
od = os.path.join(FLV, 'results', 'tables'); os.makedirs(od, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(od, 'compute_tasks.csv'), index=False)
pd.DataFrame(comp).to_csv(os.path.join(od, 'compute_components.csv'), index=False)
print(len(rows), len(comp))
