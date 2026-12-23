"""Collect the selections stored by scripts/run_cell.py (raw/<cell>/<backbone>_<level>.json) into one CSV on stdout.
Reads stored outputs only; nothing is re-run. Usage: python extract_selections.py <pilot root> > selections_all.csv"""
import csv, glob, json, os, sys

P = sys.argv[1]
ROOTS = {'base': 'results/raw', 'ext': 'results/external/hcal/raw', 'ptst': 'applied_energy_revision/results/hcal/raw',
         'fullA': 'full_london_validation/results/cfgA/raw', 'fullB': 'full_london_validation/results/cfgB/raw'}
rows = []
for name, d in ROOTS.items():
    for f in sorted(glob.glob(os.path.join(P, d, '*', '*.json'))):
        j = json.load(open(f)); t = j.get('task')
        if not t or 'W' not in j or os.path.basename(os.path.dirname(f)).endswith('_smoke'):  # skip the timing test
            continue
        r = dict(root=name, cell=t['cell'], bb=t['bb'], level=t['level'], set=t.get('set'), N=j.get('N'), W=j['W'][0])
        if 'M09' in j.get('loc', {}):
            r['M09_tau'], r['M09_lam'] = j['loc']['M09']['choice']
        for k in ('M11_kappa', 'M05_gamma', 'M06_lr_k'):
            if k in j:
                r[k] = j[k][0]
        for k, v in j.get('eta', {}).items():
            r['eta_' + k] = v[0]
        rows.append(r)
head = ['root', 'cell', 'bb', 'level', 'set', 'N', 'W', 'M09_tau', 'M09_lam']
head += sorted({k for r in rows for k in r} - set(head))
w = csv.DictWriter(sys.stdout, head); w.writeheader(); w.writerows(rows)
