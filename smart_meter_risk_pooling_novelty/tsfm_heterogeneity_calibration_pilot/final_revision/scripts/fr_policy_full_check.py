"""POST HOC check: the --full policy runs must reproduce the stored policy-B upper bounds for the 47 original
pipelines (same arrays, max |diff|), and the tau 0.95 CQR + L2 run must reproduce the stored main-run interval score."""
import glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows, bad = 0, []
for f in sorted(glob.glob(os.path.join(HERE, 'final_revision', 'work', 'policy', 'base', 'ssen_w*', '*_full.npz'))):
    old = f.replace('_full.npz', '.npz')
    if not os.path.exists(old):
        continue
    a, b = np.load(f), np.load(old)
    for k in b.files:
        if k.startswith('U|'):
            d = float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float))))
            same_nan = bool((np.isnan(a[k]) == np.isnan(b[k])).all())
            rows += 1
            if d > 1e-6 or not same_nan:
                bad.append((os.path.relpath(f, HERE), k, d, same_nan))
print('compared', rows, 'U arrays; mismatches', len(bad))
for x in bad[:20]:
    print(x)
n2 = 0
for f in sorted(glob.glob(os.path.join(HERE, 'final_revision', 'work', 'policy', 'base', 'ssen_w*', '*_p0.9500_full.npz'))):
    cell = os.path.basename(os.path.dirname(f)); bb = os.path.basename(f).split('_p')[0]
    ref = os.path.join(HERE, 'final_revision', 'work', 'fr', 'base', cell, f'{bb}_0.9.npz')
    if os.path.exists(ref):
        a, r = np.load(f), np.load(ref)
        for m in ('M07+B', 'M07', 'M01', 'M03', 'M12'):
            if f'{m}|wk' in a.files and f'{m}|wk' in r.files:
                d = float(np.abs(a[f'{m}|wk'].astype(float) - r[f'{m}|wk'].astype(float)).max()); n2 += 1
                if d > 1e-3:
                    print('A mismatch', cell, bb, m, d)
print('policy-A reproduction comparisons', n2)
