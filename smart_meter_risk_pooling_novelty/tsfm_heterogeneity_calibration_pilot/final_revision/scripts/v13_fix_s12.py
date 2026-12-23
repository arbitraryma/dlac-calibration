"""Rewrite the pooled ratio and interval of supp_robust_ratio.tex from the unrounded contrasts behind Table 4 (removes double rounding)."""
import sys, re, pandas as pd
A, f = sys.argv[1:3]
c = pd.concat([pd.read_csv(f'{A}/contrasts_{r}.csv') for r in ('base', 'ptst')]); c = c[(c.lev == .9) & (c.arm == 'M12') & (c.ref == 'M03')]
print(sorted(c.ds.unique()))
B = {'Global Ridge': 'F01', 'Global LightGBM': 'F03', 'Local LightGBM': 'F05', 'N-HiTS': 'F06', 'PatchTST': 'F09', 'Chronos-2': 'F07a', 'TimesFM-2.5': 'F08'}
G = {'London': 'london', 'Ausgrid': 'ausgrid', 'SSEN': 'ssen', 'Full London': None}  # full London is not in Table 4; left as is
ds, out = None, []
for l in open(f):
    p = [x.strip() for x in l.split('&')]
    if len(p) >= 4 and p[1] in B:
        ds = G.get(p[0].replace('\\addlinespace', '').strip(), ds)
        if ds is None: out.append(l); continue
        r = c[(c.ds == ds) & (c.bb == B[p[1]])]; assert len(r) == 1, (ds, p[1], len(r)); r = r.iloc[0]
        new = re.sub(r'\d\.\d{3}( ?)\[\d\.\d{3}, ?\d\.\d{3}\]', lambda m: f'{r.IS:.3f}{m[1]}[{r.IS_lo:.3f}, {r.IS_hi:.3f}]', l)
        old = [float(x) for x in re.findall(r'\d\.\d{3}', l)[:3]]; assert max(abs(old[0] - r.IS), abs(old[1] - r.IS_lo), abs(old[2] - r.IS_hi)) < .0025, (l, r.IS, r.IS_lo, r.IS_hi)
        if new != l: print('-', l.strip(), '\n+', new.strip())
        l = new
    out.append(l)
open(f, 'w').write(''.join(out))
