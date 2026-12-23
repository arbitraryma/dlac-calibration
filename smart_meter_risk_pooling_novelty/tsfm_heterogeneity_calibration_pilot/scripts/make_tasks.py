"""Write task files (one command per line) for slurm/array.sbatch.
  python scripts/make_tasks.py rpool|cells|sim
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal.cell import DEV, CONF
ALL = {ds: sorted(DEV[ds] + CONF[ds]) for ds in DEV}
kind = sys.argv[1]
role = sys.argv[2] if len(sys.argv) > 2 else 'all'
cells = [f'{ds}_w{w}' for ds in ALL for w in ALL[ds]
         if role == 'all' or (role == 'dev') == (w in DEV[ds])]
L = []
if kind == 'rpool':
    import yaml
    for p in ['P0', 'P1', 'P3', 'P4', 'P5', 'P6', 'P6q', 'P2', 'P7']:
        cfg = yaml.safe_load(open(os.path.join(HERE, 'configs', f'{p}.yaml')))
        n = sum(len(v['windows']) for v in cfg['datasets'].values()) * 5
        L += [f'python scripts/run_pool_task.py --config configs/{p}.yaml --task {t}' for t in range(n)]
elif kind == 'cells':
    for c in cells:
        dev = any(c == f'{ds}_w{w}' for ds in DEV for w in DEV[ds])
        bbs = [('C2N', 'full'), ('TFN', 'full'), ('AV-P6', 'full'), ('F07a', 'core'), ('F08', 'core'),
               ('AV-P0', 'core'), ('F01', 'core'), ('F03', 'core'), ('F05', 'core'), ('F07m', 'core'),
               ('AV-P3', 'core')]
        if dev:
            bbs += [('F06', 'core'), ('AV-P2', 'core'), ('AV-P7', 'core')]
        for bb, st in bbs:
            for lev in (0.9, 0.8):
                L.append(f'python scripts/run_cell.py --cell {c} --bb {bb} --level {lev} --set {st}')
elif kind == 'sim':
    for st in ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']:
        for r0 in range(0, 100, 25):
            L.append(f'python scripts/simulate.py --settings {st} --reps 25 --rep0 {r0} --levels 0.9 0.8 '
                     f'--tag {st}_r{r0}')
out = os.path.join(HERE, 'configs', f'tasks_{kind}_{role}.txt')
open(out, 'w').write('\n'.join(L) + '\n')
print(out, len(L))
