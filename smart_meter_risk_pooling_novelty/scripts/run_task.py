"""Run one pilot task. Task ids enumerate (dataset, window, V) with V = 0 meaning the V-free task.
  python scripts/run_task.py --config configs/pilot.yaml --task 5
  python scripts/run_task.py --config configs/pilot.yaml --list
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from rpool.experiment import run_task
from rpool.vfree import run_vfree

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/pilot.yaml')
ap.add_argument('--task', type=int)
ap.add_argument('--list', action='store_true')
ap.add_argument('--families', nargs='*', help='restrict to these families (smoke tests)')
ap.add_argument('--out', default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
if a.families:
    cfg['families_subset'] = a.families
tasks = [(ds, w, V) for ds, sp in cfg['datasets'].items() for w in sp['windows'] for V in [0] + cfg['V_grid']]
if a.list:
    for i, t in enumerate(tasks):
        print(i, *t)
    sys.exit()
ds, w, V = tasks[a.task]
cache = os.path.join(cfg['cache_dir'], f'{ds}_w{w}.npz')
out = a.out or os.path.join(cfg['out_dir'], f'{ds}_w{w}')
T0 = time.time()
log = lambda s: print(f'[{time.time() - T0:7.1f}s] {s}', flush=True)
log(f'task {a.task}: {ds} w{w} V={V}')
if V == 0:
    os.makedirs(out, exist_ok=True)
    run_vfree(cache, os.path.join(out, 'vfree.npz'), cfg['V_grid'], log, cfg.get('vfree_opts'))
else:
    run_task(cache, V, os.path.join(out, f'V{V}'), cfg, log)
