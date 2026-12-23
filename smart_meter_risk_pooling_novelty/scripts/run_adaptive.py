"""M19 policy-tree shrinkage for the primary two-way families of one (dataset, window, V).
  python scripts/run_adaptive.py --config configs/pilot.yaml --dataset london --window 2 --V 7
Writes <out_dir>/<ds>_w<k>/V<V>/adaptive_<family>.npz (rule 'tree', same arrays as the family files)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import yaml
from rpool.adaptive import all_features, policy_tree, FEATS
from rpool.experiment import fname, J_TEST, grid_of, NT, DAY

BASE = ['tw|global|cur', 'tw|cluster|cur', 'tw|riskS|R3|28|1.0|ref']
ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/pilot.yaml')
ap.add_argument('--dataset', required=True)
ap.add_argument('--window', type=int, required=True)
ap.add_argument('--V', type=int, required=True)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
d = np.load(os.path.join(cfg['cache_dir'], f'{a.dataset}_w{a.window}.npz'), allow_pickle=True)
E = d['E'].astype(np.float64)
vdir = os.path.join(cfg['out_dir'], f'{a.dataset}_w{a.window}', f'V{a.V}')
for fam in BASE:
    outp = os.path.join(vdir, 'adaptive_' + fname(fam)[4:])
    if os.path.exists(outp):
        continue
    t0 = time.time()
    f = np.load(os.path.join(vdir, fname(fam)))
    L, A = f['L_all'], f['A_all']                            # (nθ, N, nJ, S)
    parts = fam.split('|')
    F = all_features(E, d['lab4'], int(d['window']), a.V, '|'.join(parts[1:-1]), parts[-1])
    choice, depth, scores, tree = policy_tree(F, L)
    N, nJ, S = choice.shape
    ix = (choice, np.arange(N)[:, None, None], np.arange(nJ)[None, :, None], np.arange(S)[None, None, :])
    sse, sae = L[ix], A[ix]
    grid = grid_of(fam)
    out = {'tree|sse_d': sse.sum(2), 'tree|sae_d': sae.sum(2), 'tree|sse_s': sse[:, J_TEST].sum(1),
           'tree|sae_s': sae[:, J_TEST].sum(1), 'tree|sse_full': sse.astype(np.float32),
           'tree|choice_test': choice[:, J_TEST].astype(np.int16), 'depth': depth, 'inner_scores': np.array(scores),
           'tree_text': tree.describe([str(g) for g in grid]), 'features': np.array(FEATS),
           'F_test_mean': F[:, J_TEST].mean((0, 1))}
    np.savez_compressed(outp, **out)
    print(f'{a.dataset} w{a.window} V{a.V} {fam}: depth {depth} inner {np.round(scores, 1)} ({time.time()-t0:.0f}s)\n'
          + tree.describe([str(g) for g in grid]), flush=True)
