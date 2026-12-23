"""Calibrate the PatchTST backbone (F09) with the UNCHANGED calibration code.

Runs scripts/run_cell.py (main run: hyper-parameter selection on tuning days, original rule and grids) or
final_validation/scripts/fv_cell.py (all methods, baselines, decision losses, strata) for backbone F09, with:
  * HCAL_RESULTS = applied_energy_revision/results/hcal, so every output (raw/, fv/, summary/) goes to the revision
    folder; cache_pools/ there holds symlinks to the original singles caches (read only);
  * hcal.cell.load_cell wrapped to add c['err']['F09'] = PatchTST errors aligned to the cell's unit ids.
The disagreement set (P6) and every other input are unchanged; PatchTST is a target backbone only.

  python applied_energy_revision/scripts/ae_ptst_cell.py run_cell --cell london_w0 --bb F09 --level 0.9 --set full
  python applied_energy_revision/scripts/ae_ptst_cell.py fv_cell  --cell london_w0 --bb F09 --level 0.9 [--abl 1]
"""
import os, runpy, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AE = os.path.join(HERE, 'applied_energy_revision')
os.environ['HCAL_RESULTS'] = 'applied_energy_revision/results/hcal'
sys.path.insert(0, HERE)
from hcal import cell as CL  # noqa: E402

CAND = {'london': os.path.join(AE, 'results', 'candidates_patchtst'),
        'ausgrid': os.path.join(AE, 'results', 'candidates_patchtst'),
        'ssen': os.path.join(AE, 'results', 'external', 'candidates_patchtst')}
_orig = CL.load_cell


def load_cell(ds, w):
    c = _orig(ds, w)
    z = np.load(os.path.join(CAND[ds], f'{ds}_w{w}_s0.npz'), allow_pickle=True)
    assert not bool(z['smoke']), 'smoke output'
    pos = {str(k): i for i, k in enumerate(z['ids'])}
    sel = np.array([pos[k] for k in c['ids']])
    E = z['E'][sel][:, :, list(map(str, z['names'])).index('patchtst:Global')]
    assert np.isfinite(E).all()
    c['err']['F09'] = CL.lay(E)
    return c


CL.load_cell = load_cell
CL.SINGLE['F09'] = 'patchtst:Global#s0'
TGT = {'run_cell': os.path.join(HERE, 'scripts', 'run_cell.py'),
       'fv_cell': os.path.join(HERE, 'final_validation', 'scripts', 'fv_cell.py')}

if __name__ == '__main__':
    name = sys.argv[1]
    sys.path.insert(0, os.path.join(HERE, 'scripts')); sys.path.insert(0, os.path.join(HERE, 'final_validation'))
    sys.path.insert(0, os.path.join(HERE, 'final_validation', 'scripts'))
    sys.argv = [TGT[name]] + sys.argv[2:]
    runpy.run_path(TGT[name], run_name='__main__')
