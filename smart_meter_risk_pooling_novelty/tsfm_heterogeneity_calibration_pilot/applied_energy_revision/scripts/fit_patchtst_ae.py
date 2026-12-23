"""PatchTST backbone for the Applied Energy revision (post-confirmatory, added backbone).

Runs the UNCHANGED N-HiTS global-model pipeline (../../../ibex_run/fit_nhits.py, with the final-validation
evaluation-household adaptation of final_validation/scripts/fit_nhits_fv.py) with the model replaced by
neuralforecast's PatchTST, built by ../../../ibex_run/fit_dl.make_models (the project's DL config: input 336
half-hours = 7 days, horizon 48, identity scaler on the training-standardised series, max_steps 3000,
early stopping on the last 7 training days, lr 1e-3). PatchTST uses library defaults for its own architecture and
is univariate / channel-independent: it receives load history only (no temperature or calendar inputs; same
information class as the foundation models). One global model per (dataset, window); parameters shared across
households; trained once before the first forecast origin; 56 day-ahead midnight forecasts without refitting.
Only stage G is used. Output: <out>/<dataset>_w<k>_s<seed>.npz with names ['patchtst:Global'].

  cd /ibex/user/USER/ra_ms_sap/ibex_run
  python <this> --dataset london --window 0 --seed 0 --out <dir> --stage G   (then --stage merge)
"""
import os, sys
sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tsfm pilot
sys.path.insert(0, os.path.join(HERE, 'final_validation', 'scripts'))
import fit_nhits_fv  # noqa: E402  (installs the evaluation-household adaptation on fit_nhits)
import fit_nhits as FN  # noqa: E402
import fit_dl  # noqa: E402

FN.NAMES = ['patchtst:Global']
FN.STAGE_COL = {'G': 0}


def make_models(cfg, names, futr, smoke, seed):
    return fit_dl.make_models(cfg, ['PatchTST'], futr, smoke, seed)


FN.make_models = make_models

if __name__ == '__main__':
    import argparse
    if '--stage' in sys.argv and sys.argv[sys.argv.index('--stage') + 1] not in ('G', 'merge'):
        raise SystemExit('only stages G and merge are used for PatchTST')
    FN.main()
