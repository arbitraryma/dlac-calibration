"""Run an unchanged project script under the full-London routing (flv_lib) and the exact parallel engine.
  FLV_MODE=A FLV_N=all FLV_WORKERS=16 python full_london_validation/scripts/flv_run.py run_cell --cell london_w0 --bb C2N --level 0.9 --set full
targets: run_cell (scripts/run_cell.py), fv_cell (final_validation/scripts/fv_cell.py), fv_cold, fv_decision_point
Use --serial as the first argument to keep the original single-process Calibrator.quantiles (equivalence audit).
"""
import os, runpy, sys, time, resource, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
serial = sys.argv[1] == '--serial'
if serial:
    sys.argv.pop(1)
import flv_lib as FLL  # noqa: E402  (sets HCAL_RESULTS before hcal is imported anywhere)
FLL.install(parallel=not serial)
TGT = {'run_cell': 'scripts/run_cell.py', 'fv_cell': 'final_validation/scripts/fv_cell.py',
       'fv_cold': 'final_validation/scripts/fv_cold.py', 'flv_cold': 'full_london_validation/scripts/flv_cold.py',
       'fv_decision_point': 'final_validation/scripts/fv_decision_point.py'}
name = sys.argv[1]
path = os.path.join(FLL.HERE, TGT[name])
sys.path.insert(0, os.path.join(FLL.HERE, 'scripts')); sys.path.insert(0, os.path.join(FLL.HERE, 'final_validation'))
sys.argv = [path] + sys.argv[2:]
t0, c0 = time.time(), time.process_time()
runpy.run_path(path, run_name='__main__')
ru = resource.getrusage(resource.RUSAGE_SELF); rc = resource.getrusage(resource.RUSAGE_CHILDREN)
rec = dict(target=name, args=sys.argv[1:], mode=FLL.MODE, nsub=FLL.NSUB, workers=os.environ.get('FLV_WORKERS', '1'),
           serial=serial, wall=round(time.time() - t0, 1), cpu_self=round(ru.ru_utime + ru.ru_stime, 1),
           cpu_children=round(rc.ru_utime + rc.ru_stime, 1), maxrss_self_gb=round(ru.ru_maxrss / 2 ** 20, 2),
           maxrss_child_gb=round(rc.ru_maxrss / 2 ** 20, 2), host=os.uname().nodename,
           job=os.environ.get('SLURM_JOB_ID'), task=os.environ.get('SLURM_ARRAY_TASK_ID'))
os.makedirs(os.path.join(FLL.RES, 'runlog'), exist_ok=True)
tag = '_'.join(a.replace('--', '') for a in sys.argv[1:]).replace(' ', '')
json.dump(rec, open(os.path.join(FLL.RES, 'runlog', f'{name}_{tag}.json'), 'w'), indent=1)
print('FLV_RUNLOG', json.dumps(rec), flush=True)
