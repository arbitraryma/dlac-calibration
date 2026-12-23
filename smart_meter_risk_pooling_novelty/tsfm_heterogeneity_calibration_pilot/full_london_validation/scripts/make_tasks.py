"""Task files for the full-London arrays (protocol §6, §12). Original scopes are copied from the 200-household study:
run_cell --set full for AV-P6, C2N, TFN (core otherwise); fv_cell --abl 1 for AV-P6, C2N, F03, F07a, TFN at 90 %.
  python full_london_validation/scripts/make_tasks.py   -> full_london_validation/configs/tasks_*.txt
"""
import os
FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 'python full_london_validation/scripts/flv_run.py'
CONF = [0, 1, 3, 4, 5, 7]
FULLSET = {'AV-P6', 'C2N', 'TFN'}
ABL90 = {'AV-P6', 'C2N', 'F03', 'F07a', 'TFN'}
PRIM = ['C2N', 'TFN', 'AV-P6', 'AV-P0', 'F01', 'F03', 'F05', 'F07a', 'F08']


def pair(mode, w, bb, lev, nsub='all', setx=None, abl=None, rc=True):
    s = setx or ('full' if bb in FULLSET and lev in (0.9, 0.8) else 'core')
    a = abl if abl is not None else int(bb in ABL90 and lev == 0.9)
    env = f'FLV_MODE={mode} FLV_N={nsub}'
    cmd = f'{env} {P} fv_cell --cell london_w{w} --bb {bb} --level {lev} --abl {a}'
    if rc:
        cmd = f'{env} {P} run_cell --cell london_w{w} --bb {bb} --level {lev} --set {s} && ' + cmd
    return cmd


def write(name, lines):
    open(os.path.join(FLV, 'configs', f'tasks_{name}.txt'), 'w').write('\n'.join(lines) + '\n')
    print(name, len(lines))


# Stage 1: equivalence on the original caches (3 tasks with distinct code paths)
write('equiv', [pair('orig', 0, 'F07a', 0.9), pair('orig', 0, 'C2N', 0.8), pair('orig', 3, 'AV-P6', 0.9)])
# Stage 1: profiling on a development window (config B, dev FM caches exist), nested N
write('profile', [pair('B', 2, bb, 0.9, n) for n in (200, 500, 1000, 'all') for bb in ('C2N', 'F07a', 'AV-P6')])
# Stage 3: config A primary, 90 / 80
write('A_main', [pair('A', w, bb, lev) for lev in (0.9, 0.8) for bb in PRIM for w in CONF])
# Stage 4: config B primary, 90 / 80
write('B_main', [pair('B', w, bb, lev) for lev in (0.9, 0.8) for bb in PRIM for w in CONF])
# Stage 5: nested N (config A), calibration scaling
write('A_nested', [pair('A', w, bb, 0.9, n, setx='core', abl=0) for n in (200, 500, 1000, 2000)
                   for bb in ('C2N', 'F07a', 'AV-P6', 'F03') for w in CONF])
# Stage 4: 60 %, secondary backbones
write('A_060', [pair('A', w, bb, 0.6) for bb in ('C2N', 'TFN', 'AV-P6', 'F01', 'F03', 'F07a', 'F08') for w in CONF])
write('A_sec', [pair('A', w, bb, lev) for lev in (0.9, 0.8) for bb in ('F07m', 'AV-P3') for w in CONF])
# latency (fv_cell --lag 1 needs the main run's raw json)
write('A_lag', [f'FLV_MODE=A FLV_N=all {P} fv_cell --cell london_w{w} --bb {bb} --level 0.9 --lag 1'
                for bb in ('C2N', 'F03', 'F07a', 'AV-P6') for w in CONF])
# Stage 4: N-HiTS block (config B only; original held-out scopes: run_cell core, fv_cell --abl 0)
write('B_nhits', [pair('B', w, bb, lev, setx='core', abl=0) for lev in (0.9, 0.8) for bb in ('F06', 'AV-P2', 'AV-P7')
                  for w in CONF])
# decision study, point / raw-quantile arms (needs the AdaptV pools; cheap)
write('dec', [f'FLV_MODE={m} FLV_N=all {P} fv_decision_point --cell london_w{w}' for m in ('A', 'B') for w in CONF])
