"""Decision study aggregation: asymmetric newsvendor loss c_u (y - a)+ + c_o (a - y)+, c_o = 1, c_u = tau / (1 - tau),
in kWh per household (feeder: per meter) half-hour over the 28 test days, pooled over the windows of a group.

Arms
  * calibrated methods: provision a = upper bound of the (2 tau - 1) central interval, i.e. a tau-quantile
    (tau 0.95 <- level 0.9, tau 0.9 <- level 0.8, tau 0.8 <- level 0.6 [confirmatory only]); from fv/<cell>/<bb>_<lev>.npz
    key '<method>|dl';
  * point: a = point forecast (FM median for C2N / TFN), every tau incl. 0.5; from fv_dec/<cell>.npz;
  * rawq: a = native FM tau-quantile where the model has that head (Chronos-2 0.5-0.95; TimesFM-2.5 0.5-0.9).
Loss of every arm is the pinball loss at tau scaled by 1 / (1 - tau) (equivalence noted in the report); this is a stylised
backtest of a provisioning rule, not a monetary claim.

Inference: paired moving-block bootstrap over test days (L = 7, no wrap, blocks shared by every household and arm of a
window, windows independent), B = 2000; basic and percentile 95 % CIs for the difference (arm - M12) in kWh and the ratio.
-> results/tables/fv_decision.csv (levels), fv_decision_compare.csv (contrasts vs M12)
"""
import os
import sys
import numpy as np
import pandas as pd

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
RES = os.path.join(HERE, os.environ.get('HCAL_RESULTS', 'results'))
GROUPS = {'london': ['london_w0', 'london_w1', 'london_w3', 'london_w4', 'london_w5', 'london_w7'],
          'ausgrid': ['ausgrid_w0', 'ausgrid_w1', 'ausgrid_w2', 'ausgrid_w4', 'ausgrid_w5', 'ausgrid_w7'],
          'ssen': ['ssen_w0', 'ssen_w1', 'ssen_w3', 'ssen_w4', 'ssen_w5']}
BBS = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F07m', 'F08', 'AV-P0', 'AV-P3', 'AV-P6', 'AV-P2', 'AV-P7', 'C2N', 'TFN']
METHODS = ['M00', 'M04', 'M01', 'M03', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC+B', 'M09', 'M12', 'M14']
TAU_LEV = {0.95: 0.9, 0.9: 0.8, 0.8: 0.6, 0.5: None}
SH = 48
B, L, SEED = 2000, 7, 20261211


def block_counts(nd, rng):
    nb = int(np.ceil(nd / L))
    st = rng.integers(0, nd - L + 1, size=(B, nb))
    cnt = np.zeros((B, nd))
    for j in range(nb):
        for k in range(L):
            idx = st[:, j] + k
            np.add.at(cnt, (np.arange(B), idx), 1)
    # trim to nd draws: drop overflow from the last block
    over = nb * L - nd
    if over:
        for k in range(L - over, L):
            idx = st[:, -1] + k
            np.add.at(cnt, (np.arange(B), idx), -1)
    return cnt


def main():
    rng = np.random.default_rng(SEED)
    rows, crows = [], []
    for g, cells in GROUPS.items():
        W = {c: block_counts(28, rng) for c in cells}
        for bb in BBS:
            for tau, lev in TAU_LEV.items():
                per = {}                      # arm -> {cell: per-day sums (28,)}
                den = {}
                for c in cells:
                    fd = os.path.join(RES, 'fv_dec', f'{c}.npz')
                    if not os.path.exists(fd):
                        continue
                    zd = np.load(fd)
                    for arm in ('point', 'rawq'):
                        k = f'{bb}|{arm}|{tau}'
                        if k in zd.files:
                            a = zd[k].astype(float)
                            per.setdefault(arm, {})[c] = a.sum(1)
                            den[c] = a.shape[1] * SH
                    if lev is None:
                        continue
                    ff = os.path.join(RES, 'fv', c, f'{bb}_{lev}.npz')
                    if not os.path.exists(ff):
                        continue
                    z = np.load(ff)
                    for m in METHODS:
                        if f'{m}|dl' in z.files:
                            a = z[f'{m}|dl'].astype(float)
                            per.setdefault(m, {})[c] = a.sum(1)
                            den[c] = a.shape[1] * SH
                if not per:
                    continue
                for arm, d in per.items():
                    cs = sorted(d)
                    est = sum(d[c].sum() for c in cs) / sum(den[c] * 28 for c in cs)
                    rows.append(dict(group=g, bb=bb, tau=tau, level=lev, arm=arm, n_cells=len(cs), loss_kwh=est))
                ref = 'M12' if 'M12' in per else None
                if ref is None:
                    continue
                cs = sorted(per[ref])
                Dn = sum(den[c] * 28 for c in cs)
                bs_den = sum(W[c].sum(1) * den[c] for c in cs)
                r_est = sum(per[ref][c].sum() for c in cs) / Dn
                r_bs = sum(W[c] @ per[ref][c] for c in cs) / bs_den
                for arm, d in per.items():
                    if arm == ref or set(d) != set(cs):
                        continue
                    a_est = sum(d[c].sum() for c in cs) / Dn
                    a_bs = sum(W[c] @ d[c] for c in cs) / bs_den
                    diff, dbs = a_est - r_est, a_bs - r_bs
                    rat, rbs = a_est / r_est, a_bs / r_bs
                    q = lambda x: np.quantile(x, [0.025, 0.975])
                    dq, rq = q(dbs), q(rbs)
                    crows.append(dict(group=g, bb=bb, tau=tau, level=lev, arm=arm, ref=ref, n_cells=len(cs),
                                      loss_arm=a_est, loss_M12=r_est, diff_kwh=diff,
                                      diff_lo=2 * diff - dq[1], diff_hi=2 * diff - dq[0], diff_plo=dq[0], diff_phi=dq[1],
                                      ratio=rat, ratio_lo=2 * rat - rq[1], ratio_hi=2 * rat - rq[0],
                                      p_two=max(1 / B, float(np.mean(np.abs(dbs - diff) >= abs(diff))))))
            print(g, bb, flush=True)
    od = os.path.join(RES, 'tables')
    pd.DataFrame(rows).to_csv(os.path.join(od, 'fv_decision.csv'), index=False)
    pd.DataFrame(crows).to_csv(os.path.join(od, 'fv_decision_compare.csv'), index=False)
    print('wrote', len(rows), len(crows))


if __name__ == '__main__':
    main()
