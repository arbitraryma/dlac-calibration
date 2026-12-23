"""Overload-alert analysis (POST-CONFIRMATORY), Phase 2a: regenerate the test-day half-hourly UPPER bounds of the
stored SSEN calibration runs.

Why: final_validation/scripts/fv_cell.py stored only per-(test day, feeder) sums (fvlib.compact2), not the bounds.
What: subclass fv_cell.FVTask and run the SAME code path with the SAME stored selections (results/raw/<cell>/
<bb>_<lev>.json). No backbone is retrained and no calibration hyper-parameter is re-tuned. Where fv_cell itself runs
a fixed validation-day selection (PID-SC grid, CC+B eta), the identical deterministic rule is re-run. All randomness
in that code path is locally seeded. Methods that the alert analysis does not use (M11/M14, A1, state ablation) are
skipped; skipping them does not change the other methods, because no state is shared between them.
Check: for every method, the recomputed compact arrays (wk, mlo, mhi) are compared element-wise with the frozen
results/fv arrays and the differences are written to the output json.

Output (new folder only): analysis/overload_alert/work/bounds/<cell>/<bb>_<lev>.npz with
  U|<method>  (28, N, 48) float32  upper bound, kWh per active meter per half-hour (+inf kept if the method emits it)
  dec         (28, N, 48) int8     cross-model disagreement decile (CL.bins, thresholds from pre-test days 1..27)
  ids, td, ykwh (28, N, 48) test outcomes in kWh per meter (for alignment checks)

  python analysis/overload_alert/scripts/oa_bounds.py --cell ssen_w0 --bb F01 --level 0.9
"""
import argparse, importlib.util, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUTROOT = os.path.join(HERE, 'analysis', 'overload_alert', 'work', 'bounds')


def load_ptst_patch():
    """F09 (PatchTST): apply applied_energy_revision/scripts/ae_ptst_cell.py's patch (sets HCAL_RESULTS, adds F09)."""
    p = os.path.join(HERE, 'applied_energy_revision', 'scripts', 'ae_ptst_cell.py')
    spec = importlib.util.spec_from_file_location('ae_ptst_cell', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)                      # module body only: the __main__ block does not run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--bb', required=True)
    ap.add_argument('--level', type=float, default=0.9)
    a = ap.parse_args()
    os.chdir(HERE)
    if a.bb == 'F09':
        load_ptst_patch()
    for p in (HERE, os.path.join(HERE, 'final_validation'), os.path.join(HERE, 'final_validation', 'scripts'),
              os.path.join(HERE, 'scripts')):
        sys.path.insert(0, p)
    import fv_cell as FC
    from fv_cell import FVTask, iv, CL, MT, OL, FL, K0, S, H

    class OATask(FVTask):
        def __init__(self, a):
            a.abl, a.K, a.lag = 0, 256, 0
            super().__init__(a)
            self.U = {}

        def put(self, name, lo, hi):
            super().put(name, lo, hi)
            sd, mu = self.kwh
            u = hi[FL.JTEST] * sd + mu                               # kWh per meter; +inf stays +inf
            self.U[name] = u.reshape(u.shape[0], u.shape[1], -1).astype(np.float32)

        def run_alert(self):
            """fv_cell.FVTask.run restricted to the methods of the alert analysis (same calls, same order)."""
            T, a, info, W, uh = self.T, self.a, self.info, self.W, self.uh
            c, lev = T.c, T.lev
            eta = {k: v[0] for k, v in info['eta'].items()}
            deff = info['deff']
            Rm, Rp = T.scores(uh)
            lo0, hi0 = T.base
            if T.track == 'II':
                self.put_b('M00', iv(lo0), iv(hi0), uh, eta.get('M00', 0.0))
                self.out['M04'] = self.out.pop('M00+B'); self.U['M04'] = self.U.pop('M00+B')
            bnd, _, _ = T.calibrate(uh, W)
            self.put_b('M01', *bnd[1.0], uh, eta['M01'])
            self.out['M03'] = self.out.pop('M01+B'); self.U['M03'] = self.U.pop('M01+B')
            g5 = info['M05_gamma'][0]
            experts = {}
            for g in sorted(set(FL.AGACI_GAMMAS + [g5])):
                experts[g] = OL.aci(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, g)[:2]
            self.put('M05', *experts[g5])
            ex = [MT.cap_infinite(*experts[g])[:2] for g in FL.AGACI_GAMMAS]
            self.put('AgACI', *FL.agaci(ex, T.Yi, lev, iv(uh)))
            experts = ex = None
            ps_m, ps_p = OL.PooledSorted(Rm, W), OL.PooledSorted(Rp, W)
            q0m = np.full(c['N'], np.median([ps_m.q(K0, s, [T.p])[0] for s in range(S)]))
            q0p = np.full(c['N'], np.median([ps_p.q(K0, s, [T.p])[0] for s in range(S)]))
            rngs = np.nanmedian([np.nanmax(R[1:K0], axis=(0, 2, 3)) - np.nanmin(R[1:K0], axis=(0, 2, 3))
                                 for R in (Rm, Rp)])
            lr, kk = info['M06_lr_k'][0]
            self.put('M06', *OL.pid_pi(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, lr, kk * rngs, q0m=q0m, q0p=q0p))
            al2 = (1 - lev) / 2
            sc = [FL.own_quantile(Rm, W, 1 - al2), FL.own_quantile(Rp, W, 1 - al2)]
            cands = {(l, k): FL.pid_sc(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, l, k * rngs, sc=sc)
                     for l in (0.01, 0.05, 0.1, 0.5) for k in (0.0, 0.5, 1.0, 2.0)}
            g, ok, _ = MT.select(cands, T.Yi, lev)
            self.meta['PIDSC_lr_k'] = [list(g), ok]
            self.put('PID-SC', *cands[g]); cands = None
            if T.track == 'II':
                one = np.ones_like(uh)
                bnd, _, _ = T.calibrate(one, W)
                self.put('M07', *bnd[1.0])
            else:
                lv, Q = c['lgbq']
                pr = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95)}.get(lev)
                bq = (Q[..., lv.index(pr[0])], Q[..., lv.index(pr[1])])
                bnd, _, _ = T.calibrate(uh, W, base=bq)
                self.put('M07', *bnd[1.0])
            Fx = FL.cc_features(c, T.yhat, T.nat)
            fm_ = FL.cc_lin(Rm, Fx, W, T.p); fp_ = FL.cc_lin(Rp, Fx, W, T.p)
            self.put_b('CC', iv(lo0 - uh * fm_), iv(hi0 + uh * fp_), uh)
            dpos = c['d'] + np.nanmedian(c['d'][1:28])
            if T.nat is not None:
                u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, T.nat, dpos])[0]), \
                    {'nu': np.log(T.nat), 'd': c['d'], 'y': T.yhat}
            else:
                u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, dpos])[0]), {'d': c['d'], 'y': T.yhat}
            tau, lam = info['loc']['M09']['choice']
            Z = CL.states(c, comps9); cc = CL.centroids(Z, K=a.K)
            b9, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=deff)
            self.put_b('M09', *b9[1.0], u9, eta['M09'])
            self.out['M12'] = self.out.pop('M09+B'); self.U['M12'] = self.U.pop('M09+B')

        def save_alert(self):
            a = self.a
            ref_path = os.path.join(HERE, FC.RES, 'fv', a.cell, f'{a.bb}_{a.level}.npz')
            ref = np.load(ref_path)
            rep = {}
            for m, r in self.out.items():
                d = {}
                for k in ('wk', 'mlo', 'mhi'):
                    key = f'{m}|{k}'
                    d[k] = float(np.abs(r[k].astype(float) - ref[key].astype(float)).max()) if key in ref.files \
                        else None
                rep[m] = d
            od = os.path.join(OUTROOT, a.cell)
            os.makedirs(od, exist_ok=True)
            dec = self.strata['d'][FL.JTEST]
            ykwh = self.ykwh[FL.JTEST]
            arr = {f'U|{m}': u for m, u in self.U.items()}
            arr.update(dec=dec.reshape(dec.shape[0], dec.shape[1], -1).astype(np.int8),
                       ykwh=ykwh.reshape(ykwh.shape[0], ykwh.shape[1], -1).astype(np.float32),
                       ids=np.array(self.T.c['ids']), td=np.int64(self.meta['td']))
            np.savez_compressed(os.path.join(od, f'{a.bb}_{a.level}.npz'), **arr)
            meta = dict(status='POST-CONFIRMATORY overload-alert analysis', task=vars(a), ref=ref_path,
                        repro_maxabs=rep, inf_share={m: r['inf'] for m, r in self.out.items()},
                        PIDSC_lr_k=self.meta.get('PIDSC_lr_k'), eta_new=self.meta.get('eta'),
                        seconds=round(time.time() - self.T.t0, 1), td=self.meta['td'])
            json.dump(meta, open(os.path.join(od, f'{a.bb}_{a.level}.json'), 'w'), indent=1, default=str)
            bad = {m: d for m, d in rep.items() if any(v is None or v > 1e-3 for v in d.values())}
            print('saved', sorted(self.U), 'repro mismatches:', bad or 'none', flush=True)

    t = OATask(a)
    t.run_alert()
    t.save_alert()


if __name__ == '__main__':
    main()
