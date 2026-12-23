"""Final validation, one (cell, backbone, level) task.

Reproduces the original methods with the hyper-parameters the main run selected on validation days (read from
results/raw/<cell>/<bb>_<lev>.json; verified against the stored compact arrays), and adds
  * stronger baselines: AgACI, PID-SC (P + I + quantile scorecaster, approx.), CC (linear conditional conformal,
    approx.) and CC+B, A1 (= localisation on the forecast level only) +B;
  * the disagreement / state ablation (--abl 1): localisation on single states and combinations (+B);
  * extended outputs (fvlib.compact2): tail pinball losses, decision losses in kWh, forecast-time risk strata;
  * measured run time per component.
Every new tuning choice uses the validation tuning days (interval days 6..19) and the original selection rule.

  python final_validation/scripts/fv_cell.py --cell london_w0 --bb C2N --level 0.9 [--abl 1]
-> results/fv/<cell>/<bb>_<lev>.npz / .json
"""
import argparse, json, os, resource, sys, time
import numpy as np
import pandas as pd

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
sys.path.insert(0, HERE); sys.path.insert(0, FV); sys.path.insert(0, os.path.join(HERE, 'scripts'))
from hcal import cell as CL, metrics as MT, online as OL
from hcal.engine import K0, S, H, ESS_MIN
import fvlib as FL
from run_cell import Task, iv
RES = CL.RES


class FVTask:
    def __init__(self, a):
        a.smoke, a.set = 0, 'core'
        self.a = a
        self.T = T = Task(a)
        self.info = json.load(open(os.path.join(HERE, RES, 'raw', a.cell, f'{a.bb}_{a.level}.json')))
        self.ref = np.load(os.path.join(HERE, RES, 'raw', a.cell, f'{a.bb}_{a.level}.npz'))
        self.out, self.meta, self.time = {}, dict(task=vars(a)), {}
        c = T.c
        ds, w = a.cell.split('_w')
        sg = np.load(os.path.join(HERE, RES, 'cache_pools', f'singles_{a.cell}.npz'), allow_pickle=True)
        td, t0 = int(sg['td']), str(sg['t0'])[:10]
        dates = pd.date_range(pd.Timestamp(t0) + pd.Timedelta(days=td - 28), periods=56, freq='D')
        self.meta.update(td=td, t0=t0, first_test_date=str(dates[28].date()))
        sd, mu = c['sd_load'][None, :, None, None], c['mean_load'][None, :, None, None]
        self.kwh = (sd, mu)
        self.ykwh = iv(T.Y) * sd + mu
        W = self.W = int(self.info['W'][0])
        self.uh = T.hist(W)
        # forecast-time strata (thresholds from validation days 1..27 where data-driven)
        yh = T.yhat
        flat = yh.reshape(56, c['N'], S * H)
        prev = np.concatenate([np.concatenate([flat[:1, :, :1], flat[:-1, :, -1:]], 0), flat[:, :, :-1]], -1)
        ramp = (flat - prev).reshape(yh.shape)
        off = np.array([d.weekday() >= 5 for d in dates], np.int8)
        st = dict(d=CL.bins(c['d']), level=CL.bins(yh), vol=CL.bins(self.uh), ramp=CL.bins(ramp),
                  slot=np.broadcast_to(np.arange(S, dtype=np.int8)[None, None, :, None], yh.shape),
                  weekend=np.broadcast_to(off[:, None, None, None], yh.shape).astype(np.int8),
                  realised=CL.bins(T.Y))                          # realised: descriptive only (uses outcomes)
        if T.nat is not None:
            st['nu'] = CL.bins(np.log(T.nat))
        self.strata = {k: iv(np.ascontiguousarray(v)) for k, v in st.items()}
        self.nstrat = {k: np.stack([np.bincount(v[MT.JTEST][j].ravel(), minlength=int(v.max()) + 1)
                                    for j in range(28)]) for k, v in self.strata.items()}

    def tic(self):
        self._t = time.perf_counter()

    def toc(self, name):
        self.time[name] = self.time.get(name, 0) + time.perf_counter() - self._t

    def put(self, name, lo, hi):
        T = self.T
        self.out[name] = FL.compact2(lo, hi, T.Yi, T.lev, self.strata, self.ykwh, *self.kwh)

    def put_b(self, name, lo, hi, u, eta=None):
        """record base and +B; eta None -> select on tuning days (original rule)."""
        T = self.T
        self.put(name, lo, hi)
        ui = iv(u)
        self.tic()
        if eta is None:
            cands = {e: OL.layer_b(lo, hi, T.Yi, ui, T.lev, e)[:2] for e in OL.ETAS}
            eta, ok, _ = MT.select(cands, T.Yi, T.lev)
            l2, h2 = cands[eta]
            self.meta.setdefault('eta', {})[name] = [eta, ok]
        else:
            l2, h2, _ = OL.layer_b(lo, hi, T.Yi, ui, T.lev, eta)
        self.toc('layerB_' + name)
        self.put(name + '+B', l2, h2)
        return l2, h2

    def check(self, name, ref):
        if f'{ref}|wk' in self.ref.files:
            self.meta.setdefault('repro_maxabs_wk', {})[name] = float(np.abs(self.out[name]['wk'] -
                                                                         self.ref[f'{ref}|wk']).max())

    def run(self):
        T, a, info, W, uh = self.T, self.a, self.info, self.W, self.uh
        c, lev = T.c, T.lev
        eta = {k: v[0] for k, v in info['eta'].items()}
        deff = info['deff']
        Rm, Rp = T.scores(uh)
        lo0, hi0 = T.base
        # ---- raw native + M04
        if T.track == 'II':
            self.put_b('M00', iv(lo0), iv(hi0), uh, eta.get('M00', 0.0))
            self.out['M04'] = self.out.pop('M00+B')
            self.check('M04', 'M00+B')
        # ---- M01 / M03
        self.tic(); bnd, _, _ = T.calibrate(uh, W); self.toc('M01_calibrate')
        self.put_b('M01', *bnd[1.0], uh, eta['M01'])
        self.out['M03'] = self.out.pop('M01+B'); self.check('M01', 'M01'); self.check('M03', 'M01+B')
        # ---- ACI (M05) and AgACI experts
        self.tic()
        g5 = info['M05_gamma'][0]
        experts = {}
        for g in sorted(set(FL.AGACI_GAMMAS + [g5])):
            experts[g] = OL.aci(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, g)[:2]
        self.toc('ACI_experts')
        self.put('M05', *experts[g5]); self.check('M05', 'M05')
        self.tic()
        ex = [MT.cap_infinite(*experts[g])[:2] for g in FL.AGACI_GAMMAS]
        self.put('AgACI', *FL.agaci(ex, T.Yi, lev, iv(uh)))
        self.toc('AgACI_aggregate')
        experts = ex = None
        # ---- PID (M06, reproduced) and PID-SC (new, tuned on validation)
        ps_m, ps_p = OL.PooledSorted(Rm, W), OL.PooledSorted(Rp, W)
        q0m = np.full(c['N'], np.median([ps_m.q(K0, s, [T.p])[0] for s in range(S)]))
        q0p = np.full(c['N'], np.median([ps_p.q(K0, s, [T.p])[0] for s in range(S)]))
        rngs = np.nanmedian([np.nanmax(R[1:K0], axis=(0, 2, 3)) - np.nanmin(R[1:K0], axis=(0, 2, 3)) for R in (Rm, Rp)])
        lr, kk = info['M06_lr_k'][0]
        self.tic()
        self.put('M06', *OL.pid_pi(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, lr, kk * rngs, q0m=q0m, q0p=q0p))
        self.toc('M06'); self.check('M06', 'M06')
        self.tic()
        al2 = (1 - lev) / 2
        sc = [FL.own_quantile(Rm, W, 1 - al2), FL.own_quantile(Rp, W, 1 - al2)]
        cands = {(l, k): FL.pid_sc(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, l, k * rngs, sc=sc)
                 for l in (0.01, 0.05, 0.1, 0.5) for k in (0.0, 0.5, 1.0, 2.0)}
        g, ok, _ = MT.select(cands, T.Yi, lev)
        self.meta['PIDSC_lr_k'] = [list(g), ok]
        self.put('PID-SC', *cands[g]); cands = None
        self.toc('PIDSC_tune')
        # ---- CQR (M07) as in the main run
        if T.track == 'II':
            one = np.ones_like(uh)
            bnd, _, _ = T.calibrate(one, W)
            self.put('M07', *bnd[1.0]); self.check('M07', 'M07')
        else:
            lv, Q = c['lgbq']
            pr = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95)}.get(lev)
            if pr is not None:
                bq = (Q[..., lv.index(pr[0])], Q[..., lv.index(pr[1])])
                bnd, _, _ = T.calibrate(uh, W, base=bq)
                self.put('M07', *bnd[1.0]); self.check('M07', 'M07')
        # ---- conditional conformal, linear class (new)
        self.tic()
        Fx = FL.cc_features(c, T.yhat, T.nat)
        fm_ = FL.cc_lin(Rm, Fx, W, T.p); fp_ = FL.cc_lin(Rp, Fx, W, T.p)
        self.toc('CC_fit')
        self.put_b('CC', iv(lo0 - uh * fm_), iv(hi0 + uh * fp_), uh)
        # ---- Layer A (M09) / M11 reproduced with the selected (tau, lam), kappa, eta
        dpos = c['d'] + np.nanmedian(c['d'][1:28])
        fmstate = T.nat is not None
        if fmstate:
            u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, T.nat, dpos])[0]), \
                {'nu': np.log(T.nat), 'd': c['d'], 'y': T.yhat}
        else:
            u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, dpos])[0]), {'d': c['d'], 'y': T.yhat}
        tau, lam = info['loc']['M09']['choice']
        k11 = info['M11_kappa'][0]
        self.tic()
        Z = CL.states(c, comps9); cc = CL.centroids(Z, K=a.K)
        self.toc('M09_states')
        self.tic()
        b9, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=deff)
        self.toc('M09_calibrate')
        self.tic()
        b11, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0] + [('kappa', k) for k in (3, 10, 30, 100)],
                                deff=deff)
        self.toc('M11_calibrate_all_kappas')
        self.put_b('M09', *b9[1.0], u9, eta['M09'])
        self.out['M12'] = self.out.pop('M09+B'); self.check('M09', 'M09'); self.check('M12', 'M09+B')
        self.put_b('M11', *b11[('kappa', k11)], u9, eta['M11'])
        self.out['M14'] = self.out.pop('M11+B'); self.check('M11', 'M11'); self.check('M14', 'M11+B')
        b9 = b11 = None
        # ---- level-only localisation baseline A1 (+B) and the state ablation
        abl = {'A1': {'y': T.yhat}}
        if a.abl:
            lu = np.log(uh)
            abl.update({'L-u': {'u': lu}, 'L-d': {'d': c['d']}, 'L-yu': {'y': T.yhat, 'u': lu},
                        'L-yd': {'y': T.yhat, 'd': c['d']}, 'L-yud': {'y': T.yhat, 'u': lu, 'd': c['d']}})
            if fmstate:
                ln = np.log(T.nat)
                abl.update({'L-nu': {'nu': ln}, 'L-nud': {'nu': ln, 'd': c['d']},
                            'L-yunu': {'y': T.yhat, 'u': lu, 'nu': ln},
                            'L-yunud': {'y': T.yhat, 'u': lu, 'nu': ln, 'd': c['d']}})
            for nm, f in (('S-fitd', [uh, dpos]),) + ((('S-fitnu', [uh, T.nat]),) if fmstate else ()):
                us = CL.floor_scale(CL.fit_scale(T.e, f)[0])
                bnd, _, _ = T.calibrate(us, W)
                self.put_b(nm, *bnd[1.0], us)
        for nm, comps in abl.items():
            self.tic()
            bnd, _ = T.localise(nm, uh, W, comps)
            self.toc(f'{nm}_localise_grid6')
            self.put_b(nm, *bnd[1.0], uh)
        self.meta['loc'] = T.info.get('loc', {})
        return self.save()

    def run_lag(self):
        """Feedback-latency sensitivity: M03 / M12 (and M04) with Layer B fed by outcomes one day later (lag 2),
        at the main run's eta and with eta reselected on tuning days. Calibration windows are unchanged."""
        T, info, W, uh = self.T, self.info, self.W, self.uh
        c, lev = T.c, T.lev
        eta = {k: v[0] for k, v in info['eta'].items()}
        deff = info['deff']
        bases = {}
        if T.track == 'II':
            bases['M04'] = (iv(T.base[0]), iv(T.base[1]), uh, eta.get('M00', 0.0))
        bnd, _, _ = T.calibrate(uh, W)
        bases['M03'] = (*bnd[1.0], uh, eta['M01'])
        dpos = c['d'] + np.nanmedian(c['d'][1:28])
        if T.nat is not None:
            u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, T.nat, dpos])[0]), \
                {'nu': np.log(T.nat), 'd': c['d'], 'y': T.yhat}
        else:
            u9, comps9 = CL.floor_scale(CL.fit_scale(T.e, [uh, dpos])[0]), {'d': c['d'], 'y': T.yhat}
        tau, lam = info['loc']['M09']['choice']
        Z = CL.states(c, comps9); cc = CL.centroids(Z, K=self.a.K)
        b9, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=deff)
        bases['M12'] = (*b9[1.0], u9, eta['M09'])
        for nm, (lo, hi, u, e) in bases.items():
            ui = iv(u)
            for lag in (1, 2):
                l2, h2, _ = FL.layer_b_lag(lo, hi, T.Yi, ui, lev, e, lag)
                self.put(f'{nm}-lag{lag}', l2, h2)
            cands = {e2: FL.layer_b_lag(lo, hi, T.Yi, ui, lev, e2, 2)[:2] for e2 in OL.ETAS}
            e2, ok, _ = MT.select(cands, T.Yi, lev)
            self.meta.setdefault('eta_lag2', {})[nm] = [e2, ok]
            self.put(f'{nm}-lag2sel', *cands[e2])
        ref = {'M03': 'M01+B', 'M12': 'M09+B', 'M04': 'M00+B'}
        for nm in bases:
            self.check(f'{nm}-lag1', ref[nm])
        return self.save('fv_lag')

    def save(self, sub='fv'):
        a = self.a
        od = os.path.join(HERE, RES, sub, a.cell)
        os.makedirs(od, exist_ok=True)
        arr = {f'{m}|{k}': v for m, r in self.out.items() for k, v in r.items() if isinstance(v, np.ndarray)}
        arr.update({f'nstrat|{k}': v for k, v in self.nstrat.items()})
        arr['sd_load'] = self.T.c['sd_load']; arr['mean_load'] = self.T.c['mean_load']
        np.savez_compressed(os.path.join(od, f'{a.bb}_{a.level}.npz'), **arr)
        self.meta['seconds_total'] = round(time.time() - self.T.t0, 1)
        self.meta['time'] = {k: round(v, 3) for k, v in self.time.items()}
        self.meta['peak_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        self.meta['N'] = int(self.T.c['N'])
        self.meta['inf'] = {m: r['inf'] for m, r in self.out.items()}
        json.dump(self.meta, open(os.path.join(od, f'{a.bb}_{a.level}.json'), 'w'), indent=1, default=str)
        print('saved', len(self.out), 'methods; repro', self.meta.get('repro_maxabs_wk'), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--bb', required=True)
    ap.add_argument('--level', type=float, default=0.9)
    ap.add_argument('--abl', type=int, default=0)
    ap.add_argument('--K', type=int, default=256)
    ap.add_argument('--lag', type=int, default=0, help='1: feedback-latency sensitivity only (results/fv_lag)')
    a = ap.parse_args()
    t = FVTask(a)
    t.run_lag() if a.lag else t.run()


if __name__ == '__main__':
    main()
