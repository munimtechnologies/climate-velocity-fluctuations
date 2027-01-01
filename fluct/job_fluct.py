# Copyright 2027 Munim, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fluctcheck-v1: machine checks for THEORY-FLUCT-2027-01-01.md (predictions in PLAN-FLUCTCHECK-2027-01-01.md).

Prints ^TESTS, ^CERT, ^RDCASE, ^EXACT, ^IDESUM, ^CAND, ^CLASS, ^SUMMARY and one ^VERDICT line.
Writes /out/results-fluct.json. Commits nothing.
"""
import argparse
import io
import json
import math
import os
import sys
import time
import unittest

import numpy as np

import fluct as F

T0 = time.time()


def fin(x):
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def diff_rates(lf, lc):
    if lf == -math.inf:
        return -math.inf
    if lc == -math.inf:
        return math.inf
    return lf - lc


def run_tests():
    buf = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName("test_fluct")
    res = unittest.TextTestRunner(stream=buf, verbosity=2).run(suite)
    print(buf.getvalue())
    ok = res.wasSuccessful()
    print(f"TESTS {'OK' if ok else 'FAILED'} run={res.testsRun} failures={len(res.failures)} errors={len(res.errors)}",
          flush=True)
    return ok


# ----------------------------------------------------------------------------- 1. certified counterexamples
def certificates():
    out = {}
    # CE1: Cauchy kernel, one patch of width 0.1, R = 500; constant 5 versus alternating 0, 10.
    lo_f, hi_f = F.smallpatch_bounds(F.k_cauchy, [0.0], 0.1, 500.0, [0.0, 10.0])
    lo_c, hi_c = F.smallpatch_bounds(F.k_cauchy, [0.0], 0.1, 500.0, [5.0])
    ys, ws, gs = F.grid_patch(0.1, 50)
    num_f = F.periodic_rate([F.ide_matrix(F.k_cauchy, ys, ws, gs, c, 500.0) for c in (0.0, 10.0)])
    num_c = F.periodic_rate([F.ide_matrix(F.k_cauchy, ys, ws, gs, 5.0, 500.0)])
    ok1 = hi_c < 0.0 < lo_f
    out["CE1"] = dict(const_upper=hi_c, const_lower=lo_c, fluct_lower=lo_f, fluct_upper=hi_f,
                      num_const=num_c, num_fluct=num_f, certified=ok1)
    print(f"CERT CE1 kernel=cauchy h=0.1 R=500 const_upper={hi_c:.6f} fluct_lower={lo_f:.6f} "
          f"num_const={num_c:.6f} num_fluct={num_f:.6f} verdict={'RESCUE_CERTIFIED' if ok1 else 'NOT_CERTIFIED'}")
    # CE2: Laplace kernel, patches at 0 and 2 of width 0.01, R = 350; constant 1 versus alternating 0, 2.
    lo_f, hi_f = F.smallpatch_bounds(F.k_laplace, [0.0, 2.0], 0.01, 350.0, [0.0, 2.0])
    lo_c, hi_c = F.smallpatch_bounds(F.k_laplace, [0.0, 2.0], 0.01, 350.0, [1.0])
    ys, ws, gs = F.grid_union([F.grid_patch(0.01, 10, 0.0), F.grid_patch(0.01, 10, 2.0)])
    num_f = F.periodic_rate([F.ide_matrix(F.k_laplace, ys, ws, gs, c, 350.0) for c in (0.0, 2.0)])
    num_c = F.periodic_rate([F.ide_matrix(F.k_laplace, ys, ws, gs, 1.0, 350.0)])
    ok2 = hi_c < 0.0 < lo_f
    out["CE2"] = dict(const_upper=hi_c, const_lower=lo_c, fluct_lower=lo_f, fluct_upper=hi_f,
                      num_const=num_c, num_fluct=num_f, certified=ok2)
    print(f"CERT CE2 kernel=laplace patches=0,2 h=0.01 R=350 const_upper={hi_c:.6f} fluct_lower={lo_f:.6f} "
          f"num_const={num_c:.6f} num_fluct={num_f:.6f} verdict={'RESCUE_CERTIFIED' if ok2 else 'NOT_CERTIFIED'}",
          flush=True)
    return out


# ----------------------------------------------------------------------------- 2. diffusion sweep (Theorem A, E)
def rd_sweep():
    D = 1.0
    xs, h = F.rd_grid(8.0, 320)
    rows = []
    worst = -math.inf
    viol = 0
    exact_max_err = 0.0
    kappa = 2.0  # r = 1 - x^2, s = 1, D = 1
    for hab in ("patch", "twopatch", "gaussq", "asym"):
        r = F.rd_habitat(hab, xs)
        l0 = F.rd_lambda0(xs, h, D, r)
        for cbar in (0.0, 0.5, 1.0):
            lc = F.rd_const_rate(F.rd_operator(xs, h, D, cbar, r))
            liou_err = lc - (l0 - cbar * cbar / (4.0 * D))
            for amp in (0.5, 1.0, 2.0):
                for tau in (0.1, 0.5, 2.0):
                    for pat in ("sq", "skew"):
                        if pat == "sq":
                            cs, taus = (cbar - amp, cbar + amp), (tau, tau)
                        else:
                            cs, taus = (cbar - amp, cbar + 2.0 * amp), (2.0 * tau, tau)
                        ops = [F.rd_operator(xs, h, D, c, r) for c in cs]
                        lf = F.rd_periodic_rate(ops, taus)
                        d = lf - lc
                        worst = max(worst, d)
                        v = d > 5e-4  # finite-difference scheme; see PLAN-FLUCTCHECK section 'What the job does'
                        viol += int(v)
                        row = dict(hab=hab, cbar=cbar, amp=amp, tau=tau, pat=pat, lam_const=lc, lam_fluct=lf,
                                   diff=d, liouville_err=liou_err, violation=v)
                        if hab == "gaussq":
                            ms = F.lag_ms_square(kappa, cs[0], taus[0], cs[1], taus[1])
                            pred_d = -(ms - cbar * cbar / kappa ** 2)   # s = 1
                            err = d - pred_d
                            exact_max_err = max(exact_max_err, abs(err))
                            row.update(pred_diff=pred_d, exact_err=err)
                            print(f"EXACT rd cbar={cbar} amp={amp} tau={tau} pat={pat} num_diff={d:.6f} "
                                  f"pred_diff={pred_d:.6f} err={err:.2e}")
                        rows.append(row)
                        print(f"RDCASE hab={hab} cbar={cbar} amp={amp} tau={tau} pat={pat} const={lc:.6f} "
                              f"fluct={lf:.6f} diff={d:.6f}{' VIOLATION' if v else ''}", flush=True)
    print(f"SUMMARY rd cases={len(rows)} violations={viol} worst_diff={worst:.3e} exact_max_err={exact_max_err:.3e}")
    return dict(rows=rows, violations=viol, worst=worst, exact_max_err=exact_max_err)


# ----------------------------------------------------------------------------- 3. exact IDE Gaussian formulas (E)
def ide_exact():
    sig, w = 1.0, 2.0
    V, th = F.ide_gg_params(sig, w)
    ys, ws, gs = F.grid_gausshab(w, 600, 20.0)
    cache = {}

    def mat(c):
        if c not in cache:
            cache[c] = F.ide_matrix(F.k_gauss, ys, ws, gs, c)
        return cache[c]

    rows = []
    ok = True
    for cbar in (0.0, 0.5, 1.0):
        num = F.log_spectral_radius(mat(cbar))
        pred = F.ide_gg_rate(1.0, sig, w, F.ide_gg_mu2_periodic(th, [cbar]))
        good = abs(num - pred) < 1e-4
        ok &= good
        rows.append(dict(kind="const", cbar=cbar, num=num, pred=pred, ok=good))
        print(f"EXACT ide const cbar={cbar} num={num:.7f} pred={pred:.7f} ok={good}")
    for cbar in (0.5, 1.0):
        for A in (0.5, 1.0):
            cs = [cbar - A, cbar + A]
            num = F.periodic_rate([mat(c) for c in cs])
            pred = F.ide_gg_rate(1.0, sig, w, F.ide_gg_mu2_periodic(th, cs))
            good = abs(num - pred) < 1e-4
            ok &= good
            rows.append(dict(kind="pair", cbar=cbar, A=A, num=num, pred=pred, ok=good))
            print(f"EXACT ide pair cbar={cbar} A={A} num={num:.7f} pred={pred:.7f} ok={good}")
    rng = np.random.default_rng(20270101)
    T, burn = 20000, 200
    cbar = 0.5
    for s in (0.5, 1.0):
        idx = rng.integers(0, 2, size=T + burn)
        est, se = F.random_rate([mat(cbar - s), mat(cbar + s)], idx, burn=burn)
        pred = F.ide_gg_rate(1.0, sig, w, F.ide_gg_mu2_iid(th, cbar, s * s))
        good = abs(est - pred) < 3.0 * se + 1e-3
        ok &= good
        rows.append(dict(kind="iid", cbar=cbar, s=s, num=est, se=se, pred=pred, ok=good))
        print(f"EXACT ide iid cbar={cbar} s={s} num={est:.6f} se={se:.2e} pred={pred:.6f} ok={good}")
    for J in (0.5, 1.0):
        idx = F.jitter_indices(T + burn, rng)
        est, se = F.random_rate([mat(cbar - 2 * J), mat(cbar), mat(cbar + 2 * J)], idx, burn=burn)
        pred = F.ide_gg_rate(1.0, sig, w, F.ide_gg_mu2_jitter(th, cbar, J * J))
        good = abs(est - pred) < 3.0 * se + 1e-3
        ok &= good
        rows.append(dict(kind="jitter", cbar=cbar, J=J, num=est, se=se, pred=pred, ok=good))
        print(f"EXACT ide jitter cbar={cbar} J={J} num={est:.6f} se={se:.2e} pred={pred:.6f} ok={good}", flush=True)
    print(f"SUMMARY ide_exact ok={ok} V*={V:.6f} theta={th:.6f}")
    return dict(rows=rows, ok=ok)


# ----------------------------------------------------------------------------- 4. IDE sweep (B, C, D)
HABITATS = [
    {"kind": "patch", "w": 0.5}, {"kind": "patch", "w": 1.0}, {"kind": "patch", "w": 2.0}, {"kind": "patch", "w": 4.0},
    {"kind": "tent", "w": 1.0}, {"kind": "tent", "w": 2.0},
    {"kind": "gauss", "w": 0.5}, {"kind": "gauss", "w": 1.0}, {"kind": "gauss", "w": 2.0},
    {"kind": "twopatch", "h": 0.5, "d": 2.0}, {"kind": "twopatch", "h": 0.2, "d": 2.0},
    {"kind": "twopatch", "h": 0.5, "d": 3.0},
]
CBARS = (0.5, 1.0, 2.0, 3.0)
AMPS = (0.5, 1.0, 2.0)
JITS = (0.5, 1.0)
N_BASE = 160
T_JIT, BURN = 3000, 200


def hab_name(spec):
    return spec["kind"] + "-" + "-".join(f"{k}{v}" for k, v in spec.items() if k != "kind")


def klass(kname, spec):
    lck = F.KERNELS[kname][1]
    lch = spec["kind"] != "twopatch"
    if kname == "uniform":
        return "C_UNIFORM" if lch else "OPEN_LCK_2P"
    if lck and lch:
        return "C"
    if kname == "gauss":
        return "B_2P"
    if lck:
        return "OPEN_LCK_2P"
    return "FAT"


def eval_case(kname, spec, cbar, typ, par, n, seed):
    kern = F.KERNELS[kname][0]
    # Only the region where g is non-negligible matters (n_{t+1} = A (g n_t)); gauss habitats use +-6w.
    ys, ws, gs, _ = F.make_habitat(spec, n, room=0.0)
    cache = {}

    def mat(c):
        if c not in cache:
            cache[c] = F.ide_matrix(kern, ys, ws, gs, c)
        return cache[c]

    zt = 1e-9 if kname == "uniform" else None
    lc = F.periodic_rate([mat(cbar)], zero_tol=zt)
    if typ == "pair":
        lf, se = F.periodic_rate([mat(cbar - par), mat(cbar + par)], zero_tol=zt), 0.0
    elif typ == "triple":
        lf, se = F.periodic_rate([mat(cbar - par), mat(cbar - par), mat(cbar + 2.0 * par)], zero_tol=zt), 0.0
    else:
        rng = np.random.default_rng(seed)
        idx = F.jitter_indices(T_JIT + BURN, rng)
        lf, se = F.random_rate([mat(cbar - 2.0 * par), mat(cbar), mat(cbar + 2.0 * par)], idx, burn=BURN)
    d = diff_rates(lf, lc)
    tol = (3.0 * se + 2e-3) if typ == "jitter" else (2e-3 + 1e-4 * (abs(lc) if math.isfinite(lc) else 0.0))
    return lc, lf, se, d, tol


def ide_sweep(max_refine=400):
    rows = []
    cands = []
    seed = 1000
    for kname in F.KERNELS:
        for spec in HABITATS:
            kl = klass(kname, spec)
            for cbar in CBARS:
                for typ, pars in (("pair", AMPS), ("triple", AMPS), ("jitter", JITS)):
                    for par in pars:
                        seed += 1
                        lc, lf, se, d, tol = eval_case(kname, spec, cbar, typ, par, N_BASE, seed)
                        v = d > tol
                        row = dict(kernel=kname, hab=hab_name(spec), klass=kl, cbar=cbar, typ=typ, par=par,
                                   lam_const=fin(lc), lam_fluct=fin(lf), se=se, diff=fin(d), tol=tol, flag=v,
                                   seed=seed)
                        rows.append(row)
                        if v:
                            cands.append((kl, kname, spec, cbar, typ, par, seed, d, len(rows) - 1))
            print(f"IDESUM kernel={kname} hab={hab_name(spec)} class={kl} flagged="
                  f"{sum(1 for r in rows if r['kernel'] == kname and r['hab'] == hab_name(spec) and r['flag'])} "
                  f"t={time.time() - T0:.0f}s", flush=True)
    # refinement: theorem classes first, then at most 30 per (class, kernel) for the others
    order = {"C": 0, "B_2P": 1, "C_UNIFORM": 2, "OPEN_LCK_2P": 3, "FAT": 4}
    cands.sort(key=lambda t: order[t[0]])
    per = {}
    refined = 0
    for kl, kname, spec, cbar, typ, par, seed, d1, ri in cands:
        key = (kl, kname)
        if kl not in ("C", "B_2P", "C_UNIFORM") and per.get(key, 0) >= 30:
            continue
        if refined >= max_refine:
            break
        per[key] = per.get(key, 0) + 1
        refined += 1
        ds = [d1]
        persistent = True
        for mult in (2, 4):
            _, _, _, dm, tolm = eval_case(kname, spec, cbar, typ, par, N_BASE * mult, seed)
            ds.append(dm)
            if not dm > tolm:
                persistent = False
        if persistent and math.isfinite(ds[0]) and math.isfinite(ds[2]) and ds[2] < 0.5 * ds[0]:
            persistent = False
        rows[ri]["refined"] = [fin(x) for x in ds]
        rows[ri]["persistent"] = persistent
        print(f"CAND class={kl} kernel={kname} hab={hab_name(spec)} cbar={cbar} typ={typ} par={par} "
              f"diffs={[round(x, 6) if math.isfinite(x) else str(x) for x in ds]} persistent={persistent}",
              flush=True)
    classes = {}
    for r in rows:
        c = classes.setdefault(r["klass"], dict(cases=0, flagged=0, refined=0, persistent=0, best=None))
        c["cases"] += 1
        c["flagged"] += int(r["flag"])
        if "persistent" in r:
            c["refined"] += 1
            c["persistent"] += int(r["persistent"])
            if r["persistent"]:
                dv = r["refined"][-1]
                dvn = math.inf if dv == "inf" else float(dv)
                if c["best"] is None or dvn > c["best"][0]:
                    c["best"] = (dvn, r["kernel"], r["hab"], r["cbar"], r["typ"], r["par"])
    for k, c in sorted(classes.items()):
        print(f"CLASS {k} cases={c['cases']} flagged={c['flagged']} refined={c['refined']} "
              f"persistent={c['persistent']} best={c['best']}")
    # fat-tailed help on habitats that are not tiny (patch w >= 1, tent, gauss)
    big = [r for r in rows if r["klass"] == "FAT" and r.get("persistent")
           and not (r["hab"].startswith("patch-w0.5"))]
    lap2p = [r for r in rows if r["kernel"] == "laplace" and r["klass"] == "OPEN_LCK_2P" and r.get("persistent")]
    return dict(rows=rows, classes=classes, fat_big_help=len(big), laplace_2p_help=len(lap2p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tests_ok = run_tests()
    res = {"tests_ok": tests_ok}
    res["cert"] = certificates()
    res["rd"] = rd_sweep()
    res["ide_exact"] = ide_exact()
    res["ide"] = ide_sweep()
    cls = res["ide"]["classes"]

    def pers(k):
        return cls.get(k, {}).get("persistent", 0)

    verdict = dict(
        tests="OK" if tests_ok else "FAILED",
        ce1="RESCUE" if res["cert"]["CE1"]["certified"] else "NO",
        ce2="RESCUE" if res["cert"]["CE2"]["certified"] else "NO",
        thmA_viol=res["rd"]["violations"],
        thmB_viol=sum(1 for r in res["ide"]["rows"] if r["kernel"] == "gauss" and r.get("persistent")),
        thmC_viol=pers("C"),
        uniform_viol=pers("C_UNIFORM"),
        exact_rd="PASS" if res["rd"]["exact_max_err"] < 1e-3 else "FAIL",
        exact_ide="PASS" if res["ide_exact"]["ok"] else "FAIL",
        fat_help=pers("FAT"),
        fat_big_help=res["ide"]["fat_big_help"],
        open_lck_2p_help=pers("OPEN_LCK_2P"),
        laplace_2p_help=res["ide"]["laplace_2p_help"],
    )
    res["verdict"] = verdict
    res["minutes"] = (time.time() - T0) / 60.0

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (bool, np.bool_)):
            return bool(o)
        if isinstance(o, (float, np.floating)):
            o = float(o)
            return fin(o) if math.isinf(o) else (None if math.isnan(o) else o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o

    with open(os.path.join(args.out_dir, "results-fluct.json"), "w") as f:
        json.dump(clean(res), f, indent=1)
    print("VERDICT " + " ".join(f"{k}={v}" for k, v in verdict.items()) + f" minutes={res['minutes']:.1f}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
