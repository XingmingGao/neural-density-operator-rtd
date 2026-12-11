"""Additional baselines and hybrid iterations, run as sequential bias scans.

Cost model (validated on the paper's MATLAB timings, Table 6):
    t_loop ~= 63.9 ms * (#TMM density calls) + 1.92 ms * (#NN calls).

Strategies
  conv_a05       : paper's conventional iteration (alpha=1 then 0.5)
  conv_a1        : undamped Newton-MB iteration (alpha=1)
  aa{m}          : Anderson acceleration (memory m) of G(U)=P_0.5(U,n(U)), first step alpha=1
  ctrl10         : paper's fixed 10-step FNO warm start + conventional alpha=0.5
  fnofp_a05      : FNO run to its own fixed point (tol 1e-6), then conventional alpha=0.5
  fnofp_aa{m}    : FNO fixed point, then Anderson(m) conventional   (theory-guided)
All stop when the conventional step residual ||G(U)-U||_inf/q < 1e-6.
"""
import pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import solver as S  # noqa: E402
import common as C  # noqa: E402

EFS = [0.023953, 0.067097, 0.098348, 0.123456]
UB = np.round(np.arange(0, 0.351, 0.01), 2)
C_TMM, C_NN = 63.9e-3, 1.92e-3


def conv_iter(dev, u, V_L, Ef, NX, alpha_fn, tol, max_calls, calls0=0):
    calls = calls0
    k = 0
    while calls < max_calls:
        k += 1
        n = S.density(dev, u, V_L, Ef); calls += 1
        d, _, _ = S.newton_direction(dev, u, n, NX)
        a = alpha_fn(k)
        u_new = S.apply_update(u, d, a)
        res = S.step_residual(u_new, u)
        u = u_new
        if not np.isfinite(res):
            return u, False, calls
        if res < tol and (k > 1 or calls0 > 0):
            return u, True, calls
    return u, False, calls


def anderson(dev, u, V_L, Ef, NX, m, tol, max_calls, first_alpha=1.0, alpha=0.5, calls0=0, reg=1e-12):
    """Anderson (type II, Walker-Ni) on G(U)=P_alpha(U,n(U)); interior unknowns only."""
    calls = calls0
    X, Gs = [], []
    k = 0
    while calls < max_calls:
        k += 1
        n = S.density(dev, u, V_L, Ef); calls += 1
        d, _, _ = S.newton_direction(dev, u, n, NX)
        a = first_alpha if (k == 1 and calls0 == 0) else alpha
        g = S.apply_update(u, d, a)
        res = S.step_residual(g, u)
        if not np.isfinite(res):
            return u, False, calls
        if res < tol and (k > 1 or calls0 > 0):
            return g, True, calls
        if k == 1 and calls0 == 0:          # plain first step, as in the paper
            u = g
            continue
        X.append(u[1:-1].copy()); Gs.append(g[1:-1].copy())
        X, Gs = X[-(m + 1):], Gs[-(m + 1):]
        F = [gg - xx for gg, xx in zip(Gs, X)]
        if len(F) == 1:
            unew = g
        else:
            dF = np.stack([F[i + 1] - F[i] for i in range(len(F) - 1)], 1)
            dG = np.stack([Gs[i + 1] - Gs[i] for i in range(len(Gs) - 1)], 1)
            gam = np.linalg.lstsq(dF.T @ dF + reg * np.trace(dF.T @ dF) * np.eye(dF.shape[1]),
                                  dF.T @ F[-1], rcond=None)[0]
            ui = Gs[-1] - dG @ gam
            unew = u.copy(); unew[1:-1] = ui
            # safeguard: fall back to the plain step if Anderson produces a nonfinite state
            if not np.all(np.isfinite(unew)):
                unew = g; X, Gs = [], []
        u = unew
    return u, False, calls


def run_ef(args):
    strat, Ef, tol = args
    import torch
    torch.set_num_threads(1)
    import predictors as P
    sur = P.Surrogate.from_name("fno") if "fno" in strat or strat == "ctrl10" else None
    dev = S.Device()
    F0 = S.contact_density(dev, Ef)
    NX = dev.doping(F0)
    recs = []
    u = np.zeros(dev.J + 1)
    for i, ub in enumerate(UB):
        V_L = -ub * S.Q
        if i > 0:
            u = u + dev.bias_increment()
        u0 = u.copy()
        t = time.time()
        nn = 0
        if strat == "conv_a05":
            uf, ok, calls = conv_iter(dev, u0, V_L, Ef, NX, lambda k: 1.0 if k == 1 else 0.5, tol, 2001)
        elif strat == "conv_a1":
            uf, ok, calls = conv_iter(dev, u0, V_L, Ef, NX, lambda k: 1.0, tol, 2001)
        elif strat.startswith("aa"):
            uf, ok, calls = anderson(dev, u0, V_L, Ef, NX, int(strat[2:]), tol, 2001)
        elif strat == "ctrl10":
            v = u0
            for _ in range(10):
                d, _, _ = S.newton_direction(dev, v, sur(v, F0), NX); nn += 1
                v = S.apply_update(v, d, 0.5)
            uf, ok, calls = conv_iter(dev, v, V_L, Ef, NX, lambda k: 0.5, tol, 2001, calls0=0)
        elif strat.startswith("fnofp"):
            r = S.gummel(dev, u0, V_L, Ef, NX, tol=tol, max_updates=2001, density_fn=lambda v: sur(v, F0))
            nn = r.iterations
            v = r.u if np.all(np.isfinite(r.u)) else u0
            if strat == "fnofp_a05":
                uf, ok, calls = conv_iter(dev, v, V_L, Ef, NX, lambda k: 0.5, tol, 2001, calls0=0)
            elif strat == "fnofp_a1":
                uf, ok, calls = conv_iter(dev, v, V_L, Ef, NX, lambda k: 1.0, tol, 2001, calls0=0)
            else:
                m = int(strat.split("aa")[1])
                uf, ok, calls = anderson(dev, v, V_L, Ef, NX, m, tol, 2001, first_alpha=0.5)
        else:
            raise ValueError(strat)
        t_loop = time.time() - t
        recs.append(dict(Ef=Ef, ub=ub, idx=i, computed=True, converged=bool(ok and np.all(np.isfinite(uf))),
                         u=uf, n_last=S.density(dev, uf, V_L, Ef), calls=calls, nn=nn,
                         iterations=calls, t_loop=t_loop, t_model=C_TMM * calls + C_NN * nn,
                         J=S.current_density(dev, uf, V_L, Ef) if np.all(np.isfinite(uf)) else np.nan))
        if np.all(np.isfinite(uf)):
            u = uf
    return recs


def main():
    strat = sys.argv[1]
    t = time.time()
    with Pool(4) as p:
        res = p.map(run_ef, [(strat, Ef, 1e-6) for Ef in EFS])
    recs = [r for rr in res for r in rr]
    pickle.dump(recs, open(C.RES / "benchmark" / f"h_{strat}.pkl", "wb"))
    ok = sum(r["converged"] for r in recs)
    print(strat, "converged", ok, "mean calls", np.mean([r["calls"] for r in recs if r["converged"]]),
          "mean nn", np.mean([r["nn"] for r in recs if r["converged"]]), f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
