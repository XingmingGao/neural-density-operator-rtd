"""Closed-loop benchmark in Python: conventional and pure-surrogate sequential bias scans.

Reproduces the MATLAB protocol (dlmd.m): for each E_f, biases 0..0.35 V; the first
bias starts from u=0, each later bias from the previous final iterate plus the
incremental linear-bias potential.  Pure surrogates use up to 20001 updates;
a nonfinite state stops the scan for that E_f (as in the MATLAB records).
Usage: python benchmark.py --method conventional|mlp|fno|unet|deeponet [--reverse]
--reverse scans 0.35 -> 0 V starting from the forward solution at 0.35 V.
"""
import argparse, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import solver as S  # noqa: E402

EFS = [0.023953, 0.067097, 0.098348, 0.123456]
UB = np.round(np.arange(0, 0.351, 0.01), 2)
OUT = HERE.parent / "results" / "benchmark"


def run_ef(args):
    method, Ef, reverse, tol, ckpt, bcxs = args
    import torch
    torch.set_num_threads(1)
    dev = S.Device(bcxs=bcxs)
    F0 = S.contact_density(dev, Ef)
    NX = dev.doping(F0)
    sur = None
    if method != "conventional":
        import predictors as P
        sur = P.Surrogate(ckpt) if ckpt else P.Surrogate.from_name(method)
    order = list(range(len(UB)))[::-1] if reverse else list(range(len(UB)))
    recs = []
    u = None
    stopped = False
    for pos, i in enumerate(order):
        V_L = -UB[i] * S.Q
        if pos == 0:
            if reverse:
                # continuation downwards: start from the converged forward solution of the
                # same method at the highest bias (a linear-bias start does not converge)
                import common as C
                fwd = {C.key(r): r for r in C.load(method)}
                u = fwd[(round(Ef, 6), i)]["u"].copy()
            else:
                u = np.zeros(dev.J + 1)
        else:
            u = u + (dev.bias_increment(-0.01) if reverse else dev.bias_increment())
        if stopped:
            recs.append(dict(Ef=Ef, ub=UB[i], idx=i, computed=False, converged=False))
            continue
        u0 = u.copy()
        t = time.time()
        if sur is None:
            r = S.gummel(dev, u0, V_L, Ef, NX, tol=tol, max_updates=2001, keep_history=True)
        else:
            r = S.gummel(dev, u0, V_L, Ef, NX, tol=tol, max_updates=20001, keep_history=True,
                         density_fn=lambda v: sur(v, F0))
        t_loop = time.time() - t
        finite = bool(np.all(np.isfinite(r.u)))
        Jc = S.current_density(dev, r.u, V_L, Ef) if finite else np.nan
        rec = dict(Ef=Ef, ub=UB[i], idx=i, computed=True, converged=r.converged, finite=finite,
                   iterations=r.iterations, calls=r.density_calls, t_loop=t_loop,
                   u0=u0, u=r.u, n_last=r.n_history[-1] if r.n_history else None,
                   residuals=np.array(r.residuals), J=Jc, F0=F0)
        if len(r.u_history) <= 400:
            rec["u_hist"] = np.array(r.u_history)
        recs.append(rec)
        if not finite:
            stopped = True
        u = r.u if finite else u
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--bcxs", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with Pool(4) as p:
        res = p.map(run_ef, [(a.method, Ef, a.reverse, a.tol, a.ckpt, a.bcxs) for Ef in EFS])
    recs = [r for rr in res for r in rr]
    tag = f"{a.method}{'_reverse' if a.reverse else ''}{'_dx%d' % a.bcxs if a.bcxs != 1 else ''}"
    pickle.dump(recs, open(OUT / f"{tag}.pkl", "wb"))
    conv = sum(r.get("converged", False) for r in recs)
    print(tag, "converged", conv, "/", len(recs), f"wall {time.time()-t:.1f}s")


if __name__ == "__main__":
    main()
