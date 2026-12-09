"""Jacobian-based checks of the error analysis at the 143 converged conditions.

For each condition: finite-difference density Jacobian Dn(U*) (frozen quadrature
nodes, central differences), contraction factors gamma(alpha)=||I-alpha B*^{-1} J*||,
spectral radii, amplification q^2||J*^{-1}||, and, for each pure surrogate fixed
point U^, the exact-identity prediction  U^-U* ~ J*^{-1}( r(n^(U^);U^) - q^2 (n^-n)(U^) ),
the Corollary-5 bound, and the density error at the surrogate fixed point.
"""
import pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import solver as S  # noqa: E402
import common as C  # noqa: E402

SURR = ["mlp", "fno", "unet", "deeponet"]
_sur = {}


def dense_A(dev):
    d, lo, up = dev.A
    return np.diag(d) + np.diag(lo, -1) + np.diag(up, 1)


def one(job):
    rec, surr_recs = job
    import torch
    torch.set_num_threads(1)
    import predictors as P
    for s in SURR:
        if s not in _sur:
            _sur[s] = P.Surrogate.from_name(s)
    dev = S.Device()
    Ef, V_L = rec["Ef"], -rec["ub"] * S.Q
    NX = dev.doping(rec["F0"])
    U = rec["u"]
    J = dev.J
    n_star, nodes = S.density(dev, U, V_L, Ef, return_nodes=True)
    h = 1e-5
    Dn = np.empty((J - 1, J - 1))
    for j in range(1, J):
        e = np.zeros(J + 1); e[j] = h
        npl = S.density_fixed_nodes(dev, U + e, V_L, Ef, nodes)
        nmi = S.density_fixed_nodes(dev, U - e, V_L, Ef, nodes)
        Dn[:, j - 1] = (npl - nmi)[1:J] / (2 * h)
    A = dense_A(dev)
    beta = S.Q**2 / S.KT
    Jst = A + S.Q**2 * Dn
    Bst = A - beta * np.diag(n_star[1:J])
    BinvJ = np.linalg.solve(Bst, Jst)
    I = np.eye(J - 1)
    out = dict(Ef=Ef, ub=rec["ub"], key=C.key(rec))
    for a in (0.5, 1.0):
        DT = I - a * BinvJ
        out[f"gamma2_{a}"] = np.linalg.norm(DT, 2)
        out[f"gammaInf_{a}"] = np.linalg.norm(DT, np.inf)
        out[f"specrad_{a}"] = np.max(np.abs(np.linalg.eigvals(DT)))
    Ebar = np.linalg.solve(Bst, Jst - Bst)
    out["eta2"] = np.linalg.norm(Ebar, 2); out["etaInf"] = np.linalg.norm(Ebar, np.inf)
    Jinv = np.linalg.inv(Jst)
    out["kappa2"] = S.Q**2 * np.linalg.norm(Jinv, 2)
    out["kappaInf"] = S.Q**2 * np.linalg.norm(Jinv, np.inf)
    out["condJ"] = np.linalg.cond(Jst)
    # MB-approx check: how far is the diagonal approximation from the true response
    out["mb_rel"] = np.linalg.norm(Dn - (-np.diag(n_star[1:J]) / S.KT), 2) / np.linalg.norm(Dn, 2)
    for s in SURR:
        r = surr_recs.get(s)
        if r is None:
            continue
        Uh = r["u"]
        nh = _sur[s](Uh, rec["F0"])
        nt = S.density(dev, Uh, V_L, Ef)
        d_h, r_h, _ = S.newton_direction(dev, Uh, nh, NX)
        d_t, _, _ = S.newton_direction(dev, Uh, nt, NX)
        eta = (nh - nt)[1:J]
        dU = (Uh - U)[1:J]
        pred = Jinv @ (r_h - S.Q**2 * eta)
        delta = -0.5 * (d_h - d_t)          # P_0.5(U^,n^) - P_0.5(U^,n)
        rtil = 0.5 * d_h                     # U^ - T~(U^) with alpha=0.5
        o = {}
        for p, nm in ((2, "2"), (np.inf, "Inf")):
            o[f"err{nm}"] = np.linalg.norm(dU, p)
            o[f"pred{nm}"] = np.linalg.norm(pred, p)
            o[f"predgap{nm}"] = np.linalg.norm(pred - dU, p) / max(np.linalg.norm(dU, p), 1e-300)
            g = out[f"gamma{nm}_0.5"]
            o[f"cor5{nm}"] = (np.linalg.norm(rtil, p) + np.linalg.norm(delta, p)) / (1 - g) if g < 1 else np.inf
            o[f"firstorder{nm}"] = np.linalg.norm(Jinv @ r_h, p) + S.Q**2 * np.linalg.norm(Jinv, p) * np.linalg.norm(eta, p)
            o[f"delta{nm}"] = np.linalg.norm(delta, p)
        o["eta_rel"] = np.linalg.norm(nh - nt) / np.linalg.norm(nt)
        o["u_rel"] = C.rel(Uh, U)
        o["neg_pred"] = float(np.min(_sur[s].raw_inverse_unclamped(Uh, rec["F0"])))
        out[s] = o
    return out


def main():
    conv = [r for r in C.load("conventional") if r.get("converged")]
    surr = {s: {C.key(r): r for r in C.load(s) if r.get("converged")} for s in SURR}
    jobs = [(r, {s: surr[s].get(C.key(r)) for s in SURR}) for r in conv]
    t = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        res = p.map(one, jobs, chunksize=1)
    pickle.dump(res, open(C.RES / "theory_check.pkl", "wb"))
    print("done", len(res), f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
