"""Surrogate Jacobians and slow-mode analysis.

For each converged condition: true Dn(U*) (FD, frozen nodes), surrogate Jacobians
Dn^(U) by autograd at U* and at the surrogate fixed point U^, spectral radius of
the surrogate iteration map I - 0.5 B(n^)^{-1}(A + q^2 Dn^) at U^, relative
Jacobian error, and the fraction of the warm-start error lying in slow modes of
the conventional map DT(0.5) (|lambda| > 0.7).
"""
import pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import solver as S  # noqa: E402
import common as C  # noqa: E402
from theory_check import dense_A  # noqa: E402

SURR = ["mlp", "fno", "unet", "deeponet"]
_sur = {}


def surrogate_jac(sur, U, F0):
    import torch
    X = torch.as_tensor(sur.channels(U, F0), dtype=torch.float32)
    st = sur.stats
    model = sur.model

    def f(u_int):
        x = X.clone()
        x[0, 0, 1:-1] = (u_int - float(st["u_mean"])) / float(st["u_std"])
        y = model(x)[0, 0, :]
        nt = y * float(st["n_std"]) + float(st["n_mean"])
        return (torch.expm1(nt) * float(st["n_scale"]))[1:-1]
    u_int = torch.as_tensor(U[1:-1], dtype=torch.float32)
    Jm = torch.autograd.functional.jacobian(f, u_int).double().numpy()
    return Jm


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
    U, J = rec["u"], dev.J
    n_star, nodes = S.density(dev, U, V_L, Ef, return_nodes=True)
    h = 1e-5
    Dn = np.empty((J - 1, J - 1))
    for j in range(1, J):
        e = np.zeros(J + 1); e[j] = h
        Dn[:, j - 1] = (S.density_fixed_nodes(dev, U + e, V_L, Ef, nodes)
                        - S.density_fixed_nodes(dev, U - e, V_L, Ef, nodes))[1:J] / (2 * h)
    A = dense_A(dev)
    beta = S.Q**2 / S.KT
    Bst = A - beta * np.diag(n_star[1:J])
    DT = np.eye(J - 1) - 0.5 * np.linalg.solve(Bst, A + S.Q**2 * Dn)
    lam, V = np.linalg.eig(DT)
    slow = np.abs(lam) > 0.7
    Vinv = np.linalg.inv(V)

    def slow_frac(e):
        c = Vinv @ e
        return float(np.linalg.norm(V[:, slow] @ c[slow]) / max(np.linalg.norm(e), 1e-300))
    out = dict(Ef=Ef, ub=rec["ub"], key=C.key(rec), n_slow=int(slow.sum()),
               slow_u0=slow_frac((rec["u0"] - U)[1:J]))
    for s in SURR:
        sur = _sur[s]
        Dh_star = surrogate_jac(sur, U, rec["F0"])
        o = dict(jac_err_star=np.linalg.norm(Dh_star - Dn, 2) / np.linalg.norm(Dn, 2))
        r = surr_recs.get(s)
        if r is not None:
            Uh = r["u"]
            nh = sur(Uh, rec["F0"])
            Dh = surrogate_jac(sur, Uh, rec["F0"])
            Bh = A - beta * np.diag(nh[1:J])
            DTh = np.eye(J - 1) - 0.5 * np.linalg.solve(Bh, A + S.Q**2 * Dh)
            o["specrad_sur"] = float(np.max(np.abs(np.linalg.eigvals(DTh))))
            o["slow_err"] = slow_frac((Uh - U)[1:J])
            o["iters"] = r["iterations"]
        out[s] = o
    return out


def main():
    conv = [r for r in C.load("conventional") if r.get("converged")]
    surr = {s: {C.key(r): r for r in C.load(s) if r.get("converged")} for s in SURR}
    jobs = [(r, {s: surr[s].get(C.key(r)) for s in SURR}) for r in conv]
    t = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        res = p.map(one, jobs, chunksize=1)
    pickle.dump(res, open(C.RES / "jacobian_check.pkl", "wb"))
    print("done", len(res), f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
