"""Per-point solver phases. No file access, solver initialization or training."""
from time import perf_counter

import numpy as np

TAUS = {f"warm_1e-{j}": 10.0**-j for j in (2, 3, 4)}
ORIGINAL = ("baseline", "poly", "rank_fno")
A = (*ORIGINAL, *TAUS)
B = tuple(f"fixed_{k}" for k in range(4))
NA = float("nan")


def loop(M, case, start, neural, tol):
    t = perf_counter()
    u, h, steps = start.copy(), [], 0
    status = "budget"
    for _ in range(M.LIMIT):
        d, residual = case.direction(u, case.density(u, neural))
        if not np.isfinite(residual):
            status = "nonfinite"
            break
        if residual < tol:
            status = "converged"
            break
        u, h = M.proposal(u, d, "aa_aitken", h)
        steps += 1
    return u, status, residual, steps, perf_counter() - t


def record(method):
    return dict(method=method, status="no_start", output_ok=False, strict=False,
                tau=TAUS.get(method, 1e-6 if method in B else NA),
                K=B.index(method) if method in B else -1,
                fno_inputs=0, fno_steps=0, tmm_loop=0, tmm_steps=0,
                seconds=0., fno_seconds=0., correction_seconds=0.,
                fallback=False, fno_r=NA, loop_r=NA, rank_replay_inputs=0)


def original(R, args, start, mem, method):
    M = R.M
    previous = list(mem)
    u, rr = R.run_one(*args, start, mem, method, M.LIMIT)
    dev, sur, ef, f0, nx, i = args
    # Untimed replay of initial selection, never included in solver counters.
    c = M.Case(dev, sur, ef, f0, nx, i / 100)
    switch = R.initial(c, start, previous, method == "rank_fno") if method != "baseline" else start.copy()
    ok = bool(rr["ok"])
    finite = np.isfinite(rr["residual"])
    row = record(method)
    row.update(status="converged" if ok else ("budget" if finite else "nonfinite"),
               output_ok=ok, strict=ok, loop_r=rr["residual"], seconds=rr["seconds"],
               tmm_loop=rr["tmm"], tmm_steps=rr["tmm"]-int(ok or not finite)-int(rr["fallback"]),
               fno_inputs=rr["fno_inputs"], fallback=rr["fallback"], rank_replay_inputs=c.nn)
    return u, switch, row


def warm(M, make, start, method):
    row, c = record(method), make()
    sw, status, r, steps, fs = loop(M, c, start, True, TAUS[method])
    row.update(fno_r=r, fno_inputs=c.nn, fno_steps=steps, fno_seconds=fs, seconds=fs)
    if status != "converged":
        row["status"] = "fno_" + status
        return sw, None, row
    u, status, rt, nsteps, ts = loop(M, c, sw, False, M.TOL)
    row.update(status=status, output_ok=status=="converged", strict=status=="converged",
               loop_r=rt, tmm_steps=nsteps, tmm_loop=c.tmm, correction_seconds=ts, seconds=fs+ts)
    return u, sw, row


def fixed_family(M, make, start):
    c = make()
    pure, status, r, steps, fs = loop(M, c, start, True, M.TOL)
    for k, method in enumerate(B):
        row = record(method)
        row.update(fno_r=r, fno_inputs=c.nn, fno_steps=steps, fno_seconds=fs, seconds=fs)
        if status != "converged":
            row["status"] = "fno_" + status
            yield pure.copy(), None, row
            continue
        # No carry of mixed history from FNO or from another K. No early stop.
        cc = make()
        u, h = pure.copy(), []
        t = perf_counter()
        for _ in range(k):
            d, rt = cc.direction(u, cc.density(u, False))
            if not np.isfinite(rt):
                break
            u, h = M.proposal(u, d, "aa_aitken", h)
            row["tmm_steps"] += 1
            if not np.isfinite(u).all():
                break
        ts = perf_counter()-t if k else 0.
        ok = row["tmm_steps"] == k and np.isfinite(u).all()
        row.update(status="budget_output" if ok else "correction_nonfinite",
                   output_ok=bool(ok), correction_seconds=ts, seconds=fs+ts, tmm_loop=cc.tmm)
        yield u, pure, row


def certificate(M, c, u):
    t = perf_counter()
    n = c.density(u, False)
    d, r, _ = M.S.newton_direction(c.dev, u, n, c.nx)
    step = float(.5*np.max(np.abs(d))/M.S.Q)
    algebraic = float(np.linalg.norm(r, np.inf))
    return n, step, algebraic, perf_counter()-t


def slow_projector(S, dev, ref):
    # jacobian_check.one: central differences on nodes frozen at this very U*.
    U, ef, vl = ref["u"], ref["Ef"], -ref["ub"]*S.Q
    n, nodes = S.density(dev, U, vl, ef, return_nodes=True)
    h = 1e-5
    dn = np.empty((len(U)-2, len(U)-2))
    for j in range(1, len(U)-1):
        e = np.zeros_like(U)
        e[j] = h
        plus = S.density_fixed_nodes(dev, U+e, vl, ef, nodes)
        minus = S.density_fixed_nodes(dev, U-e, vl, ef, nodes)
        dn[:, j-1] = (plus-minus)[1:-1]/(2*h)
    d, lo, up = dev.A
    a = np.diag(d)+np.diag(lo,-1)+np.diag(up,1)
    jac = a+S.Q**2*dn
    b = a-S.Q**2/S.KT*np.diag(n[1:-1])
    lam, v = np.linalg.eig(np.eye(len(d))-.5*np.linalg.solve(b, jac))
    slow = abs(lam) > .7
    return v[:,slow] @ np.linalg.inv(v)[slow,:], int(slow.sum())


def project(p, e):
    size = np.linalg.norm(e)
    return float(np.linalg.norm(p @ e)/size) if size > 0 else NA
