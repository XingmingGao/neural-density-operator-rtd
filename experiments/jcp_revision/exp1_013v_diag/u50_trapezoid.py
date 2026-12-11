"""One changed density call at U50, then the original adaptive AA(3)+Aitken."""
import argparse
import csv
import json
import time
from pathlib import Path

from diagnose import EF, M, S, TOL, dump, norm, np, records, save_rows, sha


HERE = Path(__file__).resolve().parent
OLD = HERE / "run01"
INPUT = OLD / "full/b13_adaptive_aa3.npz"
START, LIMIT = 50, 2001


def trapezoid(dev, u, vl, edges, sub):
    # Composite trapezoid in signed k, including both incidence directions.
    a, b = edges[:-1], edges[1:]
    grid = np.r_[(a[:, None] + (b-a)[:, None]*(np.arange(sub)/sub)).ravel(), b[-1]]
    w = np.diff(grid)/2
    weights = np.r_[0., w] + np.r_[w, 0.]
    total = np.zeros_like(u)
    for i in range(0, grid.size, 256):
        sl = slice(i, i+256)
        y = S._integrand(dev, grid[sl], dev.VR0+u, dev.VL0+u, vl, EF, dev.m1)
        total += (weights[sl] @ y).real
    n = total * dev.m1*S.K_B*S.T_K/(2*np.pi**2*S.H_BAR**2)
    assert np.all(np.isfinite(n)) and np.all(n >= 0) and np.all(np.diff(grid.real)>0)
    return n, grid


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    prior = json.loads((OLD/"protocol.json").read_text(encoding="utf-8"))
    assert sha(Path(S.__file__)) == prior["solver"] and sha(Path(M.__file__)) == prior["matrix"]
    dev = S.Device()
    nx = dev.doping(S.contact_density(dev, EF))
    states = np.load(INPUT)["iterates"]
    assert len(states)==LIMIT
    u0 = states[START].copy()
    vl = -.13*S.Q
    M.MEMORY = 3
    direction = lambda u,n: S.newton_direction(dev,u,n,nx)[0]
    adaptive = lambda u: direction(u,S.density(dev,u,vl,EF))
    residual = lambda d: norm(d)/(2*S.Q)
    smoke = []
    for i in (11,12):
        v=records("TMM")[i]["u0"]
        _, nodes=S.density(dev,v,-i/100*S.Q,EF,return_nodes=True)
        n, grid=trapezoid(dev,v,-i/100*S.Q,np.unique(np.r_[nodes[0],nodes[1]]),8)
        y=S.apply_update(v,direction(v,n),1.)
        assert np.isfinite(y).all() and np.array_equal(y[[0,-1]],v[[0,-1]])
        smoke.append(dict(bias=i/100,k_nodes=len(grid),finite=True))
    history=[(states[k][1:-1],-adaptive(states[k])) for k in range(START-4,START)]
    np.testing.assert_array_equal(M.proposal(u0,adaptive(u0),"aa_aitken",history)[0],states[START+1])
    dump(out/"smoke.json",dict(controls=smoke,exact_archived_U51=True))

    # The partition is determined at U50, not tuned for a small adaptive endpoint residual.
    # Accept it by agreement of the full correction vector under two consecutive doublings.
    _, nodes = S.density(dev,u0,vl,EF,return_nodes=True)
    edges = np.unique(np.r_[nodes[0],nodes[1]])
    levels = []
    prev = None
    streak = 0
    for sub in (8,16,32,64,128,256,512,1024):
        n,grid=trapezoid(dev,u0,vl,edges,sub)
        correction=direction(u0,n)
        change=None if prev is None else residual(correction-prev)
        streak=streak+1 if change is not None and change<.05*TOL else 0
        levels.append(dict(sub=sub,nodes=len(grid),R_trap_V=residual(correction),change_V=change))
        prev=correction
        if streak>=2:break
    save_rows(out/"mesh.csv",levels)
    assert streak>=2, "Trapezoidal correction not resolved: no full run."
    np.savez_compressed(out/"intervention.npz",u50=u0,grid=grid,n=n,d=correction)
    dump(out/"protocol.json",dict(source_hash=sha(INPUT),solver=prior["solver"],matrix=prior["matrix"],
         script=sha(Path(__file__)),start=START,limit=LIMIT,tol=TOL,
         note="k=50..2000 inclusive, then independent original adaptive certification; the trapezoid step does not enter the subsequent mixer history"))
    final=[]
    for arm in ("unchanged","reset_only","reset_trap"):
        t=time.perf_counter();u=u0.copy()
        hist=list(history) if arm=="unchanged" else []
        trace=[]; xs=[]; n_adapt=0
        for k in range(START,LIMIT):
            trap=(k==START and arm=="reset_trap")
            d=correction if trap else adaptive(u)
            n_adapt+=int(not trap)
            r=residual(d)
            assert np.isfinite(r)
            xs.append(u.copy())
            trace.append(dict(k=k,grid="trap" if trap else "original",R_V=r))
            if not trap and r<TOL:break
            if trap:
                u=S.apply_update(u,d,1.)
            else:
                u,hist=M.proposal(u,d,"aa_aitken",hist)
        cert=residual(adaptive(u))
        if arm=="unchanged":
            np.testing.assert_array_equal(np.array(xs),states[START:])
            np.testing.assert_array_equal(u,np.load(INPUT)["u"])
        assert np.array_equal(u[[0,-1]],u0[[0,-1]])
        ok=bool(cert<TOL)
        J=float(S.current_density(dev,u,vl,EF)) if ok else None
        f=records("FNO")[13]
        final.append(dict(arm=arm,original_checks=n_adapt,trap_calls=int(arm=="reset_trap"),
                          R_U51=trace[1]["R_V"],minimum_original_R=min([cert]+[x["R_V"] for x in trace if x["grid"]=="original"]),
                          final_cert_V=cert,certified=ok,J_raw=J,
                          FNO_relU=norm2(f["u"]-u)/norm2(u) if ok and f["ok"] else None,
                          FNO_relJ=abs(f["J"]-J)/abs(J) if ok and f["ok"] and J else None,
                          solve_seconds=time.perf_counter()-t))
        save_rows(out/(arm+".csv"),trace)
        np.savez_compressed(out/(arm+".npz"),u=u,iterates=xs)
        save_rows(out/"summary.csv",final)
        print(final[-1],flush=True)
    dump(out/"completed.json",dict(arms=len(final),certified=sum(row["certified"] for row in final)))


norm2=np.linalg.norm
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=HERE/"u50_run01")
    run(ap.parse_args().out)
