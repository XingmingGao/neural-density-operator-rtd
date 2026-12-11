"""Compare density-assisted updates against the same conventional stopping test."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import random
import sys
from pathlib import Path
from time import perf_counter

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.linalg import solve_banded

HERE = Path(__file__).resolve().parent
SUMMIT = HERE.parents[1]
ROOT = SUMMIT.parents[1]
sys.path.insert(0, str(HERE.parent / "aitken_matrix"))
import run_matrix as M

METHODS = ("baseline", "tangent", "anchored", "transfer", "secant", "quad_fno", "quad_plain")
SCREEN = ((0, 0), (0, 5), (0, 19), (0, 30), (1, 10), (1, 16),
          (2, 1), (2, 12), (2, 26), (3, 3), (3, 17), (3, 34))


def released(name):
    return SUMMIT / "experiments" / "aitken_matrix_20261209" / name


def bound(u, trial):
    return np.isfinite(trial).all() and np.max(np.abs(trial-u)) < .08*M.S.Q


def low_rank(c, u, n, r, bd, d):
    # First eight sine modes: zero electrode increments, orthonormal interiors.
    if c.jac is None:
        ni = len(d)
        z = np.sqrt(2/(ni+1))*np.sin(np.pi*np.outer(np.arange(1, ni+1), np.arange(1, 9))/(ni+1))
        h = .0002*M.S.Q / np.max(np.abs(z), axis=0)
        offsets = np.pad(z*h, ((1, 1), (0, 0))).T
        samples = c.sur(np.concatenate([u+offsets, u-offsets]), c.f0)
        c.nn += 2*z.shape[1]
        c.jac = z, (samples[:8, 1:-1]-samples[8:, 1:-1]).T/(2*h)
    z, dn = c.jac
    add = M.S.Q**2*(dn + n[1:-1,None]/M.S.KT*z)
    _, lo, up = c.dev.A
    ab = np.zeros((3, len(d)))
    ab[0,1:], ab[1,:], ab[2,:-1] = up, bd, lo
    w = solve_banded((1,1), ab, add)
    return d - w @ np.linalg.solve(np.eye(z.shape[1])+z.T@w, z.T@d)


def anchored(c, u, n, d):
    defect = n-c.density(u, True)
    v = M.S.apply_update(u, d, 1.)
    h = []
    for _ in range(9):
        nt = c.density(v, True)+defect
        fd, fr = c.direction(v, nt)
        if not np.isfinite(fr) or fr < .25*M.TOL:
            break
        vv,h = M.proposal(v, fd, "aa_aitken", h)
        if not bound(u, vv):
            break
        v = vv
    return (u-v)[1:-1]


def guess(c, start, memory, method):
    raw = None
    if method == "transfer":
        raw = start.copy()
        h = []
        for _ in range(20):
            d, r = c.direction(raw, c.density(raw, True))
            if not np.isfinite(r) or r < .25*M.TOL:
                break
            trial, h = M.proposal(raw, d, "aa_aitken", h)
            if not bound(start, trial):
                break
            raw = trial
        if not memory:
            return raw.copy(), raw
        correction = memory[-1][0] - memory[-1][1]
        if len(memory)>1:
            correction = 2*correction-(memory[-2][0]-memory[-2][1])
        v = raw + correction
    elif method == "secant" and len(memory)>1:
        v = 2*memory[-1][0]-memory[-2][0]
    else:
        return start.copy(), raw
    v[[0,-1]] = start[[0,-1]]
    return (v if bound(start,v) else start.copy()), raw


def quad_solve(c, start, memory, method, limit, cache):
    # The inexpensive inner quadrature is never used for final acceptance.
    u = start.copy()
    if method == "quad_fno":
        u = guess(c,start,[],"transfer")[0]
    nodes = cache.get("nodes")
    hist, fixed, last, fallback = [], 0, np.inf, False
    rt, ok = np.nan, False
    for k in range(limit):
        use_fixed = nodes is not None and not fallback and k+1 < limit
        if use_fixed:
            nt=M.S.density_fixed_nodes(c.dev,u,c.vl,c.ef,nodes)
            fixed+=1
            fd,fr=c.direction(u,nt)
            if np.isfinite(fr) and fr>M.TOL*.45 and fixed<=9 and fr<3*last:
                trial,hist=M.proposal(u,fd,"aa_aitken",hist)
                if bound(u,trial):
                    u,last=trial,fr
                    continue
        c.tmm+=1
        n,nodes=M.S.density(c.dev,u,c.vl,c.ef,return_nodes=True)
        d,rt=c.direction(u,n)
        if rt<M.TOL:
            ok=True
            break
        if not np.isfinite(rt):
            break
        if not fallback and (k>=10 or rt>3*last):
            # Start a conventional history; keep a finite iterate.
            fallback=True
        if use_fixed:
            hist=[]
        u,hist=M.proposal(u,d,"aa_aitken",hist)
        last=rt
    cache["nodes"]=nodes if ok else None
    return u,None,ok,rt,fallback,fixed


def solve(dev, sur, ef, f0, nx, i, start, memory, method, limit, cache):
    c = M.Case(dev,sur,ef,f0,nx,i/100)
    c.jac = None
    t = perf_counter()
    if method.startswith("quad_"):
        u,raw,ok,rt,fallback,fixed=quad_solve(c,start,memory,method,limit,cache)
        elapsed=perf_counter()-t
        cur=float(M.S.current_density(dev,u,c.vl,ef)) if ok else np.nan
        return u,raw,dict(ok=ok,residual=rt,seconds=elapsed,tmm=c.tmm,fno_inputs=c.nn,
                          fixed=fixed,fallback=fallback,current=cur)
    u, raw = guess(c,start,memory,method)
    hist, last, fallback = [], np.inf, False
    rt = np.nan
    ok = False
    for k in range(limit):
        n = c.density(u,False)
        d,r,bd = M.S.newton_direction(dev,u,n,nx)
        rt = float(.5*np.max(np.abs(d))/M.S.Q)
        if rt < M.TOL:
            ok = True
            break
        if k+1 == limit:
            # Match the baseline's finite terminal state used for continuation.
            u,_ = M.proposal(u,d,"aa_aitken",hist)
            break
        if not np.isfinite(rt):
            break
        if method in ("anchored","tangent") and not fallback and (k>=7 or rt>2.5*last):
            fallback = True
            hist = []
            u = start.copy()
            continue
        last = rt
        direction = d
        if not fallback and method in ("anchored","tangent"):
            try:
                if method=="anchored":
                    direction = anchored(c,u,n,d)
                else:
                    direction = low_rank(c,u,n,r,bd,d)
                if not np.isfinite(direction).all() or max(abs(direction))>.08*M.S.Q:
                    raise ValueError("unusable direction")
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                direction, hist, fallback = d, [], True
        u,hist = M.proposal(u,direction,"aa_aitken",hist)
    elapsed = perf_counter()-t
    cur = float(M.S.current_density(dev,u,c.vl,ef)) if ok else np.nan
    return u,raw,dict(ok=ok, residual=rt, seconds=elapsed, tmm=c.tmm,
                      fno_inputs=c.nn,fixed=0,fallback=fallback,current=cur)


def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"work/fupeng_full_local_20261209")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=("screen","scan"),required=True)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--passes",type=int,default=1)
    p.add_argument("--ef",type=int,nargs="+",default=list(range(4)))
    args=p.parse_args()
    run=args.run.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    dev,sur,tv=M.init(run)
    refs = []
    for j in range(4):
        with released(f"aa_aitken_TMM_s0_ef{j}.pkl").open("rb") as f:
            refs.append(pickle.load(f))
    files=[Path(__file__),Path(M.__file__),Path(M.S.__file__),run/"extensions/rtd_py/predictors.py",
           run/"study/data/models/FNO/overall_best_n_operator_full.pt",
           *[released(f"aa_aitken_TMM_s0_ef{j}.pkl") for j in range(4)]]
    meta=dict(mode=args.mode,methods=args.methods,passes=args.passes,ef=args.ef,
              tol=M.TOL,cap=M.LIMIT,torch=tv,numpy=np.__version__,python=sys.version,
              platform=platform.platform(),order_seed=3701,threads=1,
              sha256={f.name:filehash(f) for f in files})
    (args.out/"protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    rng=random.Random(meta["order_seed"])
    with (args.out/"cases.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=None
        for rep in range(args.passes):
            for j in args.ef:
                ef=M.EFS[j]
                f0=M.S.contact_density(dev,ef)
                nx=dev.doping(f0)
                z=np.zeros(dev.J+1)
                c=M.Case(dev,sur,ef,f0,nx,0.)
                c.direction(z,c.density(z,False))
                c.direction(z,c.density(z,True))
                methods=list(args.methods)
                rng.shuffle(methods)
                for method in methods:
                    mem=[]
                    cache={}
                    u=z.copy()
                    states=[]
                    indices=range(36) if args.mode=="scan" else [i for ej,i in SCREEN if ej==j]
                    for i in indices:
                        ref=refs[j][i]
                        if args.mode=="screen":
                            cache.clear()
                            start=ref["u0"].copy()
                            # Screening: use available conventional history. Cost of past model
                            # solves is charged on each corresponding case in serial full scans.
                            mem=[]
                            for q in range(max(0,i-2),i):
                                pq=refs[j][q]
                                if not pq["ok"]:
                                    mem=[]
                                    continue
                                cold=M.Case(dev,sur,ef,f0,nx,q/100)
                                raw=guess(cold,pq["u0"],[],"transfer")[1] if method=="transfer" else None
                                mem.append((pq["u"],raw))
                        else:
                            start=u.copy() if i==0 else u+dev.bias_increment()
                        u,raw,rec=solve(dev,sur,ef,f0,nx,i,start,mem,method,
                                        M.LIMIT if args.mode=="scan" else 40,cache)
                        if rec["ok"]:
                            mem=(mem+[(u,raw)])[-2:]
                        else:
                            mem=[]
                        states.append(u.copy())
                        denom=np.linalg.norm(ref["u"])
                        ru=np.linalg.norm(u-ref["u"])/max(denom,1e-30) if ref["ok"] and rec["ok"] else np.nan
                        rj=abs(rec["current"]-ref["J"])/abs(ref["J"]) if i and ref["ok"] and rec["ok"] and ref["J"] else np.nan
                        row=dict(rep=rep,level=j,idx=i,bias_V=i/100,method=method,
                                 ref_ok=ref["ok"],**rec,rel_u=ru,rel_current=rj)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                    np.save(args.out/f"{method}_p{rep}_e{j}.npy",states)
                    print(f"{args.mode} pass {rep+1} level {j} {method} complete", flush=True)


if __name__=="__main__":
    main()
