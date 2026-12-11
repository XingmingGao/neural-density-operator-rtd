"""Serial confirmation with a continuation start for the cheap FNO solve itself."""
import argparse
import csv
import json
import pickle
import random
from pathlib import Path
from time import perf_counter
import run_ranked as R
import numpy as np

H,M=R.H,R.M


def extrap(xs):
    if len(xs)<2:
        return xs[-1].copy()
    first=xs[-1]-xs[-2]
    v=xs[-1]+first
    if len(xs)>=3:
        second=first-(xs[-2]-xs[-3])
        s=np.linalg.norm(second)
        cap=.5*np.linalg.norm(first)
        if s>0:
            v += min(1.,cap/s)*second
    return v


def refined(dev,sur,ef,f0,nx,i,start,mem,limit):
    c=M.Case(dev,sur,ef,f0,nx,i/100)
    t0=perf_counter()
    raw=start.copy()
    if len(mem)>=2:
        trial=extrap([x[1] for x in mem])
        trial[[0,-1]]=start[[0,-1]]
        if H.bound(start,trial):
            raw=trial
    hist=[]
    for _ in range(20):
        d,err=c.direction(raw,c.density(raw,True))
        if err<.25*M.TOL or not np.isfinite(err):
            break
        trial,hist=M.proposal(raw,d,"aa_aitken",hist)
        if not H.bound(start,trial):
            break
        raw=trial
    v=raw.copy()
    if mem:
        v+=extrap([x[0]-x[1] for x in mem])
    v[[0,-1]]=start[[0,-1]]
    u=v if H.bound(start,v) else start.copy()
    hist=[]
    fallback=False
    first=None
    for k in range(limit):
        d,err=c.direction(u,c.density(u,False))
        if err<M.TOL or not np.isfinite(err):
            break
        if first is None:
            first=err
        if not fallback and k==5 and err>max(M.TOL,.2*first):
            u,hist,fallback=start.copy(),[],True
            continue
        u,hist=M.proposal(u,d,"aa_aitken",hist)
    ok=err<M.TOL
    if ok:
        mem[:]=(mem+[(u,raw)])[-3:]
    else:
        mem.clear()
    seconds=perf_counter()-t0
    cur=float(M.S.current_density(dev,u,c.vl,ef)) if ok else np.nan
    return u,dict(ok=ok,residual=err,seconds=seconds,tmm=c.tmm,fno_inputs=c.nn,
                  fixed=0,fallback=fallback,current=cur)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--run",type=Path,default=H.ROOT/"work/fupeng_full_local_20261209")
    ap.add_argument("--methods",nargs="+",choices=("refined","rank_fno","poly","secant","baseline"),
                    default=["refined","rank_fno","poly","secant","baseline"])
    ap.add_argument("--ef",nargs="+",type=int,default=list(range(4)))
    ap.add_argument("--passes",type=int,default=1)
    ap.add_argument("--blocks",action="store_true")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    dev,sur,tv=M.init(args.run.resolve())
    rng=random.Random(6312)
    inputs=[Path(__file__),Path(H.__file__),Path(R.__file__),Path(M.__file__),Path(M.S.__file__),
            args.run/"extensions/rtd_py/predictors.py",args.run/"study/data/models/FNO/overall_best_n_operator_full.pt",
            *[H.released(f"aa_aitken_TMM_s0_ef{j}.pkl") for j in args.ef]]
    (args.out/"protocol.json").write_text(json.dumps(dict(mode="blocks" if args.blocks else "scan",
        methods=args.methods,passes=args.passes,ef=args.ef,seed=6312,tol=M.TOL,cap=M.LIMIT,torch=tv,
        inputs={p.name:H.filehash(p) for p in inputs}),indent=2),encoding="utf8")
    with (args.out/"cases.csv").open("x",encoding="utf8",newline="") as stream:
        writer=None
        for rep in range(args.passes):
            for level in args.ef:
                ef=M.EFS[level]
                with H.released(f"aa_aitken_TMM_s0_ef{level}.pkl").open("rb") as f:
                    ref=pickle.load(f)
                f0=M.S.contact_density(dev,ef)
                nx=dev.doping(f0)
                z=np.zeros(dev.J+1)
                c=M.Case(dev,sur,ef,f0,nx,0)
                c.direction(z,c.density(z,False))
                c.direction(z,c.density(z,True))
                methods=list(args.methods)
                rng.shuffle(methods)
                for method in methods:
                    states=[]
                    for ids in ([range(0,4),range(17,21),range(30,34)] if args.blocks else [range(36)]):
                        mem=[]
                        for i in ids:
                            start=(z.copy() if i==0 else ref[i]["u0"].copy()) if i==ids.start else u+dev.bias_increment()
                            if method=="refined":
                                u,r=refined(dev,sur,ef,f0,nx,i,start,mem,M.LIMIT)
                            elif method=="secant":
                                u,raw,r=H.solve(dev,sur,ef,f0,nx,i,start,mem,method,M.LIMIT,{})
                                mem=(mem+[(u,raw)])[-2:] if r["ok"] else []
                            else:
                                u,r=R.run_one(dev,sur,ef,f0,nx,i,start,mem,method,M.LIMIT)
                            states.append(u.copy())
                            ru=rj=np.nan
                            if r["ok"] and ref[i]["ok"]:
                                ru=np.linalg.norm(u-ref[i]["u"])/max(np.linalg.norm(ref[i]["u"]),1e-30)
                                if i and ref[i]["J"]:
                                    rj=abs(r["current"]-ref[i]["J"])/abs(ref[i]["J"])
                            row=dict(rep=rep,level=level,idx=i,bias_V=i/100,method=method,
                                     ref_ok=ref[i]["ok"],**r,rel_u=ru,rel_current=rj)
                            if writer is None:
                                writer=csv.DictWriter(stream,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            stream.flush()
                    np.save(args.out/f"{method}_p{rep}_e{level}.npy",states)
                    print(f"pass {rep+1} level {level} {method} complete",flush=True)


if __name__=="__main__":
    main()
