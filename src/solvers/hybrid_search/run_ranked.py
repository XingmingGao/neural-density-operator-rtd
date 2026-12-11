"""Continuation with density-assisted selection of a polynomial predictor."""
import argparse
import csv
import json
import pickle
import random
from pathlib import Path
from time import perf_counter
import run_search as H
import numpy as np

M=H.M


def initial(c,start,h,neural):
    if len(h)<2:
        return start.copy()
    old=h[-1][0]
    # Constant field, secant and backward-polynomial predictions; each has
    # the prescribed contact values at the new bias.
    vs=[start.copy(),2*old-h[-2][0]]
    if len(h)>=3:
        vs.append(3*old-3*h[-2][0]+h[-3][0])
    if len(h)>=4:
        vs.append(4*old-6*h[-2][0]+4*h[-3][0]-h[-4][0])
    for v in vs:
        v[[0,-1]]=start[[0,-1]]
    vs=np.stack([v for v in vs if H.bound(start,v)])
    if not neural:
        # Same candidates and boundary handling, no neural evaluation.
        return vs[-1]
    bias=h[-1][1].copy()
    delta=bias-h[-2][1]
    if len(h)>=3:
        # Componentwise minmod slope avoids extrapolating oscillatory calibration.
        prev=h[-2][1]-h[-3][1]
        delta=np.where(delta*prev>0,np.sign(delta)*np.minimum(abs(delta),abs(prev)),0.)
    values=c.sur(vs,c.f0)+bias+delta
    c.nn+=len(vs)
    scores=[c.direction(v,n)[1] for v,n in zip(vs,values)]
    return vs[min(range(len(vs)),key=lambda k:scores[k] if np.isfinite(scores[k]) else np.inf)]


def run_one(dev,sur,ef,f0,nx,i,start,history,method,limit):
    c=M.Case(dev,sur,ef,f0,nx,i/100)
    start_time=perf_counter()
    u=initial(c,start,history,method=="rank_fno") if method!="baseline" else start.copy()
    h=[]
    fallback=False
    err0=None
    for k in range(limit):
        n=c.density(u,False)
        d,rt=c.direction(u,n)
        if rt<M.TOL or not np.isfinite(rt):
            break
        if err0 is None:
            err0=rt
        if method!="baseline" and not fallback and k==5 and rt>max(M.TOL,.2*err0):
            u,h,fallback=start.copy(),[],True
            continue
        u,h=M.proposal(u,d,"aa_aitken",h)
    ok=rt<M.TOL
    if ok:
        defect=n-c.density(u,True) if method=="rank_fno" else None
        history[:]=(history+[(u,defect)])[-4:]
    else:
        history.clear()
    seconds=perf_counter()-start_time
    j=float(M.S.current_density(dev,u,c.vl,ef)) if ok else np.nan
    return u,dict(ok=ok,residual=rt,seconds=seconds,tmm=c.tmm,fno_inputs=c.nn,
                  fixed=0,fallback=fallback,current=j)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,default=H.ROOT/"work/fupeng_full_local_20261209")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ef",nargs="+",type=int,default=list(range(4)))
    ap.add_argument("--methods",nargs="+",choices=("rank_fno","poly","baseline","transfer"),
                    default=["rank_fno","poly","baseline","transfer"])
    ap.add_argument("--passes",type=int,default=1)
    ap.add_argument("--blocks",action="store_true",help="Independent 4-point blocks at 0, .17, .30 V")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    dev,sur,tv=M.init(args.run.resolve())
    rng=random.Random(6189)
    proto=dict(mode="blocks" if args.blocks else "scan",methods=args.methods,passes=args.passes,
               ef=args.ef,seed=6189,torch=tv,tol=M.TOL,cap=M.LIMIT,
               inputs={p.name:H.filehash(p) for p in [Path(__file__),Path(H.__file__),
                       Path(M.__file__),Path(M.S.__file__),args.run/"study/data/models/FNO/overall_best_n_operator_full.pt",
                       *[H.released(f"aa_aitken_TMM_s0_ef{j}.pkl") for j in args.ef]]})
    (args.out/"protocol.json").write_text(json.dumps(proto,indent=2),encoding="utf8")
    with (args.out/"cases.csv").open("x",encoding="utf8",newline="") as f:
        writer=None
        for rep in range(args.passes):
            for ej in args.ef:
                ef=M.EFS[ej]
                with H.released(f"aa_aitken_TMM_s0_ef{ej}.pkl").open("rb") as ff:
                    ref=pickle.load(ff)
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
                    for block in ([range(0,4),range(17,21),range(30,34)] if args.blocks else [range(36)]):
                        history=[]
                        for i in block:
                            if i==block.start:
                                # No access to the reference endpoint. Interior blocks are
                                # independently seeded with the archived PRE-update state.
                                start=z.copy() if i==0 else ref[i]["u0"].copy()
                            else:
                                start=u+dev.bias_increment()
                            if method=="transfer":
                                u,raw,rec=H.solve(dev,sur,ef,f0,nx,i,start,history,method,M.LIMIT,{})
                                history=(history+[(u,raw)])[-2:] if rec["ok"] else []
                            else:
                                u,rec=run_one(dev,sur,ef,f0,nx,i,start,history,method,M.LIMIT)
                            states.append(u.copy())
                            ru=rj=np.nan
                            if rec["ok"] and ref[i]["ok"]:
                                ru=np.linalg.norm(u-ref[i]["u"])/max(np.linalg.norm(ref[i]["u"]),1e-30)
                                if i and ref[i]["J"]:
                                    rj=abs(rec["current"]-ref[i]["J"])/abs(ref[i]["J"])
                            row=dict(rep=rep,level=ej,idx=i,bias_V=i/100,method=method,
                                     ref_ok=ref[i]["ok"],**rec,rel_u=ru,rel_current=rj)
                            if writer is None:
                                writer=csv.DictWriter(f,fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                    np.save(args.out/f"{method}_p{rep}_e{ej}.npy",states)
                    print(f"pass {rep+1} level {ej} {method} complete",flush=True)


if __name__=="__main__":
    main()
