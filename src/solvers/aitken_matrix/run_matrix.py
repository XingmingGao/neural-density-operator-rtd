"""Cross raw/full and Anderson(3) updates with scalar Aitken-type damping."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import random
import sys
from collections import deque
from pathlib import Path
from time import perf_counter

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

TOL, LIMIT = 1e-6, 2001
EFS = (0.023953, 0.067097, 0.098348, 0.123456)
GROUPS=("full","aitken","aa_full","aa_aitken")
METHODS=("TMM","FNO","DC","CC")
GRID=[(g,m,0) for g in GROUPS for m in METHODS]
OMEGA_MIN, OMEGA_MAX, MEMORY, RIDGE = .1, 1., 3, 1e-12


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def omega(previous,x,f):
    xp,fp=previous
    df=f-fp
    denom=df@df
    floor=64*np.finfo(float).eps*max(f@f,fp@fp)
    if not np.isfinite(denom) or denom<=floor:
        return 1.
    value=-((x-xp)@df)/denom
    return float(np.clip(value,OMEGA_MIN,OMEGA_MAX)) if np.isfinite(value) else 1.


def proposal(u,d,g,hist):
    if g=="full":
        return S.apply_update(u,d,1.),[]
    x,f=u[1:-1],-d
    a=omega(hist[-1],x,f) if hist and g in ("aitken","aa_aitken") else 1.
    v=S.apply_update(u,d,a)
    if g=="aitken":
        return v,[(x,f)]
    assert g in ("aa_full","aa_aitken")
    h=(hist+[(x,f)])[-(MEMORY+1):]
    if len(h)>1:
        dx=np.diff(np.stack([q[0] for q in h],1),axis=1)
        df=np.diff(np.stack([q[1] for q in h],1),axis=1)
        gram=df.T@df
        if not np.isfinite(gram).all() or not np.isfinite(df.T@f).all():
            return v,[]
        try:
            w=np.linalg.lstsq(gram+RIDGE*np.trace(gram)*np.eye(len(h)-1),df.T@f,rcond=None)[0]
        except np.linalg.LinAlgError:
            return v,[]
        mixed=(x-dx@w)+a*(f-df@w)
        if not np.isfinite(mixed).all():
            return v,[]
        v[1:-1]=mixed
    return v,h


class Case:
    def __init__(self,dev,sur,ef,f0,nx,ub):
        self.dev,self.sur,self.ef,self.f0,self.nx,self.vl=dev,sur,ef,f0,nx,-ub*S.Q
        self.tmm=self.nn=self.k=self.trials=self.kept=0
        self.tail=deque(maxlen=40)

    def density(self,u,neural):
        if neural:
            self.nn+=1
            return self.sur(u,self.f0)
        assert self.tmm<LIMIT
        self.tmm+=1
        return S.density(self.dev,u,self.vl,self.ef)

    def direction(self,u,n):
        d=S.newton_direction(self.dev,u,n,self.nx)[0]
        return d,float(.5*np.max(np.abs(d))/S.Q)

    def run(self,u,group,method):
        h=[]
        while self.k<LIMIT and self.tmm<LIMIT:
            n=self.density(u,method=="FNO")
            d,r=self.direction(u,n)
            self.tail.append((self.k,u,r))
            if not np.isfinite(r):
                return u,False,"nonfinite_residual",r
            if r<TOL:
                return u,True,"converged",r
            base,hbase=proposal(u,d,group,h)
            cc=method=="CC" and self.k==0
            dc=method=="DC" and r>20*TOL
            if (cc or dc) and self.tmm<LIMIT:
                length=10 if cc else 5
                if self.k+length+1<=LIMIT:
                    self.trials+=1
                    defect=n-self.density(u,True) if dc else None
                    v,trial_h,prior,j=u,[],np.inf,0
                    for i in range(length):
                        pred=self.density(v,True)
                        nt=np.maximum(pred+defect,0.) if dc else pred
                        td,tr=self.direction(v,nt)
                        if not np.isfinite(tr) or (dc and tr>5*max(prior,TOL)):
                            break
                        w,trial_h=proposal(v,td,group,trial_h)
                        if not np.isfinite(w).all():
                            break
                        v,prior,j=w,tr,i+1
                    if (cc and j==10) or (dc and j):
                        vd,vr=self.direction(v,self.density(v,False))
                        if np.isfinite(vr) and vr<=.98*r:
                            self.kept+=1
                            self.k+=j
                            if vr<TOL:
                                return v,True,"converged",vr
                            u,h=proposal(v,vd,group,[])
                            self.k+=1
                            continue
            u,h=base,hbase
            self.k+=1
        return u,False,"budget",float("nan")


def init(run):
    global S
    sys.path.insert(0,str(run/"extensions/rtd_py"))
    import solver as S
    import predictors
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sur=predictors.Surrogate.from_name("fno")
    return S.Device(),sur,torch.__version__


def scan(dev,sur,ef,f0,nx,group,method,seed,count):
    records=[]
    u=np.zeros(dev.J+1)
    for i in range(count):
        ub=i/100
        head=dict(idx=i,ef=ef,ub=ub,group=group,method=method,seed=seed)
        if u is None:
            records.append(dict(**head,status="not_reached",ok=False))
            continue
        if i:
            u=u+dev.bias_increment()
        start=u.copy()
        case=Case(dev,sur,ef,f0,nx,ub)
        t0=perf_counter()
        uf,ok,status,res=case.run(u,group,method)
        sec=perf_counter()-t0
        finite=np.isfinite(uf).all()
        # Current is a common endpoint diagnostic, never part of the loop timing.
        current=float(S.current_density(dev,uf,case.vl,ef)) if finite and ok else np.nan
        if ok:
            assert finite and np.isfinite(current) and res<TOL
        records.append(dict(**head,status=status,ok=ok,res=res,t_loop=sec,tmm=case.tmm,
                            nn=case.nn,updates=case.k,trials=case.trials,kept=case.kept,
                            u0=start,u=uf,J=current,tail=list(case.tail) if not ok or case.k>50 else []))
        u=uf if finite and not status.startswith("nonfinite") else None
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    dev,sur,torchver=init(run)
    code=run/"extensions/rtd_py"
    ckpt=run/"study/data/models/FNO/overall_best_n_operator_full.pt"
    inputs=[Path(__file__),code/"solver.py",code/"predictors.py",ckpt,run/"extensions/results/benchmark/conventional.pkl",
            run/"study/programs/offline_training_sources/FNO/train_fno_n_operator.py"]
    info=dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),numpy=np.__version__,
              torch=torchver,threads=1,tol=TOL,cap=LIMIT,seed=20261209,smoke=args.smoke,
              omega_bounds=[OMEGA_MIN,OMEGA_MAX],initial_omega=1.,aa_memory=MEMORY,ridge=RIDGE,
              groups=GROUPS,methods=METHODS,inputs={p.name:digest(p) for p in inputs},order=[])
    norig=2 if args.smoke else 36
    rng=random.Random(info["seed"])
    start=perf_counter()
    for j,ef in enumerate(EFS[:1] if args.smoke else EFS):
        f0=S.contact_density(dev,ef)
        nx=dev.doping(f0)
        jobs=list(GRID)
        rng.shuffle(jobs)
        # One common untimed warm-up, then execute a single scan at a time.
        u=np.zeros(dev.J+1)
        for neural in (False,True):
            c=Case(dev,sur,ef,f0,nx,0)
            c.direction(u,c.density(u,neural))
        info["order"].append([f"{a}_{b}_{seed}" for a,b,seed in jobs])
        (out/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        for group,method,seed in jobs:
            recs=scan(dev,sur,ef,f0,nx,group,method,seed,norig)
            with (out/f"{group}_{method}_s{seed}_ef{j}.pkl").open("xb") as f:
                pickle.dump(recs,f)
            print(f"{ef:.6f} {group} {method} s{seed} {sum(r['ok'] for r in recs):2}/{norig} elapsed {perf_counter()-start:.1f}s",flush=True)
    info["elapsed_seconds"]=perf_counter()-start
    (out/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
