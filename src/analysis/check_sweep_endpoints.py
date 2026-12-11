"""Check the two reported forward/reverse endpoints without changing benchmark inputs."""
import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from functools import lru_cache

for name in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

BASE=Path(__file__).resolve().parents[2]
EXT=BASE/"work/fupeng_full_local_20261209/extensions"
sys.path.insert(0,str(EXT/"rtd_py"))
import solver as s

dev=s.Device()
ef=.023953
inf=lambda v: float(np.max(np.abs(v)))
rel=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))


@lru_cache(None)
def rule(ub,panels):
    # Split at zero and the right-incidence cell energy threshold at the left contact.
    kmax=np.sqrt(2*dev.m1*dev.E_max)/s.H_BAR
    t=np.sqrt(ub*s.Q/dev.E_max.real)
    xs,ws=np.polynomial.legendre.leggauss(8)
    nodes,weights=[],[]
    for a,b in ((-1.,-t),(-t,0.),(0.,1.)):
        bounds=np.linspace(a,b,panels+1)
        half=np.diff(bounds)/2
        nodes.extend((kmax*(bounds[:-1,None]+half[:,None]*(1+xs))).ravel())
        weights.extend((kmax*half[:,None]*ws).ravel())
    return np.array(nodes),np.array(weights)


def fixed(u,ub,p):
    x,w=rule(ub,p)
    total=np.zeros_like(u,dtype=complex)
    for j in range(0,len(x),160):
        v=s._integrand(dev,x[j:j+160],dev.VR0+u,dev.VL0+u,-ub*s.Q,ef,dev.m1)
        total+=w[j:j+160]@v
    return (total*(dev.m1*s.KT/(2*np.pi**2*s.H_BAR**2))).real


def residual(u,n,nx):
    d,r,_=s.newton_direction(dev,u,n,nx)
    lu=dev.varepsilon[0]*np.diff(u,2)/dev.dx**2
    charge=s.Q**2*(n[1:-1]-nx[1:-1])
    np.testing.assert_allclose(lu+charge,r,atol=2e-15,rtol=1e-8)
    return d,dict(Rhalf=inf(d)/(2*s.Q),raw=inf(r),balance=inf(r)/(inf(lu)+inf(charge)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--restart",type=int)
    ap.add_argument("--levels",type=int,nargs="+",default=[32,64,128,256])
    ap.add_argument("--bias-index",type=int,nargs="+",default=[29,30])
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    assert not args.out.exists()
    data=[]
    inputs={}
    for fn in ("conventional.pkl","conventional_reverse.pkl"):
        path=EXT/"results/benchmark"/fn
        blob=path.read_bytes()
        inputs[fn]=hashlib.sha256(blob).hexdigest()
        data.append({r["idx"]:r for r in pickle.loads(blob) if r["Ef"]==ef})
    out=dict(inputs=inputs,solver_sha256=hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest(),
             levels=args.levels,restart=args.restart,states=[],pairs=[])
    for i in args.bias_index:
        q1,q2=(tab[i] for tab in data)
        ub=q1["ub"]
        assert q1["converged"] and q2["converged"] and ub==q2["ub"] and q1["F0"]==q2["F0"]
        assert inf(q1["u"][[0,-1]]-q2["u"][[0,-1]])<1e-14
        assert inf(q1["u"][[0,-1]]-np.array([0,-ub*s.Q]))<1e-14
        nx=dev.doping(q1["F0"])
        pair=dict(ub=ub,original_Urel=rel(q2["u"],q1["u"]),original_Jratio=q1["J"]/q2["J"])
        ends=[]
        for label,q in (("forward",q1),("reverse",q2)):
            u=q["u"].copy()
            n,nodes=s.density(dev,u,-ub*s.Q,ef,return_nodes=True)
            j=s.current_density(dev,u,-ub*s.Q,ef)
            np.testing.assert_allclose(j,q["J"],atol=0,rtol=1e-12)
            st=dict(ub=ub,scan=label,J=j,adaptive_intervals=len(nodes[0]),
                    original=residual(u,n,nx)[1],levels=[])
            prev=n
            for p in args.levels:
                m=fixed(u,ub,p)
                st["levels"].append(dict(p=p,nrel_to_previous=rel(prev,m),nrel_to_legacy=rel(n,m),
                                         **residual(u,m,nx)[1]))
                prev=m
            print(ub,label,st["original"],st["levels"][-1],flush=True)
            if args.restart:
                hist=[]
                for step in range(81):
                    m=fixed(u,ub,args.restart)
                    d,z=residual(u,m,nx)
                    hist.append(z)
                    if z["Rhalf"]<1e-9 or step==80: break
                    u=s.apply_update(u,d,.5)
                st["restart_result"]=dict(updates=step,history=hist,
                    converged=hist[-1]["Rhalf"]<1e-9,J=s.current_density(dev,u,-ub*s.Q,ef),
                    finer=residual(u,fixed(u,ub,2*args.restart),nx)[1])
                ends.append((u,st["restart_result"]["J"]))
                print(ub,label,"restart",step,hist[-1],st["restart_result"]["finer"],flush=True)
            out["states"].append(st)
        if ends:
            pair.update(new_Urel=rel(ends[1][0],ends[0][0]),new_Jratio=ends[0][1]/ends[1][1])
        out["pairs"].append(pair)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
