"""Independent endpoint checks: compare stored potentials with both TMM references."""
import argparse
import csv
import json
import pickle
from pathlib import Path
import run_search as H
import numpy as np


def frac(a,b):
    return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--run",type=Path,default=H.ROOT)
    args=p.parse_args()
    with (args.path/"cases.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    dev,sur,_=H.M.init(args.run.resolve())
    S=H.M.S
    with (args.run/"extensions/results/benchmark/conventional.pkl").open("rb") as f:
        fixed={(round(r["Ef"],6),r["idx"]):r for r in pickle.load(f) if r["converged"]}
    stats=[]
    for rep,level,method in sorted({(int(r["rep"]),int(r["level"]),r["method"]) for r in rows}):
        part=[r for r in rows if (int(r["rep"]),int(r["level"]),r["method"])==(rep,level,method)]
        states=np.load(args.path/f"{method}_p{rep}_e{level}.npy",allow_pickle=False)
        assert len(states)==len(part)
        with H.released(f"aa_aitken_TMM_s0_ef{level}.pkl").open("rb") as f:
            baseline=pickle.load(f)
        ef=H.M.EFS[level]
        f0=S.contact_density(dev,ef)
        nx=dev.doping(f0)
        good=[k for k,r in enumerate(part) if r["ok"]=="True"]
        checks=set()
        if good:
            checks={good[0],good[-1],max(good,key=lambda k:float(part[k]["residual"])),
                    max(good,key=lambda k:float(part[k]["rel_u"]) if np.isfinite(float(part[k]["rel_u"])) else -1)}
        for k,(r,u) in enumerate(zip(part,states)):
            i=int(r["idx"])
            rr=baseline[i]
            np.testing.assert_allclose(u[[0,-1]],rr["u"][[0,-1]],atol=2e-14,rtol=0)
            if k not in good:
                continue
            assert np.isfinite(u).all()
            if rr["ok"]:
                np.testing.assert_allclose(frac(u,rr["u"]),float(r["rel_u"]),rtol=1e-11,atol=1e-15)
            if k in checks:
                c=H.M.Case(dev,sur,ef,f0,nx,i/100)
                _,res=c.direction(u,c.density(u,False))
                np.testing.assert_allclose(res,float(r["residual"]),rtol=1e-9,atol=1e-12)
                assert res<H.M.TOL
                np.testing.assert_allclose(S.current_density(dev,u,c.vl,ef),float(r["current"]),rtol=1e-10,atol=1e-16)
            b=fixed.get((round(ef,6),i))
            if b:
                stats.append(dict(rep=rep,level=level,idx=i,method=method,
                                  fixed_u=float(frac(u,b["u"])),fixed_j=(abs(float(r["current"])-b["J"])/abs(b["J"]) if i else np.nan),
                                  recomputed_residual_and_current=k in checks))
    with (args.path/"independent_check.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    print(json.dumps(dict(fixed_reference_pairs=len(stats),
                          sampled_recomputations=sum(r["recomputed_residual_and_current"] for r in stats))))


if __name__=="__main__":
    main()
