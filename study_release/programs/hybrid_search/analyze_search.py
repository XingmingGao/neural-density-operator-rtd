"""Recompute paired speedups and endpoint checks from a completed serial scan."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

SCREEN = {(0,0),(0,5),(0,19),(0,30),(1,10),(1,16),(2,1),(2,12),(2,26),
          (3,3),(3,17),(3,34)}


def summarize(path):
    protocol=json.loads((path/"protocol.json").read_text(encoding="utf8"))
    with (path/"cases.csv").open(encoding="utf8",newline="") as f:
        data=list(csv.DictReader(f))
    if {int(r["rep"]) for r in data}!=set(range(protocol["passes"])):
        raise ValueError("missing pass")
    out=[]
    levels=[]
    for rep in sorted({int(r["rep"]) for r in data}):
        methods={}
        for r in data:
            if int(r["rep"])!=rep:
                continue
            case=int(r["level"]),int(r["idx"])
            d=methods.setdefault(r["method"],{})
            if case in d:
                raise ValueError(f"duplicate {case}")
            d[case]=r
            if r["ok"]=="True" and not (float(r["residual"])<1e-6 and np.isfinite(float(r["current"]))):
                raise ValueError("invalid conventional stopping point")
        base=methods["baseline"]
        if set(methods)!=set(protocol["methods"]):
            raise ValueError("missing method")
        if protocol["mode"] in ("scan","blocks"):
            idx=range(36) if protocol["mode"]=="scan" else [*range(4),*range(17,21),*range(30,34)]
            if set(base)!={(j,i) for j in protocol["ef"] for i in idx}:
                raise ValueError("incomplete baseline grid")
        for name,run in methods.items():
            if set(run)!=set(base):
                raise ValueError("incomplete scan")
            ids=set(base)
            br={i for i in ids if base[i]["ok"]=="True"}
            sr={i for i in ids if run[i]["ok"]=="True"}
            common=br&sr
            def total(r,cs,field="seconds"):
                return sum(float(r[i][field]) for i in sorted(cs))
            def ratio(cs):
                return total(base,cs)/total(run,cs) if cs else np.nan
            nonzero=[i for i in sorted(common) if i[1]!=0]
            # Stored differences are relative to the fixed conventional AA+Aitken
            # record. Also check this rerun reproduces that reference.
            u=np.array([float(run[i]["rel_u"]) for i in sorted(common)])
            j=np.array([float(run[i]["rel_current"]) for i in nonzero])
            mean=lambda a: float(np.mean(a)) if len(a) else np.nan
            maximum=lambda a: float(np.max(a)) if len(a) else np.nan
            missed=sorted(br-sr)
            x=dict(rep=rep,method=name,attempted=len(ids),converged=len(sr),
                   paired=len(common),current_n=len(j),missed=repr(missed),
                   extra=repr(sorted(sr-br)),all_s=total(run,ids),
                   paired_s=total(run,common),failed_s=total(run,ids-sr),
                   paired_speed=ratio(common),all_speed=ratio(ids),
                   nonscreen_paired_speed=ratio(common-SCREEN),
                   paired_tmm=int(total(run,common,"tmm")),
                   paired_network_inputs=int(total(run,common,"fno_inputs")),
                   paired_fixed=int(total(run,common,"fixed")),
                   mean_u=mean(u),max_u=maximum(u),mean_rel_j=mean(j),max_rel_j=maximum(j))
            x["endpoint_gate"]=not missed and np.isfinite(u).all() and np.isfinite(j).all() and \
                  mean(u)<=1e-4 and maximum(u)<=1e-3 and mean(j)<=5e-4 and maximum(j)<=.01
            out.append(x)
            for level in sorted({i[0] for i in ids}):
                both={i for i in common if i[0]==level}
                all_i={i for i in ids if i[0]==level}
                levels.append(dict(rep=rep,method=name,level=level,n=len(all_i),paired=len(both),
                                   paired_s=total(run,both),all_s=total(run,all_i),
                                   paired_speed=ratio(both),all_speed=ratio(all_i)))
    with (path/"summary.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with (path/"by_level.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(levels[0]))
        w.writeheader()
        w.writerows(levels)
    for r in out:
        print("{method}: {converged}/{attempted}; matched {paired_speed:.3f}x; "
              "all {all_speed:.3f}x; endpoint gate {endpoint_gate}; "
              "max U={max_u:.3g}, max j={max_rel_j:.3g}".format(**r))
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("directory",type=Path)
    summarize(ap.parse_args().directory)
