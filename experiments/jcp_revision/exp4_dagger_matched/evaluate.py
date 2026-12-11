"""Matched-step DAgger: teacher-labelled states, propagated potentials, endpoints."""
import argparse
from collections import defaultdict
from shared import *

activate()
sys.path.insert(0,str(SPECTRA))
import numpy as np
import torch
import solver as S
import predictors as P
import core as ev
from spectra import diag_site


def rel(pred,true):
    den=np.linalg.norm(true)
    return float(np.linalg.norm(pred-true)/den) if den>0 else None


def agg(rows,*fields):
    a={}
    for k in fields:
        vals=[r[k] for r in rows if r.get(k) is not None]
        a[k+"_n"]=len(vals)
        a[k+"_mean"]=float(np.mean(vals)) if vals else None
        a[k+"_median"]=float(np.median(vals)) if vals else None
    return a


def pools(d,x,groups,dev):
    test=np.asarray(d["splits"]["test_idx"]); tr=np.asarray(d["splits"]["train_idx"])
    for k in ("F0","Nd_heavy","E_f","NX","u","n"):assert torch.isfinite(d[k]).all()
    net=P.Surrogate(CK)
    arr=d["u"][test].numpy().astype(float)
    keys={(round(ef,6),round(b,4)) for ef,b in groups}
    hit=lambda e,u:(round(float(e),6),round(float((u[0]-u[-1])/S.Q),4)) in keys
    near={idx for g in groups.values() for j,idx in g.items() if j>=max(g)-2}
    settings=dict(
      original_test=(arr,d["n"][test].numpy().astype(float),d["input"][test],d["NX"][test].numpy().astype(float),
                     [dict(case=int(cid),seen_condition=hit(e,u)) for cid,e,u in zip(d["case_id"][test],d["E_f"][test],arr)]),
      aggregated=(x["U"],x["N"],torch.as_tensor(np.concatenate([net.channels(u,f) for u,f in zip(x["U"],x["F0"])]),dtype=torch.float32),
                  np.stack([dev.doping(f) for f in x["F0"]]),[dict(near=i in near,case=f"{e:.6f}_{b:.2f}",iteration=j) for i,(e,b,j,_) in enumerate(x["meta"])]))
    for name,(U,N,X,NX,meta) in settings.items():
        out=np.stack([S.apply_update(u,S.newton_direction(dev,u,n,nx)[0],.5) for u,n,nx in zip(U,N,NX)])
        assert np.isfinite(out).all()
        yield name,(U,N,X,NX,meta,out)


def states(dest,net,datasets,dev):
    result=[]
    for name,(U,N,X,NX,meta,ref_step) in datasets.items():
        with torch.no_grad():
            preds=np.concatenate([net.inverse(net.model(b)[:,0,:]).double().numpy() for b in X.split(64)])
        rows=[]
        for i,(u,n,nx,nh,ur) in enumerate(zip(U,N,NX,preds,ref_step)):
            v=S.apply_update(u,S.newton_direction(dev,u,nh,nx)[0],.5)
            if not np.isfinite(v).all() or not np.isfinite(nh).all():
                raise ArithmeticError(f"nonfinite state-level diagnosis: {name} {i}")
            rows.append(dict(state=i,**meta[i],n_rel=rel(nh,n),u1_rel=rel(v,ur),u1_error_inf_V=float(max(abs(v-ur))/S.Q),
                             charge=float(abs(sum(nh)-sum(n))/abs(sum(n))) if sum(n) else None))
        csvout(dest/(name+".csv"),rows)
        sub=[("all",rows)]
        if name=="original_test":
            sub+=[("same_ef_bias_as_added",[r for r in rows if r["seen_condition"]]),("other_ef_bias",[r for r in rows if not r["seen_condition"]])]
        else:
            sub+=[("near",[r for r in rows if r["near"]]),("other",[r for r in rows if not r["near"]])]
        for cohort,rr in sub:
            result.append(dict(pool=name,cohort=cohort,count=len(rr),cases=len({r["case"] for r in rr}),
                               **agg(rr,"n_rel","u1_rel","u1_error_inf_V","charge")))
    writej(dest/"states_summary.json",result)


def refs(out,ref,dev):
    dest=out/"reference_density.npz"
    if not dest.exists():
        keys=[k for k,r in ref.items() if r["converged"]]
        N=np.stack([S.density(dev,ref[k]["u"],-ref[k]["ub"]*S.Q,ref[k]["Ef"]) for k in keys])
        assert N.shape==(143,136) and np.isfinite(N).all()
        ev.save(dest,{"ref_sha":digest(REF),"solver_sha":digest(SRC/"solver.py")},keys=keys,n=N)
    m,a=ev.load(dest)
    assert m==dict(ref_sha=digest(REF),solver_sha=digest(SRC/"solver.py"))
    return {tuple(k):n for k,n in zip(a["keys"],a["n"])}


def scan(dest,net,dev,recs,ns,keys):
    last={}
    for c,i in keys:
        ref=recs[c,i];f=ref["F0"];nx=dev.doping(f)
        path=dest/f"ef{c}_b{i:02}.npz"
        if path.exists():
            old,a=ev.load(path);last[c]=a.get("u") if old["can_continue"] else None
            continue
        u0=np.zeros(136) if i==0 else (last[c]+dev.bias_increment() if last.get(c) is not None else None)
        m=dict(c=c,i=i,ref=bool(ref["converged"]),attempted=u0 is not None,ok=False,can_continue=False)
        arrays={}
        if u0 is not None:
            r=S.gummel(dev,u0,-ref["ub"]*S.Q,ref["Ef"],nx,max_updates=20001,
                       density_fn=lambda u:net(u,f),keep_history=False)
            u=r.u;finite=bool(np.isfinite(u).all())
            m.update(ok=bool(r.converged and finite),iterations=r.iterations,can_continue=finite)
            m["status"]="converged" if m["ok"] else ("budget" if finite else "nonfinite")
            if finite: arrays["u"]=u
            last[c]=u if finite else None
        else:
            m["status"]="not_reached";last[c]=None
        if ref["converged"]:
            m["teacher_n_rel"]=rel(net(ref["u"],f),ns[c,i])
        if m["ok"] and ref["converged"]:
            u=arrays["u"]
            n=net(u,f)
            diag=diag_site(S,dev,net,u,f,"FNO")
            m.update(u_rel=rel(u,ref["u"]),endpoint_n_rel=rel(n,ns[c,i]),
                     self_state_n_rel=rel(n,S.density(dev,u,-ref["ub"]*S.Q,ref["Ef"])),
                     rho=diag["rho_map"],derivative=diag["ad_status"],
                     recheck_V=diag["step_V"],smooth=diag["ad_status"]=="differentiable_at_site")
        ev.save(path,m,**arrays)
    return [ev.load(dest/f"ef{c}_b{i:02}.npz")[0] for c,i in keys]


def main(out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    pr=readj(out/"protocol.json")
    assert pr==signed_rules(pr["near_mode"])
    run=out/"evaluation";run.mkdir(exist_ok=True)
    guard=run/"protocol.json"
    ids=dict(train_protocol=digest(out/"protocol.json"),code=digest(Path(__file__)),spectrum=digest(SPECTRA/"spectra.py"))
    if guard.exists():assert readj(guard)==ids
    else:writej(guard,ids)
    d,x,g=load_inputs();dev=S.Device();ref=ev.references();ns=refs(run,ref,dev)
    data=dict(pools(d,x,g,dev))
    keys=list(ref)
    records={};states_rows=[]
    variants=[("pretrained","initial",CK)]+[(arm,sel,out/arm/(sel+".pt")) for sel in ("last","best") for arm in ARMS]
    for arm,sel,path in variants:
        if arm!="pretrained":assert digest(path)==readj(out/arm/"complete.json")[sel]
        net=P.Surrogate(path)
        folder=run/(arm+"_"+sel);folder.mkdir(exist_ok=True)
        mark=folder/"weights.json"; h=dict(sha=digest(path))
        if mark.exists():assert readj(mark)==h
        else:writej(mark,h)
        if not (folder/"smoke.json").exists():
            rr=scan(folder/"smoke",net,dev,ref,ns,[(0,0),(0,1),(3,0)])
            if not all(r["ok"] and np.isfinite(r["rho"]) for r in rr):
                raise RuntimeError("review smoke: "+str(rr))
            writej(folder/"smoke.json",dict(cases=3,passed=True))
        if not (folder/"states_summary.json").exists():states(folder,net,data,dev)
        for r in readj(folder/"states_summary.json"):states_rows.append(dict(arm=arm,selection=sel,**r))
        records[arm,sel]=scan(folder/"points",net,dev,ref,ns,keys)
        csvout(run/"state_metrics.csv",states_rows)
        csvout(run/"endpoint_details.csv",[dict(arm=v,selection=s,**r) for (v,s),rr in records.items() for r in rr])
        print("committed",arm,sel,flush=True)
    rows=[]
    for (arm,sel),rr in records.items():
        cohort_models=[v for v in records if v[1] in (sel,"initial")]
        mask=set.intersection(*[{(r["c"],r["i"]) for r in records[v] if r["ok"] and r["ref"]} for v in cohort_models])
        subset=[r for r in rr if (r["c"],r["i"]) in mask]
        rho=agg([r for r in subset if r["smooth"]],"rho")
        rows.append(dict(arm=arm,selection=sel,attempted=sum(r["attempted"] for r in rr),converged=sum(r["ok"] for r in rr),
                         paired=sum(r["ok"] and r["ref"] for r in rr),common=len(subset),
                         **agg(rr,"teacher_n_rel"),**agg(subset,"endpoint_n_rel","self_state_n_rel","u_rel","iterations"),**rho))
    csvout(run/"endpoint_metrics.csv",rows)
    writej(run/"complete.json",dict(models=len(variants),conditions=len(keys),endpoint_rows=len(rows),reference_valid=len(ns)))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE/"run01");main(ap.parse_args().out)
