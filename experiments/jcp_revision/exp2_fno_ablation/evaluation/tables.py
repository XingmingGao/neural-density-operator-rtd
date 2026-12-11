"""Tables from committed records; offline inference is separate from loop timing."""
import csv
import hashlib
import os
from collections import Counter
import core as C


def table(p,rows,fields=()):
    cols=list(dict.fromkeys([*fields,*(k for r in rows for k in r)]))
    t=p.with_suffix(".tmp")
    with t.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(t,p)


def stats(rows,key):
    vals=[r[key] for r in rows if r.get(key) is not None]
    return {key+"_N":len(vals),key+"_mean":float(C.np.mean(vals)) if vals else None,
            key+"_median":float(C.np.median(vals)) if vals else None}


def offline(model,net,name):
    """Apply published checkpoint to frozen test states, never for checkpoint selection."""
    import torch
    dest=model/"offline.json"
    if dest.exists():
        return
    p=C.RUN/"study/data/training/density_dataset_Nd.pt"
    probe=C.readj(C.HERE.parents[1]/"probe.json")["artifacts"]["dataset"]
    digest=C.sha(p)
    if digest!=probe["sha256"]:
        raise ValueError("offline dataset hash mismatch")
    d=torch.load(p,map_location="cpu",weights_only=False)
    ids=C.np.asarray(d["splits"]["test_idx"],dtype="<i8")
    case=C.np.asarray(d["case_id"])
    if len(ids)!=2075 or len(set(case[ids]))!=171 or any(set(case[ids])&set(case[d["splits"][k]]) for k in ("train_idx","val_idx")):
        raise ValueError("unexpected test partition")
    if net.stats!=d["stats"] or net.input_names!=d["input_names"]:
        raise ValueError("offline normalization mismatch")
    rows=[]
    with torch.no_grad():
        for j in range(0,len(ids),64):
            ix=ids[j:j+64]
            n=net.inverse(net.model(d["input"][ix].to(dtype=net.dtype))[:,0,:]).double().numpy()
            ref=d["n"][ix].double().numpy().reshape(len(ix),-1)
            if ref.shape!=n.shape:
                raise ValueError("offline density axes")
            for k,pred,target in zip(ix,n,ref):
                nr,charge=C.np.linalg.norm(target),abs(target.sum())
                finite=C.np.isfinite(pred).all() and C.np.isfinite(target).all()
                rows.append(dict(state=int(k),case=int(case[k]),finite=bool(finite),
                    density_rel=float(C.np.linalg.norm(pred-target)/nr) if finite and nr else None,
                    charge_error=float(abs(pred.sum()-target.sum())/charge) if finite and charge else None))
    table(model/"offline_states.csv",rows)
    C.writej(dest,dict(variant=name,dataset_sha256=digest,split_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        test_states=len(ids),test_cases=len(set(case[ids])),**stats(rows,"density_rel"),**stats(rows,"charge_error")))


def report(out,refs):
    methods=[(v,r) for v in C.MODELS for r in C.RULES]
    pool={k for k,r in refs.items() if r["converged"]}
    records={}
    full={}
    for v,r in methods:
        model=out/v/"full"
        data={}
        for c,i in C.GRID:
            p=C.point_path(model,r,c,i)
            data[c,i]=C.load(p)[0] if p.exists() else dict(c=c,i=i,status="not_run")
        records[v,r]=data
        full[v,r]=all(row["status"]!="not_run" for row in data.values())
    sets={m:{k for k,a in d.items() if a["status"]=="converged"} for m,d in records.items()}
    common=pool.intersection(*sets.values())
    same={r:pool.intersection(*(sets[v,r] for v in C.MODELS)) for r in C.RULES}
    details,summary,timing=[],[],[]
    for (v,r),data in records.items():
        p=out/v/"model.json"
        choice=C.readj(p).get("selection",{}) if p.exists() else {}
        success=sets[v,r]
        all_rows=list(data.values())
        count=Counter(a["status"] for a in all_rows)
        ok=[data[k] for k in sorted(success)]
        row=dict(variant=v,rule=r,**choice,planned=144,reference_pool=143,completed=sum(count.values())-count["not_run"],
                 attempted=144-count["not_reached"]-count["not_run"],converged=len(success),
                 paired_ref=len(success&pool),unreached=count["not_reached"],not_run=count["not_run"],
                 budget=count["budget"],other_failed=sum(n for k,n in count.items()
                 if k not in ("not_reached","not_run","budget","converged")),
                 success_within_2001=sum(a["updates"]<=2001 for a in ok))
        for typ in ("pre","post"):
            key="neg_"+typ+"_nodes"
            known=[a[key] for a in ok if a.get(key) is not None]
            row.update({key+"_available_endpoints":len(known),key+"_negative_endpoints":sum(n>0 for n in known),
                        key+"_count":sum(known) if known else None})
        summary.append(row)
        for k,a in data.items():
            details.append(dict(**a,variant=v,update_rule=r,ref_in_pool=k in pool,
                                paired=k in success&pool,
                                all8_intersection=(k in common) if all(full.values()) else None))
        scopes={"attempted":{k for k,a in data.items() if a["status"] not in ("not_reached","not_run")},
                "converged":success,"paired_ref143":success&pool,
                "all4_same_rule_ref143":same[r] if all(full[x,r] for x in C.MODELS) else None,
                "all8_ref143":common if all(full.values()) else None}
        for label,mask in scopes.items():
            sub=[data[k] for k in sorted(mask or ())]
            t=dict(variant=v,rule=r,**choice,cohort=label,cohort_ready=mask is not None,
                   N=len(sub) if mask is not None else None)
            for field in ("u_rel","e_J","updates","calls","t_loop_s"):
                t.update(stats(sub,field))
            timing.append(t)
    table(out/"points.csv",details)
    table(out/"convergence.csv",summary)
    table(out/"accuracy_timing.csv",timing)
    dr={}
    for v in C.MODELS:
        for site in ("reference",*C.RULES):
            for k in C.GRID:
                p=out/v/"full"/"diagnostics"/site/f"ef{k[0]}_b{k[1]:02}.json"
                dr[v,site,k]=C.readj(p) if p.exists() else dict(c=k[0],i=k[1],site=site,status="not_run")
    table(out/"diagnostic_sites.csv",[dict(**a,variant=v) for (v,_,_),a in dr.items()])
    def smooth(a):
        return a["status"]=="ok" and a["ad_status"] in ("smooth_transform","differentiable_at_site")
    shared_ref={k for k in pool if all(smooth(dr[v,"reference",k]) for v in C.MODELS)}
    shared_end={k for k in common if all(smooth(dr[v,r,k]) for v,r in methods)}
    diag=[]
    for v in C.MODELS:
        for site in ("reference",*C.RULES):
            for cohort,mask in [("all_sites",set(C.GRID)),("ref143",pool),
                                ("matched_smooth_ref143",shared_ref if site=="reference" else shared_end)]:
                sub=[dr[v,site,k] for k in sorted(mask)]
                good=[a for a in sub if smooth(a)]
                row=dict(variant=v,site=site,cohort=cohort,eligible=len(sub),smooth=len(good),
                         unavailable=sum(a["status"]!="ok" for a in sub),
                         subgradient_or_unknown=sum(a["status"]=="ok" and not smooth(a) for a in sub))
                for key in ("jac_rel_induced2","rho_paper_fixedpoint","rho_map"):
                    row.update(stats(good,key))
                diag.append(row)
    table(out/"jacobian_spectrum.csv",diag)
    table(out/"offline.csv",[C.readj(out/v/"offline.json") for v in C.MODELS if (out/v/"offline.json").exists()],
          ("variant","test_states","density_rel_mean","charge_error_mean"))
    entries=[]
    for p in sorted((out/"reference_cache").glob("*.npz")):
        m,_=C.load(p)
        entries.append(dict(c=m["identity"]["c"],i=m["identity"]["i"],path=p.relative_to(out).as_posix(),
                            sha256=C.sha(p)))
    C.writej(out/"reference_index.json",dict(entries=entries))
    C.writej(out/"coverage.json",dict(ref_pool=len(pool),full_scan_methods=sum(full.values()),
             all8_common=len(common) if all(full.values()) else None,
             ref_matrices=Counter(C.load(p)[0]["origin"] for p in (out/"reference_cache").glob("*.npz")),
             diagnostic_slots_committed=sum(a["status"]!="not_run" for a in dr.values()),
             all8_smooth_endpoint_common=len(shared_end),all4_smooth_reference_common=len(shared_ref)))
