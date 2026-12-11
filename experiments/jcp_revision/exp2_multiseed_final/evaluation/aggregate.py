"""Audit denominators and produce separate seed, selector and timing cohorts."""
import os
from collections import Counter
import domain as E
from domain import C,np


def sum_time(data,keys):
    vals=[data[k].get("t_loop_s") for k in keys]
    if not vals or any(x is None or not np.isfinite(x) or x<=0 for x in vals):
        return None
    return float(sum(vals))


def div(a,b):
    return a/b if a is not None and b else None


def stats(vals,op="mean"):
    vals=[x for x in vals if x is not None]
    return float(getattr(np,op)(vals)) if vals else None


def reduction(data,base,keys):
    if base is None or not keys:
        return None,0
    match=[k for k in keys if base[k]["status"]==data[k]["status"]=="converged"]
    ratio=div(sum(data[k]["updates"] for k in match),sum(base[k]["updates"] for k in match))
    return 100*(1-ratio) if ratio is not None else None,len(match)


def load_scan(folder,rule,tmm=False):
    result={}
    for c,i in C.GRID:
        p=C.point_path(folder,rule,c,i)
        r,a=C.load(p)
        if (r["c"],r["i"],r["rule"])!=(c,i,rule):
            raise RuntimeError("unordered or inconsistent point record")
        if r["status"]=="converged":
            if not (r["calls"]==r["updates"]+1 and r["endpoint_step_V"]<C.TOL and np.isfinite(a["u"]).all()):
                raise RuntimeError("uncertified endpoint")
        if r["status"]=="budget" and r["updates"]!=C.CAP[rule]:
            raise RuntimeError("invalid budget record")
        r=dict(r)
        if not tmm:
            d=C.readj(folder/"rho"/rule/f"ef{c}_b{i:02}.json")
            if d["status"]=="ok" and d["u_sha256"]!=C.ahash(a["u"]):
                raise RuntimeError("rho is not at this endpoint")
            r.update(rho_status=d["status"],ad_status=d.get("ad_status"),rho_source=d["source"],
                     rho_map=d.get("rho_map"),rho_paper=d.get("rho_paper_fixedpoint"))
        result[c,i]=r
    return result


def format_number(v):
    return "NA" if v is None else f"{v:.4g}"


def finish(rows):
    table=E.module("stage21_tables",E.PREV/"tables.py").table
    out=E.OUT
    refs=C.references()
    tmm=load_scan(out/"full/TMM","aa_aitken",True)
    trpool={k for k in C.GRID if refs[k]["converged"] and tmm[k]["status"]=="converged"}
    tmm_all=sum_time(tmm,C.GRID)
    table(out/"tmm_attempts.csv",list(tmm.values()))
    ts=dict(attempts=len(tmm),states=dict(Counter(r["status"] for r in tmm.values())),
            archival_paper_reference_N=sum(bool(r["converged"]) for r in refs.values()),fresh_and_paper_N=len(trpool),
            all144_time_s=tmm_all,reference_pairs_time_s=sum_time(tmm,sorted(trpool)),
            ef1_bias013=tmm[1,13])
    C.writej(out/"tmm_reference.json",ts)
    ready=[r for r in rows if r["status"]=="ready"]
    lookup={(r["name"],r["seed"],r["criterion"]):r for r in ready}
    unique=[r for r in ready if r["measured_as"]==r["id"]]
    scans={}
    points=[]
    for r in unique:
        for rule in C.RULES:
            d=load_scan(out/"full"/r["id"],rule)
            scans[r["id"],rule]=d
            for k,s in d.items():
                archival=refs[k]
                if s["status"]=="converged" and archival["converged"] and k[1]:
                    np.testing.assert_allclose(s["e_J"],abs(s["J_raw"]/archival["J"]-1),atol=1e-14)
                if s["status"]=="converged" and tmm[k]["status"]=="converged":
                    _,a=C.load(C.point_path(out/"full"/r["id"],rule,*k))
                    _,b=C.load(C.point_path(out/"full/TMM","aa_aitken",*k))
                    s["u_rel_fresh_TMM"]=float(np.linalg.norm(a["u"]-b["u"])/np.linalg.norm(b["u"]))
                    s["eJ_fresh_TMM"]=div(abs(s["J_raw"]-tmm[k]["J_raw"]),abs(tmm[k]["J_raw"])) if k[1] else None
                points.append(dict(s,variant=r["name"],seed=r["seed"],measured_criterion=r["criterion"]))
    table(out/"scanned_points.csv",points)
    common=trpool.copy()
    for r in ready:
        if r["name"]!="C_REPLAY":
            for rule in C.RULES:
                common&={k for k,x in scans[r["measured_as"],rule].items() if x["status"]=="converged"}
    ident=[]
    seedrows=[]
    for r in rows:
        v,seed,sel=r["name"],r["seed"],r["criterion"]
        tag=dict(variant=v,seed=seed,selection=E.STUDY[sel],criterion=sel,model=r["id"],status=r["status"],
                 measured_as=r.get("measured_as"),epoch_one_based=r.get("epoch_one_based"),
                 reason=r.get("reason"),origin=r.get("origin"),checkpoint=r.get("checkpoint"),
                 checkpoint_sha256=r.get("sha256"))
        ident.append(tag)
        if r["status"]!="ready":
            continue
        f=C.readj(out/"full"/r["measured_as"]/"offline.json")
        if (f["test_states"]!=2075 or f["test_cases"]!=171 or f["split_sha256"]!=r["split_hashes"]["test"]
                or f["dataset_sha256"]!=r["dataset_sha256"]):
            raise RuntimeError("offline split/units/deployment mismatch")
        base=lookup.get(("BASELINE",seed,sel))
        for rule in C.RULES:
            ss=scans[r["measured_as"],rule]
            bb=scans[base["measured_as"],rule] if base else None
            success={k for k,x in ss.items() if x["status"]=="converged"}
            paired=trpool&success
            ownall=sum_time(ss,C.GRID)
            ownrho=[ss[k]["rho_map"] for k in sorted(success) if ss[k]["rho_status"]=="ok" and
                    ss[k]["ad_status"] in ("differentiable_at_site","smooth_transform")]
            for cohort,ks in (("own_reference_pairs",paired),("common_benchmark",common&paired)):
                keys=sorted(ks)
                dt,ds=sum_time(tmm,keys),sum_time(ss,keys)
                sub=[ss[k] for k in keys]
                gains,bn=reduction(ss,bb,keys)
                smooth=[x for x in sub if x["rho_status"]=="ok" and x["ad_status"] in
                        ("differentiable_at_site","smooth_transform")]
                pre=[ss[k]["neg_pre_nodes"] for k in success if ss[k].get("neg_pre_nodes") is not None]
                post=[ss[k]["neg_post_nodes"] for k in success if ss[k].get("neg_post_nodes") is not None]
                cur=[x["e_J"] for x in sub if x.get("e_J") is not None]
                seedrows.append(dict(**tag,rule=rule,cohort=cohort,planned=144,
                    converged=len(success),unreached=sum(x["status"]=="not_reached" for x in ss.values()),
                    N=len(keys),eJ_N=len(cur),baseline_id=base["id"] if base else None,matched_step_N=bn,
                    offline_N=f["test_states"],offline_density=f["density_rel_mean"],offline_charge=f["charge_error_mean"],
                    mean_U=stats([x["u_rel"] for x in sub]),median_U=stats([x["u_rel"] for x in sub],"median"),
                    mean_eJ=stats(cur),mean_U_fresh_TMM=stats([x.get("u_rel_fresh_TMM") for x in sub]),
                    mean_eJ_fresh_TMM=stats([x.get("eJ_fresh_TMM") for x in sub]),
                    mean_updates=stats([x["updates"] for x in sub]),reduction_pct=gains,
                    pair_solver_s=ds,pair_TMM_s=dt,pair_speedup=div(dt,ds),
                    all144_solver_s=ownall,all144_TMM_s=tmm_all,all144_cost_ratio=div(tmm_all,ownall),
                    mean_updates_all_converged=stats([ss[k]["updates"] for k in sorted(success)]),
                    rho_all_converged_N=len(ownrho),median_rho_all_converged=stats(ownrho,"median"),
                    pre_negative_endpoints=sum(x>0 for x in pre) if pre else None,
                    pre_negative_nodes=sum(pre) if pre else None,pre_available=len(pre),
                    post_negative_endpoints=sum(x>0 for x in post) if post else None,
                    post_negative_nodes=sum(post) if post else None,post_available=len(post),
                    rho_N=len(smooth),median_rho=stats([x["rho_map"] for x in smooth],"median"),
                    median_paper_rho=stats([x["rho_paper"] for x in smooth],"median")))
    table(out/"checkpoint_catalog.csv",ident)
    table(out/"seed_metrics.csv",seedrows)
    grouped=[]
    numeric=("offline_density","offline_charge","mean_U","median_U","mean_eJ","mean_updates","reduction_pct",
             "pair_solver_s","pair_TMM_s","pair_speedup","all144_solver_s","all144_TMM_s","all144_cost_ratio",
             "pre_negative_endpoints","pre_negative_nodes","post_negative_endpoints","median_rho","median_paper_rho",
             "mean_updates_all_converged","median_rho_all_converged")
    for sel in E.SELECT:
        pairedseeds={s for s in E.SEEDS if all((v,s,sel) in lookup for v in E.VARIANTS)}
        for rule in C.RULES:
            for v in (*E.VARIANTS,"C_REPLAY"):
                for group in ("available_seeds","matched_three_way_seeds"):
                    rr=[x for x in seedrows if x["cohort"]=="common_benchmark" and x["variant"]==v and
                        x["criterion"]==sel and x["rule"]==rule and (group=="available_seeds" or
                        (x["seed"] in pairedseeds and v!="C_REPLAY"))]
                    if not rr:
                        continue
                    z=dict(variant=v,selection=E.STUDY[sel],rule=rule,seed_cohort=group,
                           seeds=",".join(str(x["seed"]) for x in rr),seed_N=len(rr),
                           case_N_min=min(x["N"] for x in rr),case_N_max=max(x["N"] for x in rr),
                           current_N_min=min(x["eJ_N"] for x in rr),current_N_max=max(x["eJ_N"] for x in rr))
                    for key in numeric:
                        vv=[x[key] for x in rr if x[key] is not None]
                        z.update({key+"_seed_N":len(vv),key+"_mean":stats(vv),key+"_min":min(vv) if vv else None,
                                  key+"_max":max(vv) if vv else None})
                    grouped.append(z)
    table(out/"multiseed_summary.csv",grouped)
    rho_sources=Counter(x.get("rho_source") for x in points)
    lines=["# Stage 3, step 1: multi-seed evaluation","",
        f"Fresh TMM AA+Aitken: {ts['states']}, {format_number(tmm_all)} s for all 144 attempts. "
        f"At Ef index 1, 0.13 V: {tmm[1,13]['status']}, {tmm[1,13].get('calls','NA')} calls, {format_number(tmm[1,13].get('t_loop_s'))} s.",
        f"Paper/fresh TMM intersection {len(trpool)}. Common successful benchmark sites: {len(common)}, "
        f"positive-bias sites: {sum(i!=0 for c,i in common)}. No TMM Jacobians were constructed.",
        f"Unique measured surrogate deployments: {len(unique)}. Rho provenance on unique endpoints: {dict(rho_sources)}.",
        "", "Within-seed means first; the entries below are means across matched seeds, with observed seed ranges. "
        "See multiseed_summary.csv for all means, ranges and metric-specific seed counts.",
        "", "| Selector | Seeds | Variant | Rule | Updates | Reduction vs same-seed baseline (%) | Mean U RelL2 (%) | eJ (%) | Median endpoint rho | Speedup, paired / all attempts |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def display(z):
        def show(k,scale=1):
            a,b,c=[z[k+"_"+x] for x in ("mean","min","max")]
            return "NA" if a is None else f"{a*scale:.4g} [{b*scale:.4g}, {c*scale:.4g}]"
        return show
    for z in grouped:
        if z["seed_cohort"]!="matched_three_way_seeds": continue
        show=display(z)
        lines.append(f"| {z['selection']} | {z['seeds']} | {z['variant']} | {z['rule']} | {show('mean_updates')} | "
                     f"{show('reduction_pct')} | {show('mean_U',100)} | {show('mean_eJ',100)} | {show('median_rho')} | "
                     f"{show('pair_speedup')} / {show('all144_cost_ratio')} |")
    lines+=["","## Offline, negative endpoints and time","",
            "The relative offline metrics are percentages. Pre-negative counts are numbers of converged endpoints "
            "with at least one negative node before any final projection; AC is the native smooth output.",
            "", "| Selector | Seeds | Variant | Rule | Density (%) | Charge (%) | Pre-negative endpoints | Paired loop s | All-attempt loop s |",
            "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for z in grouped:
        if z["seed_cohort"]!="matched_three_way_seeds": continue
        show=display(z)
        lines.append(f"| {z['selection']} | {z['seeds']} | {z['variant']} | {z['rule']} | "
                     f"{show('offline_density',100)} | {show('offline_charge',100)} | {show('pre_negative_endpoints')} | "
                     f"{show('pair_solver_s')} | {show('all144_solver_s')} |")
    lines+=["","## Seed 50 selections","",
            "| Model | Selector | Epoch (1-based) | Rule | Updates | Mean U (%) | eJ (%) | Pre-negative | Median rho |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in seedrows:
        if r["seed"]==50 and r["cohort"]=="common_benchmark":
            val=lambda k,sc=1:format_number(r[k]*sc if r[k] is not None else None)
            lines.append(f"| {r['variant']} | {r['criterion']} | {r['epoch_one_based']} | {r['rule']} | "
                         f"{val('mean_updates')} | {val('mean_U',100)} | {val('mean_eJ',100)} | "
                         f"{r['pre_negative_endpoints']} | {val('median_rho')} |")
    lines+=["","## Accounting","",
            "Val loss is primary. Val physical RelL2 is a separate sensitivity analysis. Missing or replay-only checkpoints "
            "are never substituted. A shared measurement ID means identical weights and transform for two selectors, not an additional seed.",
            "TMM and neural totals are sums of self-consistent loop times only. Paired speedup excludes any unpaired point "
            "from both numerator and denominator. All-attempt cost ratio includes the 0.13 V attempt; it does not claim all 144 TMM solves converged.",
            "Percent reductions compare update sums over identical sites with the baseline of the same seed and selection. "
            "No archival wall times or speedups are reused. Negative endpoints refer to all converged cases; "
            "AC's native smooth inverse has no final projection. Rho is at each surrogate's own endpoint, "
            "for the specified one-state half-step, never a derivative of the history-dependent AA algorithm.",
            "Unavailable entries: "+str([(r["id"],r.get("reason")) for r in rows if r["status"]!="ready"])]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    C.writej(out/"COMPLETE.json",dict(unique_surrogates=len(unique),catalog_rows=len(rows),
             common_N=len(common),nonzero_N=sum(i!=0 for c,i in common),rho_sources=dict(rho_sources),
             endpoints_scanned=len(points),tmm_all_s=tmm_all,
             outputs={p:C.sha(out/p) for p in ("seed_metrics.csv","multiseed_summary.csv","tmm_attempts.csv",
                     "scanned_points.csv","checkpoint_catalog.csv","report.md")}))


if __name__=="__main__":
    finish(C.readj(E.OUT/"protocol.json")["catalog"])
