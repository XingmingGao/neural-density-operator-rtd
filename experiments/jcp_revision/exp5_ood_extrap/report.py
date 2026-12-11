"""Rebuild tables and plots solely from committed records, including partial runs."""
import os
from collections import Counter

from design import (CAP, EFS, EV, METHODS, OUT, SCALE, SMOKE, archives, grid, indices, landmarks, load,
                    np, paired, path, readj, stratum, table)


def fmt(a):
    return "NA" if a is None else f"{a:.5g}"


def report():
    os.environ["MPLCONFIGDIR"] = str(OUT/"mplcache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arc = archives()
    cursor = readj(OUT/"active.json") if (OUT/"active.json").exists() else {}
    ledger = readj(OUT/"budget.json") if (OUT/"budget.json").exists() else {}
    plan = readj(OUT/"selection.json") if (OUT/"selection.json").exists() else []
    roles = {(c,i):"/".join(r) for c,i,r in plan}
    curves = {(c,m):np.full(indices(c).stop,np.nan) for c in range(6) for m in METHODS}
    for (c,i,m),r in arc.items():
        if r["ok"]:
            curves[c,m][i] = r["J"]*SCALE
    rows, detail, js = [], [], []
    for c,i in grid():
        row = dict(curve=c,ef_internal=EFS[c],ef_eV=EFS[c]/EV,bias_V=i/100,stratum=stratum(c,i),
                   paired=False,u_rel=None,n_rel=None,e_Q=None,e_J_c=None)
        endpoints = []
        for m in METHODS:
            saved = path(c,i,m).exists()
            interrupted = (cursor.get("stage"),cursor.get("c"),cursor.get("i"),cursor.get("method")) == ("solve",c,i,m)
            status = "interrupted_uncommitted" if interrupted else "not_run"
            r, a = load(path(c,i,m)) if saved else (dict(status=status,ok=False,cap=CAP),{})
            if not saved and interrupted:
                r["last_checkpoint_updates"] = cursor.get("progress")
            detail.append(dict(curve=c,bias_V=i/100,**{k:v for k,v in r.items() if k!="method"},method=m))
            endpoints.append((r,a))
            row[m+"_status"],row[m+"_A_cm2"] = r["status"],r.get("J_A_cm2")
            row[m+"_gap_history"] = r.get("gap")
            if r["ok"]:
                curves[c,m][i] = r["J_A_cm2"]
        metrics = paired(*endpoints,i)
        if metrics:
            row.update(paired=True,**metrics)
        row["jac_roles"] = roles.get((c,i))
        if path(c,i,"jac").exists():
            j = load(path(c,i,"jac"))[0]
            js.append(dict(curve=c,bias_V=i/100,stratum=stratum(c,i),roles=row["jac_roles"] or "smoke_pilot",**j))
        else:
            j = dict(status="selected_pending" if (c,i) in roles else ("not_selected" if plan else "selection_pending"))
            part=path(c,i,"columns")
            interrupted=(cursor.get("stage"),cursor.get("c"),cursor.get("i"))==("jac",c,i)
            if part.exists() or interrupted:
                j["status"]="interrupted_uncommitted"
            elif not plan and (c,i)==SMOKE[0]:
                j["status"]="smoke_pilot_pending"
            if (c,i) in roles or (c,i)==SMOKE[0] or interrupted:
                js.append(dict(curve=c,bias_V=i/100,stratum=stratum(c,i),roles=roles.get((c,i),"smoke_pilot"),**j,
                               completed_columns=load(part)[0]["cols"] if part.exists() else 0))
        row.update(jac_status=j["status"],actual=j.get("actual"),pred=j.get("pred"),vector_gap=j.get("vector_gap"))
        rows.append(row)
    table(OUT/"exp5_ood_metrics.csv",rows)
    table(OUT/"attempts.csv",detail)
    table(OUT/"theorem6.csv",js)
    summaries=[]
    for st in dict.fromkeys(r["stratum"] for r in rows):
        group=[r for r in rows if r["stratum"]==st]
        z=dict(stratum=st,planned=len(group),paired=sum(r["paired"] for r in group))
        for key in ("u_rel","n_rel","e_Q","e_J_c","vector_gap"):
            vals=[r[key] for r in group if r[key] is not None]
            z.update({key+"_N":len(vals),key+"_mean":float(np.mean(vals)) if vals else None,
                      key+"_median":float(np.median(vals)) if vals else None,
                      key+"_p90":float(np.percentile(vals,90)) if vals else None})
        summaries.append(z)
    table(OUT/"strata.csv",summaries)
    fom,coverage=[],[]
    fig,axs=plt.subplots(2,3,figsize=(10,5.6),layout="constrained")
    for c,ax in enumerate(axs.flat):
        entry=dict(curve=c,ef_eV=EFS[c]/EV)
        for m,style in zip(METHODS,("-",".--")):
            y=curves[c,m]
            lm=landmarks(y)
            p,v=lm["peak"],lm["valley"]
            qualified=lm["status"] in ("ok","isolated_gap")
            entry.update({m+"_window_status":lm["status"],m+"_finite_points":int(np.isfinite(y).sum()),
                          m+"_observed_Vp":p/100 if p is not None else None,
                          m+"_observed_Jp_A_cm2":y[p] if p is not None else None,
                          m+"_observed_Vv":v/100 if v is not None else None,m+"_window_PVCR":lm["pvcr"],
                          m+"_qualified_PVCR":lm["pvcr"] if qualified else None})
            ax.plot(np.arange(len(y))/100,y,style,ms=3,lw=1.15,label=m)
        # Peak can be resolved even when a post-peak valley falls on the window boundary.
        valid=all(entry[m+"_window_status"] in ("ok","isolated_gap","valley_at_window_edge") for m in METHODS)
        if valid:
            valid=all(np.isfinite(curves[c,other][round(entry[m+"_observed_Vp"]*100)])
                      for m,other in (METHODS,METHODS[::-1]))
        entry["delta_Vp_V"]=entry["FNO_observed_Vp"]-entry["TMM_observed_Vp"] if valid else None
        entry["delta_Jp_relative"]=(entry["FNO_observed_Jp_A_cm2"]/entry["TMM_observed_Jp_A_cm2"]-1
                                    if valid and entry["TMM_observed_Jp_A_cm2"] else None)
        valley_ok=valid and all(entry[m+"_qualified_PVCR"] for m in METHODS)
        if valley_ok:
            valley_ok=all(np.isfinite(curves[c,other][round(entry[m+"_observed_Vv"]*100)])
                          for m,other in (METHODS,METHODS[::-1]))
        entry["delta_PVCR_relative"]=(entry["FNO_qualified_PVCR"]/entry["TMM_qualified_PVCR"]-1
                                      if valley_ok else None)
        fom.append(entry)
        if plan:
            obs=landmarks(curves[c,"TMM"])
            for role,loc in (("pre_peak",None),("observed_peak",obs["peak"]),
                             ("observed_post_peak_min",obs["valley"]),("far_endpoint",indices(c)[-1])):
                targets=[i for k,i,rs in plan if k==c and role in rs]
                note="selected"
                if not targets:
                    if loc is not None and loc not in indices(c):
                        note="outside_new_interval"
                    elif role=="pre_peak" and obs["peak"] is not None and obs["peak"]<=indices(c)[0]:
                        note="outside_new_interval"
                    else:
                        note="unresolved_or_missing_reference"
                for i in targets or [None]:
                    coverage.append(dict(curve=c,role=role,full_window_TMM_status=obs["status"],
                                         observed_index=loc,selection=note,selected_index=i,
                                         diagnostic_status=next((r["status"] for r in js if i is not None
                                             and r["curve"]==c and r["bias_V"]==i/100),None)))
        if c<4:
            ax.axvspan(.355,.405,color="#bdd8ca",alpha=.30)
            ax.axvspan(.405,.45,color="#d9c6a2",alpha=.35)
        ax.set(title=f"Ef = {EFS[c]/EV:.5f} eV",xlabel="Bias (V)",ylabel="J (A/cm$^2$)")
        ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    axs.flat[0].legend(frameon=False)
    fig.savefig(OUT/"exp5_ood_iv.png",dpi=160)
    plt.close(fig)
    table(OUT/"curve_metrics.csv",fom)
    if coverage:
        table(OUT/"jac_landmark_coverage.csv",coverage)
    fig,ax=plt.subplots(figsize=(5.1,4.3),layout="constrained")
    coords=[]
    for st in dict.fromkeys(r["stratum"] for r in rows):
        pairs=[(r["actual"],r["pred"]) for r in js if r["stratum"]==st and r["status"]=="ok"
               and r["actual"]>0 and r["pred"]>0]
        if pairs:
            x,y=zip(*pairs)
            ax.scatter(x,y,label=st,s=23)
            coords+=list(x)+list(y)
    if coords:
        line=[min(coords)*.9,max(coords)*1.1]
        ax.plot(line,line,":",color=".4")
        ax.set(xscale="log",yscale="log")
        ax.legend(frameon=False,fontsize=8)
    else:
        ax.text(.5,.5,"No resolved Jacobian pairs",ha="center",transform=ax.transAxes)
    ax.set(xlabel="True endpoint error (2-norm)",ylabel="First-order prediction (2-norm)")
    fig.savefig(OUT/"exp5_ood_theorem6.png",dpi=160)
    plt.close(fig)
    states=Counter(r["status"] for r in detail)
    gaps=[r["vector_gap"] for r in js if r.get("vector_gap") is not None]
    lines=["# Task 5: fixed-temperature extrapolation", "",
           f"Budget: {ledger.get('limit_s',1800)} s cumulative; last supervisor status: {ledger.get('status','unknown')}.",
           f"Planned: 112 new conditions. Paired: {sum(r['paired'] for r in rows)}/112. Method-point counts: {dict(states)}.",
           f"Jacobian design: {len(plan)}/30 slots frozen. Diagnostic statuses: {dict(Counter(r['status'] for r in js))}.",
           f"Resolved vector-gap median: {fmt(np.median(gaps) if gaps else None)} (N={len(gaps)}).",
           "", "| Stratum | Paired/planned | Median U RelL2 | Median e_Q | Mean nonzero-bias e_J,c |",
           "|---|---:|---:|---:|---:|"]
    for z in summaries:
        lines.append(f"| {z['stratum']} | {z['paired']}/{z['planned']} | {fmt(z['u_rel_median'])} | "
                     f"{fmt(z['e_Q_median'])} | {fmt(z['e_J_c_mean'])} |")
    lines+=["","300 K; frozen FNO, no retraining. Blank values are unavailable, not zero.",
            "Archives (0..35) enter the four extended I-V windows but not the 112-point error denominator.",
            "Peak = largest finite positive-bias current in the full scan; valley = subsequent window minimum.",
            "Window extrema from incomplete curves are observational; edge extrema do not establish a physical peak/valley.",
            "Jacobian landmarks use the entire TMM scan, before inspecting FNO success. A peak below 0.36 V",
            "is outside the extension stratum: no extension sample is labeled peak/pre-peak in its place.",
            "Colored I-V bands denote added in-training biases and strict bias extrapolation. Data gaps break lines.",
            "e_Q compares summed endpoint densities; e_J,c excludes zero bias. No denominator imputation.",
            "The theorem statistic uses the actual interior vector difference, not a difference of norms.",
            "Noise-floor, unpaired, budget-limited and incomplete slots do not support a conclusion on linearization.",
            "See curve_metrics.csv for observed/qualified extrema, attempts.csv for branch histories,",
            "theorem6.csv for frozen slots and reference-residual diagnostics, and budget.json for final timing."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__=="__main__":
    report()
