"""Same-batch summaries. No solver, historical timings, or physics imports."""
import csv

import numpy as np
from engine import A, B, NA


def write_csv(path, rows):
    with path.open("x",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stat(rows,key,fn=np.mean):
    v = [r[key] for r in rows if np.isfinite(r[key])]
    return float(fn(v)) if v else NA


def summarize(rows):
    by = {m:{(r["level"],r["idx"]):r for r in rows if r["method"]==m} for m in A+B}
    base = by["baseline"]
    common = set.intersection(*[{k for k,r in by[m].items() if r["strict"]} for m in A])
    # One reference-valid population for both axes of every plotted method.
    plotset = set.intersection(*[{k for k,r in by[m].items()
                                 if r["output_ok"] and np.isfinite(r["u_rel"])} for m in A+B])
    def speed(d,keys):
        den = sum(d[k]["seconds"] for k in keys)
        return sum(base[k]["seconds"] for k in keys)/den if den else NA
    result = []
    for m,d in by.items():
        allr = list(d.values())
        valid = [r for r in allr if r["output_ok"] and np.isfinite(r["u_rel"])]
        paired = {k for k,r in d.items() if r["strict"] and base[k]["strict"]}
        plotrows = [d[k] for k in sorted(plotset)]
        vals = dict(method=m, conditions=len(d), attempted=sum(r["status"]!="no_start" for r in allr),
                    outputs=sum(r["output_ok"] for r in allr), certified=sum(r["strict"] for r in allr),
                    paired_ref=len(valid), current_n=sum(np.isfinite(r["e_J_c"]) for r in valid),
                    fno_inputs=sum(r["fno_inputs"] for r in allr),
                    tmm_updates=sum(r["tmm_steps"] for r in allr),tmm_loop=sum(r["tmm_loop"] for r in allr),
                    cert_tmm=sum(r["cert_tmm"] for r in allr),
                    tmm_with_cert=sum(r["tmm_with_cert"] for r in allr),
                    seconds=sum(r["seconds"] for r in allr),cert_seconds=sum(r["cert_seconds"] for r in allr),
                    seconds_with_cert=sum(r["seconds_with_cert"] for r in allr),
                    U_RelL2_mean=stat(valid,"u_rel"), U_RelL2_median=stat(valid,"u_rel",np.median),
                    e_J_c_mean=stat(valid,"e_J_c"), e_Q_tmm_mean=stat(valid,"e_Q_tmm"),
                    conventional_r_median=stat(valid,"conventional_r",np.median),
                    algebraic_inf_median=stat(valid,"algebraic_inf",np.median),
                    switch_slow_mean=stat(allr,"slow_fraction"),
                    switch_slow_n=sum(np.isfinite(r["slow_fraction"]) for r in allr),
                    plot_common_n=len(plotrows), plot_seconds_mean=stat(plotrows,"seconds"),
                    plot_U_RelL2_mean=stat(plotrows,"u_rel"))
        if m in A:
            all_started = all(d[k]["status"]!="no_start" and base[k]["status"]!="no_start" for k in d)
            vals.update(tau=allr[0]["tau"],fallback_points=sum(r["fallback"] for r in allr),
                        joint_success_n=len(paired),speedup_joint=speed(d,paired),
                        common_success_n=len(common),speedup_common=speed(d,common),
                        all_attempted_speedup=speed(d,d) if all_started else NA)
        else:
            vals.update(K=allr[0]["K"],extra_correction_seconds=sum(r["correction_seconds"] for r in allr),
                        time_fraction_of_TMM_common_plotset=(1/speed(d,plotset) if plotset else NA),
                        r_K_over_r_0_median=stat(valid,"r_ratio_to_pure",np.median),
                        algebraic_K_over_0_median=stat(valid,"algebraic_ratio_to_pure",np.median))
        result.append(vals)
    return result


def iv_features(rows):
    def metrics(j):
        if np.isnan(j[1:]).sum()>1:
            return NA,NA,NA
        p = int(np.nanargmax(j[1:]))+1
        v = p+int(np.nanargmin(j[p:]))
        return p/100,v/100,j[p]/j[v] if j[v]!=0 else NA
    result = []
    for m in A+B:
        for l in sorted({r["level"] for r in rows}):
            data = sorted((r for r in rows if r["method"]==m and r["level"]==l),key=lambda r:r["idx"])
            if len(data)!=36:
                continue
            vp,vv,pvcr = metrics(np.array([r["current"] for r in data]))
            rp,rv,rr = metrics(np.array([r["ref_current"] for r in data]))
            result.append(dict(level=l,method=m,Vp=vp,Vv=vv,PVCR=pvcr,ref_Vp=rp,ref_Vv=rv,
                               ref_PVCR=rr,delta_Vp=vp-rp,PVCR_rel=pvcr/rr-1 if rr else NA))
    return result


def report(rows,out):
    import matplotlib.pyplot as plt
    stats = summarize(rows)
    write_csv(out/"table_3A.csv",stats[:len(A)])
    write_csv(out/"table_3B.csv",stats[len(A):])
    iv = iv_features(rows)
    if iv:
        write_csv(out/"iv_features.csv",iv)
    fig, ax = plt.subplots(figsize=(8.2,4.2),layout="constrained")
    for group,marker,palette in ((stats[:len(A)],"o","viridis"),(stats[len(A):],"s","autumn")):
        xy = []
        for n,r in enumerate(group):
            x,y = r["plot_seconds_mean"],r["plot_U_RelL2_mean"]
            if np.isfinite(x+y):
                xy.append((x,y))
            ax.scatter(x,y,c=[plt.get_cmap(palette)(.14+.70*n/max(1,len(group)-1))],
                       marker=marker,edgecolors="black",linewidths=.5,
                       label=r["method"])
        front = []
        for x,y in sorted(xy):
            if not front or y<front[-1][1]:
                front.append((x,y))
        if front:
            ax.plot(*zip(*front),lw=1,alpha=.5,color="0.3")
    ax.set(xlabel="Mean solver time per point (s; endpoint check excluded)",
           ylabel="Mean relative potential error",title=f"Common reference-valid points: {stats[0]['plot_common_n']}")
    ax.set_yscale("symlog",linthresh=1e-10)
    ax.grid(alpha=.2)
    ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
    fig.savefig(out/"exp3_pareto_plot.png",dpi=180)
    plt.close(fig)
