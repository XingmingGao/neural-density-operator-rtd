"""Report measured values only. No imputation of missing endpoints."""
import csv
import itertools
import statistics as st

from closed_loop import csv_out
from design import EPOCHS, MODELS, ORIGINAL_EPOCHS, archive, read


def mean(xs):
    return st.mean(xs) if xs else None


def order(a,b,high=False):
    if a is None or b is None:
        return "undefined"
    if a==b:
        return "tie"
    return "left" if ((a>b) if high else (a<b)) else "right"


def finish(out,runs,offline):
    import matplotlib.pyplot as plt
    import numpy as np

    csv_out(out/"closed_loop.csv",[r for rr in runs.values() for r in rr])
    arms = [k for k in runs if k!="conventional"]
    common = set.intersection(*[{(r["Ef"],r["idx"]) for r in runs[a] if r["paired"]} for a in arms])
    common_j = set.intersection(*[{(r["Ef"],r["idx"]) for r in runs[a] if r["current_valid"]} for a in arms])
    summary = []
    for arm,rows in runs.items():
        if len(rows)!=144 or sum(r["reference_valid"] for r in rows)!=143:
            raise ValueError("incomplete population")
        states = ("converged","budget","nonfinite","not_reached","other_failure")
        counts = {s:sum(r["status"]==s for r in rows) for s in states}
        if sum(counts.values())!=144:
            raise ValueError("unclassified slots")
        attempted = [r for r in rows if r["calls"] is not None]
        t = sum(r["loop_s"] for r in attempted)
        wall = sum(r["ef_wall_s_first_row"] or 0 for r in rows)
        stats = dict(planned=144,reference_valid=143,**counts,attempted=len(attempted),
                     current_nonfinite=sum(r["current_nonfinite"] for r in rows),
                     archive_mismatches=sum(r["archive_replay"] is False for r in rows)
                     if arm=="conventional" or arm.endswith("_original") else None,
                     loop_s=t,scan_wall_s=wall,attempted_per_wall_s=len(attempted)/wall,
                     converged_per_wall_s=counts["converged"]/wall,updates_per_loop_s=sum(r["updates"] for r in attempted)/t)
        for cohort in ("own_pairs","common_four"):
            q = [r for r in rows if r["paired"] and (cohort=="own_pairs" or (r["Ef"],r["idx"]) in common)]
            z = [r for r in q if r["current_valid"] and (cohort=="own_pairs" or (r["Ef"],r["idx"]) in common_j)]
            for k,v in dict(n=len(q),current_n=len(z),u_rel=mean([r["u_rel"] for r in q]),
                             n_last_rel=mean([r["n_last_rel"] for r in q]),
                             current_abs_rel=mean([r["current_abs_rel"] for r in z]),
                             mean_updates=mean([r["updates"] for r in q]),
                             mean_calls=mean([r["calls"] for r in q]),
                             mean_loop_s=mean([r["loop_s"] for r in q])).items():
                stats[cohort+"_"+k]=v
        summary.append(dict(arm=arm,**stats))
    csv_out(out/"closed_summary.csv",summary)
    off = {(r["arm"],r["split"]):r["physical_rel_l2"] for r in offline}
    ranks = []
    for left,right in itertools.combinations(arms,2):
        pair = list(zip(runs[left],runs[right],strict=True))
        if any((a["Ef"],a["idx"])!=(b["Ef"],b["idx"]) for a,b in pair):
            raise ValueError("unmatched rank comparison")
        for metric,mask,high in (("converged",None,True),("u_rel","paired",False),
                                 ("current_abs_rel","current_valid",False)):
            cohort = [(a,b) for a,b in pair if not mask or (a[mask] and b[mask])]
            fn = sum if high else mean
            a,b = (fn([p[i][metric] for p in cohort]) for i in (0,1))
            win = order(a,b,high)
            for split in ("val","test"):
                x,y = off[left,split],off[right,split]
                ow = order(x,y)
                verdict = ("undefined" if win=="undefined" else "tie" if "tie" in (ow,win)
                           else "agree" if ow==win else "reverse")
                ranks.append(dict(left=left,right=right,split=split,offline_left=x,offline_right=y,
                                  offline_winner=ow,closed_metric=metric,matched_n=len(cohort),
                                  closed_left=a,closed_right=b,closed_winner=win,comparison=verdict))
    csv_out(out/"rank_pairs.csv",ranks)
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    curve_rows = []
    for m,axrow in zip(MODELS,axes):
        old = read(archive(m,"history.json"))
        with (out/m/"curve.csv").open(encoding="utf8",newline="") as f:
            new = list(csv.DictReader(f))
        if len(new)!=EPOCHS or len(old)!=ORIGINAL_EPOCHS[m]:
            raise ValueError("incomplete learning curve")
        for mode,points,style in (("original",old,"--"),("cosine",new,"-")):
            curve = []
            for i,r in enumerate(points):
                ep = int(r["epoch"] if mode=="original" else r["epoch0"])
                if ep!=i:
                    raise ValueError("missing curve epoch")
                flat = {s+"_"+k:float(r[s][k] if mode=="original" else r[s+"_"+k])
                        for s in ("train","val") for k in ("total","rel_n_phys")}
                curve.append(dict(model=m,regime=mode,epoch1=ep+1,**flat))
            curve_rows.extend(curve)
            for axis,k,title in zip(axrow,("total","rel_n_phys"),("objective","density RelL2")):
                for s,color in (("train","#177064"),("val","#a44235")):
                    axis.semilogy([r["epoch1"] for r in curve],[r[s+"_"+k] for r in curve],
                                  style,color=color,lw=0.9,label=f"{mode} {s}")
                axis.set(title=m.upper()+" | "+title,xlabel="Epoch")
        axrow[0].legend(fontsize=8)
    csv_out(out/"learning_curves.csv",curve_rows)
    fig.savefig(out/"learning_curves.png",dpi=165)
    plt.close(fig)
    fig,axs = plt.subplots(1,4,figsize=(14,4),layout="constrained")
    for ax,k,title in zip(axs,("offline","converged","common_four_u_rel","common_four_current_abs_rel"),
                          ("Test density RelL2","Stopped / 144","Potential RelL2","Abs. current rel. error")):
        vals = [off[a,"test"] if k=="offline" else next(r[k] for r in summary if r["arm"]==a) for a in arms]
        ax.bar(range(len(arms)),[np.nan if v is None else v for v in vals],color=["#476e83" if "original" in a else "#b06037" for a in arms])
        ax.set_xticks(range(len(arms)),[a.replace("_","\n") for a in arms],fontsize=8)
        ax.set_title(title)
        if k.startswith("common"):
            ax.set_xlabel(f"Common sites: n={len(common_j if 'current' in k else common)}")
    fig.savefig(out/"comparison.png",dpi=165)
    plt.close(fig)
    text = ["# 第三批：2000 epochs 与 cosine 的联合干预","",
            "本次比较同时改变训练预算与学习率轨迹，不能分离两者的因果贡献。每模型仅一个原始种子。","",
            "|方案|停止/144|有效电势对|有效电流对|测试密度 RelL2|",
            "|---|---:|---:|---:|---:|"]
    for r in summary:
        a = r["arm"]
        val = f"{off[a,'test']:.6g}" if a in arms else "不适用"
        text.append(f"|{a}|{r['converged']}|{r['own_pairs_n']}|{r['own_pairs_current_n']}|{val}|")
    text.extend(["","相对传统参考的电势、电流误差分开统计。未到达不算收敛；电流排除零偏压。",
                 "下表比较测试集物理密度 RelL2 的排序与闭环排序：agree 同序，reverse 反序，tie 并列，undefined 无有效对。","",
                 "|左 / 右|闭环指标|匹配工况数|排序关系|","|---|---|---:|---|"])
    for r in ranks:
        if r["split"]=="test":
            text.append(f"|{r['left']} / {r['right']}|{r['closed_metric']}|{r['matched_n']}|{r['comparison']}|")
    closed_drift = sum(r["archive_mismatches"] or 0 for r in summary)
    offline_drift = sum(r["archive_replay"] is False for r in offline)
    drift = closed_drift+offline_drift
    text.append(f"\n归档一致性检查：闭环有 {closed_drift} 个工况、离线有 {offline_drift} 个模型/划分组合需要复核。")
    if drift:
        text.append("状态：需要复核，不应直接视作论文基线的等价重现。")
    text.append("失败明细、各指标分母及实测吞吐见 closed_loop.csv、closed_summary.csv。")
    (out/"RESULTS_zh.md").write_text("\n".join(text)+"\n",encoding="utf8")
    return drift
