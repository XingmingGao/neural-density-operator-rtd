"""Produce loss, one-step accuracy and endpoint comparisons at equal update counts."""
import argparse
from shared import *
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt


def readrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def run(out):
    ev=out/"evaluation"
    if readj(ev/"complete.json")["models"]!=9:raise RuntimeError("incomplete model comparison")
    states={(r["arm"],r["selection"],r["pool"]):r for r in readrows(ev/"state_metrics.csv") if r["cohort"]=="all"}
    results=[]
    for row in readrows(ev/"endpoint_metrics.csv"):
        arm,sel=row["arm"],row["selection"]
        a=states[arm,sel,"original_test"];b=states[arm,sel,"aggregated"]
        assert int(a["count"])==2075 and int(b["count"])==6290
        stats=readj(out/arm/"complete.json") if arm!="pretrained" else {}
        results.append(dict(arm=arm,selection=sel,optimizer_updates_at_checkpoint=(stats.get("best_step") if sel=="best" else stats.get("steps",0)),
                            test_n_mean=a["n_rel_mean"],test_u1_mean=a["u1_rel_mean"],
                            added_n_mean=b["n_rel_mean"],added_u1_mean=b["u1_rel_mean"],**{k:v for k,v in row.items() if k not in ("arm","selection")}))
    csvout(out/"exp4_dagger_ablation.csv",results)
    rr=[r for r in results if r["selection"]=="last"]
    assert len(rr)==4 and all(r["optimizer_updates_at_checkpoint"]==STEPS for r in rr)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    labels=["Control","All","Weighted","Near"]
    for ax,(keys,legend,title) in zip(axes,[
        (["test_n_mean","added_n_mean"],["Test states","Aggregated states"],"Same-state density error"),
        (["test_u1_mean","added_u1_mean"],["Test states","Aggregated states"],"One-step potential error"),
        (["u_rel_mean","endpoint_n_rel_mean"],["Potential","Density"],"Closed-loop endpoint error")]):
        for ii,(k,l) in enumerate(zip(keys,legend)):
            vals=[float(next(r[k] for r in rr if r["arm"]==v))*100 for v in ARMS]
            ax.plot(range(4),vals,marker=["o","s"][ii],label=l,color=["#28699c","#a64e26"][ii])
        ax.set(xticks=range(4),xticklabels=labels,title=title,ylabel="Mean relative error (%)",yscale="log")
        ax.tick_params(axis="x",labelrotation=18);ax.legend(frameon=False,fontsize=8)
    fig.savefig(out/"exp4_dagger_analysis.png",dpi=175);plt.close(fig)
    print("identical optimizer steps, complete tables and figure:",out)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE/"run01");run(ap.parse_args().out)
