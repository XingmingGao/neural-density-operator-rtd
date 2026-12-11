"""Check continuation identities, localize switching intervals, and redraw Figure 8."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

MODELS = ("TMM","FNO","C")
LABELS = ("Conventional TMM","Original FNO","Variant C")
COLORS = ("#222222","#0072b2","#cc651d")


def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def analyse(src, out):
    meta=json.loads((src/"complete.json").read_text())
    assert meta["mode"]=="full"
    for name in ("points","states"):
        filename=name+(".csv" if name=="points" else ".npz")
        assert hashlib.sha256((src/filename).read_bytes()).hexdigest()==meta[name+"_sha256"]
    step=meta["step_mV"]
    with (src/"points.csv").open(encoding="utf8",newline="") as f: rows=list(csv.DictReader(f))
    assert len(rows)==meta["rows"]==3*(72+2*(70//step+1))
    curves={}
    with np.load(src/"states.npz",allow_pickle=False) as st:
        for m in MODELS:
            for g in ("coarse","refined"):
                a,b,d=(0,350,10) if g=="coarse" else (260,330,step)
                for dr in ("forward","reverse"):
                    rr=sorted((r for r in rows if (r["model"],r["grid"],r["direction"])==(m,g,dr)),
                              key=lambda r:int(r["bias_mV"]),reverse=(dr=="reverse"))
                    mv=np.array([int(r["bias_mV"]) for r in rr])
                    j=np.array([float(r["J_raw"]) for r in rr])
                    assert set(mv)==set(range(a,b+1,d)) and len(set(mv))==len(mv) and np.isfinite(j).all()
                    assert all(r["ok"]=="1" and float(r["step_res_V"])<1e-6 for r in rr)
                    curves[m,g,dr]=mv,j
            for x,y in [("coarse_forward_260","refined_forward_260"),("refined_forward_330","refined_reverse_330")]:
                np.testing.assert_array_equal(st[m+"_"+x],st[m+"_"+y])
                ia=next(r for r in rows if "_".join([r["model"],r["grid"],r["direction"],r["bias_mV"]])==m+"_"+x)
                ib=next(r for r in rows if "_".join([r["model"],r["grid"],r["direction"],r["bias_mV"]])==m+"_"+y)
                assert ia["J_raw"]==ib["J_raw"]
    jp=float(curves["TMM","coarse","forward"][1].max())
    assert jp>0
    metrics=[];checks=[]
    for m in MODELS:
        result={"model":m}
        for dr,k in [("forward","down"),("reverse","up")]:
            mv,jj=curves[m,"refined",dr]; j=jj/jp
            score=np.diff(j)*(1 if dr=="reverse" else -1)
            idx=int(np.argmax(score))
            # Independent checks: sign, magnitude and insensitivity to level choice.
            for level in (.4,.5,.6):
                crossings=np.flatnonzero(((j[:-1]>=level)&(j[1:]<level)) if dr=="forward" else
                                         ((j[:-1]<level)&(j[1:]>=level)))
                checks.append(dict(model=m,direction=dr,level=level,brackets_mV=";".join(
                    f"{min(mv[i],mv[i+1])}:{max(mv[i],mv[i+1])}" for i in crossings),
                    maximum_jump_mV=f"{min(mv[idx:idx+2])}:{max(mv[idx:idx+2])}",largest_abs_change_J_over_Jp=score[idx]))
                if level==.5:
                    valid=(len(crossings)==1 and crossings[0]==idx and score[idx]>=.15)
                    result[k+"_lo_mV"]=int(min(mv[idx:idx+2])) if valid else None
                    result[k+"_hi_mV"]=int(max(mv[idx:idx+2])) if valid else None
                    result[k+"_first_post_mV"]=int(mv[idx+1]) if valid else None
                    result[k+"_mid_mV"]=float(np.mean(mv[idx:idx+2])) if valid else None
            result[k+"_level_check"]=all(r["brackets_mV"]==r["maximum_jump_mV"] for r in checks[-3:])
        down,up=result["down_mid_mV"],result["up_mid_mV"]
        result.update(width_mid_mV=down-up if down is not None and up is not None else None,
                      width_lo_mV=result["down_lo_mV"]-result["up_hi_mV"] if down is not None and up is not None else None,
                      width_hi_mV=result["down_hi_mV"]-result["up_lo_mV"] if down is not None and up is not None else None)
        result["max_branch_difference_J_over_Jp"]=float(np.max(np.abs(
            curves[m,"refined","forward"][1]-curves[m,"refined","reverse"][1][::-1]))/jp)
        metrics.append(result)
    out.mkdir(parents=True,exist_ok=True)
    table(out/"jump_brackets.csv",metrics);table(out/"crossing_checks.csv",checks)
    return curves,jp,metrics,step


def draw(curves,jp,metrics,step,out):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "font.family":"DejaVu Sans","pdf.fonttype":42})
    fig=plt.figure(figsize=(8.2,3.75),layout="constrained")
    gs=fig.add_gridspec(2,2,height_ratios=[3.5,1],width_ratios=[1,1.22],wspace=.10)
    ax=fig.add_subplot(gs[0,0]); bx=fig.add_subplot(gs[0,1],sharey=ax)
    legend=fig.add_subplot(gs[1,0]); legend.axis("off")
    band=fig.add_subplot(gs[1,1],sharex=bx)
    for panel,g in [(ax,"coarse"),(bx,"refined")]:
        for i,(m,color) in enumerate(zip(MODELS,COLORS)):
            for dr,ls in (("forward","-"),("reverse","--")):
                x,y=curves[m,g,dr]
                panel.plot(x/1000,y/jp,ls,lw=1.4,color=color,marker=("o","s","^")[i],
                           ms=2.8,mfc=color if dr=="forward" else "white",mew=.7,
                           markevery=(i,6 if g=="coarse" else 11),alpha=.94)
        panel.grid(axis="y",color=".91",lw=.6); panel.set_ylim(-.035,1.09)
        panel.set_ylabel(r"$J/J_{\rm p}$")
    ax.set(xlim=(0,.35),xlabel="Bias (V)",title="(a)  Full scan (10 mV)")
    ax.axvspan(.26,.33,color=".9",alpha=.5,zorder=-2)
    bx.set_title(f"(b)  Refined scan ({step} mV)")
    bx.tick_params(labelbottom=False); bx.set_xlim(.259,.331)
    for i,(r,c,name) in enumerate(zip(metrics,COLORS,("TMM","FNO","C"))):
        y=2-i
        if r["width_mid_mV"] is None:
            band.text(.28,y,"No resolved switch",va="center",color=c,fontsize=8)
        else:
            a=r["up_mid_mV"]/1000;b=r["down_mid_mV"]/1000
            band.plot([a,b],[y,y],color=c,lw=1.8,marker="|",ms=8)
            band.annotate(f'{r["width_mid_mV"]:g} mV',(b,y),xytext=(5,0),textcoords="offset points",
                          va="center",color=c,fontsize=8.5)
    band.set(ylim=(-.6,2.6),yticks=[2,1,0],yticklabels=["TMM","FNO","C"],xlabel="Bias (V)",
             xticks=np.arange(260,331,10)/1000)
    band.spines["left"].set_visible(False);band.tick_params(axis="y",length=0)
    handles=[Line2D([],[],color=c,marker=k,lw=1.6,ms=4,label=n) for c,k,n in zip(COLORS,"os^",LABELS)]
    handles.extend(Line2D([],[],ls=ls,color=".25",label=d) for ls,d in (("-","Forward"),("--","Reverse")))
    legend.legend(handles=handles,loc="center",ncol=2,fontsize=8.3,frameon=False,columnspacing=1.4)
    for ext in ("pdf","png"):
        fig.savefig(out/("fig8_refined."+ext),dpi=220)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path);ap.add_argument("output",type=Path)
    args=ap.parse_args()
    curves,jp,metrics,step=analyse(args.source,args.output)
    draw(curves,jp,metrics,step,args.output)
    for row in metrics:
        print(row)
