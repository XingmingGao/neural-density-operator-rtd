"""Render both publication figures from the two portable CSVs."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        render(args.data, args.out)


def render(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    import numpy as np

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,
                         "pdf.fonttype":42,"axes.axisbelow":True,"axes.spines.top":False,
                         "axes.spines.right":False, "axes.labelcolor":"#222528"})
    def read(name):
        with (data/name).open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))
    def save(fig, stem):
        fig.savefig(out/(stem+".pdf"),metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(out/(stem+".png"),dpi=320,facecolor="white")
        plt.close(fig)

    rows = read("endpoint.csv")
    assert len({r["source_id"] for r in rows}) == len(rows) == 429
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.16,3.58),gridspec_kw={"width_ratios":[1,1.05]})
    fig.subplots_adjust(left=.09,right=.985,bottom=.255,top=.90,wspace=.38)
    colors = ("#176a90","#af4c1d","#24806c","#7e5194")
    handles = []
    for model,color,mark,ls,n in zip(("FNO","MLP","U-Net","DeepONet"),colors,"o^sD",
                                      ("-","--","-.",":"),(143,107,143,36)):
        a = np.array([[float(r[k]) for k in ("observed_eV","predicted_eV","vector_gap_pct")]
                      for r in rows if r["model"]==model])
        assert len(a)==n and np.all(np.isfinite(a)) and a.min()>0
        x,y,g = a.T
        ax.scatter(x,y,s=12,marker=mark,facecolors="none",edgecolors=color,linewidths=.75,alpha=.84)
        bx.step(np.sort(g),np.arange(1,n+1)/n,where="post",color=color,ls=ls,lw=1.65)
        handles.append(Line2D([],[],marker=mark,mfc="white",color=color,ls=ls,lw=1.5,
                              markersize=4,label=f"{model} (n={n})"))
    v = [float(r[k]) for r in rows for k in ("predicted_eV","observed_eV")]
    limits = [min(v)*.72,max(v)*1.32]
    ax.plot(limits,limits,ls="--",color="#626569",lw=.85,zorder=0)
    ax.set(xscale="log",yscale="log",xlim=limits,ylim=limits,aspect="equal",
           xlabel=r"Observed error $\|\Delta U\|_2$ (eV)", ylabel=r"Predicted error $\|p\|_2$ (eV)")
    ax.set_title("(a)  Endpoint error magnitude",loc="left")
    bx.set(xscale="log",ylim=(0,1.025),xlabel=r"Vector discrepancy $\|p-\Delta U\|_2\,/\,\|\Delta U\|_2$ (%)",
           ylabel="Fraction of paired endpoints")
    bx.set_title("(b)  Vector discrepancy distribution",loc="left")
    bx.yaxis.set_major_formatter(PercentFormatter(1))
    for a in (ax,bx):
        a.grid(color="#e1e4e7",lw=.65)
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.52,.005),
               frameon=False,handlelength=2.1,columnspacing=1.05,handletextpad=.45)
    save(fig,"endpoint")

    times = read("timing.csv")
    tm = {(r["batch"],int(r["rep"]),r["method"]):r for r in times}
    assert len(tm)==len(times)==8
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.16,3.28),gridspec_kw={"width_ratios":[1.75,1]})
    fig.subplots_adjust(left=.13,right=.985,bottom=.29,top=.75,wspace=.33)
    colors = ("#485967","#166c90")
    failfill,failline = "#f0e7d9","#846843"
    for a, batches, titles, xmax in [
        (ax,[("full_rank1",0),("confirm_full",0)],["Initial","Confirm."],250),
        (bx,[("repeat108",0),("repeat108",1)],["Run 1","Run 2"],51)]:
        for i,(batch,rep) in enumerate(batches):
            for j,(m,c) in enumerate(zip(("baseline","rank_fno"),colors)):
                r = tm[batch,rep,m]
                paired,failed,total = [float(r[k]) for k in ("paired_s","failed_s","inclusive_s")]
                assert np.isclose(paired+failed,total) and (r["paired_n"],r["attempted_n"]) == (
                    ("143","144") if a is ax else ("108","108"))
                y = 1-i + (.175 if j==0 else -.175)
                a.barh(y,paired,height=.30,color=c)
                if a is ax:
                    a.barh(y,failed,left=paired,height=.30,color=failfill,hatch="//",edgecolor=failline,linewidth=.55)
                    a.text(paired/2,y,f"{paired:.1f}",color="white",ha="center",va="center",fontsize=8.7)
                    a.text(paired+failed/2,y,f"+{failed:.1f}",color="#30281e",ha="center",va="center",
                           fontsize=8.7,bbox=dict(facecolor=failfill,edgecolor="none",pad=1))
                a.text(total+xmax*.015,y,f"{total:.1f}",ha="left",va="center",fontsize=9)
        a.set(xlim=(0,xmax),ylim=(-.48,1.48),xlabel="Total self-consistency time (s)")
        a.set_yticks([1,0],titles)
        a.tick_params(axis="y",length=0)
        a.spines["left"].set_visible(False)
        a.grid(axis="x",lw=.6,color="#e1e4e7")
    ax.set_title("(a)  Full scans: 143 paired, 144 attempted",loc="left",pad=8)
    bx.set_title("(b)  108-case repeats",loc="left",pad=8)
    ax.set_xticks([0,50,100,150,200,250])
    bx.set_xticks([0,10,20,30,40,50])
    fig.legend(handles=[Patch(color=colors[0],label="Conventional"),Patch(color=colors[1],label="FNO-selected start"),
                        Patch(facecolor=failfill,edgecolor=failline,hatch="//",label="Failed case (included)")],
               loc="upper center",bbox_to_anchor=(.52,1.0),ncol=3,handlelength=1.55,
               handletextpad=.45,columnspacing=1.5,frameon=False)
    fig.text(.5,.035,"Full scans include the budget-exhausted bias point; repeats omit its entire Fermi level.",
             ha="center",fontsize=8.8)
    save(fig,"timing")


if __name__ == "__main__":
    main()
