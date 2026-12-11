"""Render publication PDFs from measured tables; no model or solver imports."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from figure_io import DATA, OUT
BLUE, RED, BLACK, GREEN = "#336da1","#ad4c61","#272727","#26806b"
EF = np.array([.023953,.067097,.098348,.123456])

def table(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def save(fig, p):
    fig.savefig(p,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

def legacy():
    # Original generator uses the MATLAB tables, not the Python Table 1 runs.
    group,detail = [table(DATA/n) for n in ("strategy_by_ef.csv","strategy_detail.csv")]
    fig,axes = plt.subplots(1,3,figsize=(5.8,2.76),layout="constrained")
    x = np.arange(4)
    models = ("MLP_pure_operator","FNO_pure_operator")
    for j,(m,col,mk) in enumerate(zip(models,(RED,BLUE),("s","o"))):
        counts,us,js = [],[],[]
        for ef in EF:
            g, = [r for r in group if r["strategy_dir"]==m and float(r["ef"])==ef]
            d = [r for r in detail if r["strategy_dir"]==m and float(r["ef"])==ef]
            valid = [r for r in d if r["paired_strict_converged"]=="True"]
            nonzero = [r for r in valid if float(r["bias_voltage"])!=0]
            n = int(g["strict_converged_cases"])
            assert len(d)==36 and n==sum(r["strict_converged"]=="True" for r in d)
            counts.append(n)
            for ys,rows,field,averaged in [(us,valid,"u_rel_l2","mean_u_rel_l2"),(js,nonzero,"current_rel_error_real","mean_current_rel_error_nonzero")]:
                value = float(g[averaged] or "nan")
                assert np.isclose(value,np.mean([float(r[field]) for r in rows]) if rows else np.nan,equal_nan=True)
                ys.append(value)
        axes[0].bar(x+(j-.5)*.36,counts,.34,color=col,label="Pure "+m.split("_")[0])
        for ax,y in zip(axes[1:],(us,js)):
            ax.semilogy(x,y,color=col,marker=mk,ls="--" if j==0 else "-")
    axes[0].set(ylim=(0,39),yticks=[0,12,24,36],ylabel="Converged / 36")
    axes[0].annotate("0",xy=(2.82,0),xytext=(0,3),textcoords="offset points",ha="center",color=RED)
    for ax,title in zip(axes,("Convergence","Potential","Current density")):
        ax.set(title=title,xticks=x,xlabel=r"$E_f$ (eV)")
        ax.set_xticklabels([f"{ef/1.60218:.4f}" for ef in EF],rotation=45,ha="right")
    axes[1].set_ylabel(r"Mean relative $U$ error")
    axes[2].set_ylabel(r"Mean relative $J$ error")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=2,
               title=r"Highest $E_f$: MLP nonfinite at 0 V; 35 biases not reached.")
    save(fig,OUT/"fig6_pure_operator_by_ef.pdf")

    fig,axs = plt.subplots(2,2,figsize=(5.65,3.95),sharex=True,layout="constrained")
    for ax,ef in zip(axs.flat,EF):
        for method,col,ls,mk,lab in zip(("traditional",*models),(BLACK,RED,BLUE),("-","--",":"),("","s","o"),("Conventional","Pure MLP","Pure FNO")):
            d = sorted((r for r in detail if r["strategy_dir"]==method and float(r["ef"])==ef),key=lambda r:float(r["bias_voltage"]))
            x = np.array([float(r["bias_voltage"]) for r in d])
            y = np.array([float(r["current_real"] or "nan") for r in d])/1000
            ok = np.array([r["strict_converged"]=="True" for r in d])
            assert np.allclose(x,np.arange(36)/100)
            ax.plot(x,np.where(ok,y,np.nan),color=col,ls=ls,marker=mk,mfc="none",ms=3,markevery=3,label=lab)
            mask = ~ok & np.isfinite(y)
            if mask.any():
                assert method=="traditional" and np.array_equal(x[mask],[.13])
                ax.plot(x[mask],y[mask],"x",color=BLACK,ms=6,label="TMM budget limit")
        ax.set_title(r"$E_f$ = "+f"{ef/1.60218:.4f} eV")
        ax.set_xticks([0,.1,.2,.3])
        if ef==EF[-1]:
            ax.text(.03,.97,"No finite MLP\nendpoint",transform=ax.transAxes,va="top",color=RED)
    fig.supxlabel("Bias voltage (V)")
    fig.supylabel(r"Current density $J$ ($10^3$ A cm$^{-2}$)")
    fig.legend(*axs[0,1].get_legend_handles_labels(),loc="outside upper center",ncols=2)
    save(fig,OUT/"fig8_iv_curve_comparison.pdf")


def extrapolation():
    base=table(DATA/'benchmark_aa.csv')
    data=table(DATA/"exp5_ood_metrics.csv")
    checks=table(DATA/"curve_metrics.csv")
    fig,axs=plt.subplots(3,2,figsize=(5.65,6.35))
    fig.subplots_adjust(left=.145,right=.98,top=.83,bottom=.10,hspace=.56,wspace=.35)
    for c,ax in enumerate(axs.flat):
        rr=sorted((r for r in data if int(r["curve"])==c),key=lambda r:float(r["bias_V"]))
        ef=float(rr[0]["ef_eV"])
        for m,col,ls in (("TMM",BLACK,"-"),("FNO",BLUE,"--")):
            y=np.full(46 if c<4 else 36,np.nan)
            if c<4:
                for r in base:
                    if int(r["curve"])==c and r["method"]==m and r["J_A_cm2"]:
                        y[int(r["index"])]=float(r["J_A_cm2"])
            for r in rr:
                if r[m+"_status"]=="converged":
                    y[round(float(r["bias_V"])*100)]=float(r[m+"_A_cm2"])
            check=checks[c]
            assert int(check["curve"])==c and np.isfinite(y).sum()==int(check[m+"_finite_points"])
            assert np.isclose(np.nanmax(y[1:]),float(check[m+"_observed_Jp_A_cm2"]))
            x=np.arange(len(y))/100
            ax.plot(x,y/1000,ls,color=col,marker="." if m=="FNO" else None,ms=2.3,label=m)
            ix=~np.isfinite(y)
            ax.plot(x[ix],np.full(ix.sum(),.045 if m=="TMM" else .095),ls="none",marker="x",
                    color=col,transform=ax.get_xaxis_transform(),clip_on=False)
        if c<4:
            ax.axvspan(.355,.405,color="#e0eee7",zorder=-2)
            ax.axvspan(.405,.455,color="#f3e4d0",zorder=-2)
        if c in (0,4):
            # Resolve the original resonance without dropping the zero-bias current.
            ax.set_yscale("symlog",linthresh=3,linscale=1.15)
            yt=[0,2,10,100] if c==0 else [0,2,10,50]
            ax.set_yticks(yt,labels=[str(t) for t in yt])
            ax.minorticks_off()
        ax.set(title=r"$E_f$ = "+f"{ef:.5f} eV",xlim=(-.007,.457 if c<4 else .357))
    fig.supxlabel("Bias voltage (V)",y=.025)
    fig.supylabel(r"Current density $J$ ($10^3$ A cm$^{-2}$)",x=.015)
    h,l=axs.flat[0].get_legend_handles_labels()
    fig.legend([*h,Line2D([],[],ls="none",marker="x",color=BLACK),Patch(color="#e0eee7"),Patch(color="#f3e4d0")],
               [*l,"Missing endpoint","0.36–0.40 V: in training range","0.41–0.45 V: extrapolation"],loc="upper center",ncols=2)
    save(fig,OUT/"exp5_ood_iv.pdf")

    js=table(DATA/"theorem6.csv")
    fig,aa=plt.subplots(1,2,figsize=(5.65,2.9),sharex=True,layout="constrained")
    for st,col,mk,lab in (("bias_in_training",GREEN,"s","Bias, in range"),("bias_strict","#995a29","^","Bias, extrapolated"),
                          ("Ef_low",BLUE,"o",r"Low $E_f$"),("Ef_high",RED,"D",r"High $E_f$")):
        rows=[r for r in js if r["status"]=="ok" and r["stratum"]==st]
        a,p,g=np.array([[float(r[k]) for k in ("actual","pred","vector_gap")] for r in rows]).T
        for ax,v in zip(aa,(p,g*100)):
            ax.scatter(a,v,s=26,marker=mk,facecolor="none",edgecolors=col,label=f"{lab} ({len(rows)})")
    assert len(js)==30 and sum(r["status"]=="ok" for r in js)==29
    extent=[float(r[k]) for r in js if r["status"]=="ok" for k in ("actual","pred")]
    guide=[min(extent)*.85,max(extent)*1.1]
    aa[0].plot(guide,guide,":",color=".5",zorder=0)
    for ax in aa:
        ax.set(xscale="log",yscale="log",xlabel=r"Observed $\|e\|_2$")
    aa[0].set_xticks([1e-3,1e-2,1e-1,1,10])
    aa[0].set_xlim(7.5e-4,12)
    assert all(7.5e-4<float(r["actual"])<10 for r in js if r["status"]=="ok")
    aa[0].set(ylabel=r"Predicted $\|p_{\rm lin}\|_2$",title="Magnitude")
    aa[1].set(ylabel=r"$100\|p_{\rm lin}-e\|_2/\|e\|_2$ (%)",title="Vector discrepancy")
    fig.legend(*aa[0].get_legend_handles_labels(),loc="outside lower center",ncols=2)
    save(fig,OUT/"exp5_ood_theorem6.pdf")


def tradeoff():
    a,b=[table(DATA/f"table_3{k}.csv") for k in "AB"]
    assert all(int(r["plot_common_n"])==143 for r in a+b)
    fig,aa=plt.subplots(1,2,figsize=(6.10,3.10),layout="constrained")
    for ax,rows in zip(aa,(a,b)):
        x,y=np.array([[float(r[k]) for k in ("plot_seconds_mean","plot_U_RelL2_mean")] for r in rows]).T
        if rows is a:
            from matplotlib.patches import ConnectionPatch, Rectangle
            zoom=ax.inset_axes([.48,.59,.50,.39])
            xr,yr=(.350,.378),(1.295,1.391)
            zoom.set(xlim=xr,ylim=yr,xticks=[],yticks=[])
            for spine in zoom.spines.values():
                spine.set(visible=True,color=".52",linewidth=.65)
            loc={"baseline":(.22,.16),"warm_1e-2":(.84,.67),"warm_1e-3":(.19,.87)}
            lo_x,lo_y=xr[0],yr[0]
            ax.add_patch(Rectangle((lo_x,lo_y),xr[1]-lo_x,yr[1]-lo_y,
                                   facecolor="none",edgecolor=".5",lw=.7))
            ax.add_artist(ConnectionPatch((xr[1],yr[1]),(1,0),"data","axes fraction",
                                          axesA=ax,axesB=zoom,color=".58",lw=.65,zorder=0))
            for i,r in enumerate(rows):
                name=r["method"]
                mk={"baseline":"s","poly":"^","rank_fno":"D"}.get(name,"o")
                col=BLACK if name=="baseline" else BLUE
                style=dict(marker=mk,ms=5 if name=="baseline" else 4.5,mfc=col if name=="baseline" else "none",color=col,ls="none")
                xy=(x[i],1e5*y[i])
                ax.plot(*xy,**style)
                label={"baseline":"TMM","poly":"Polynomial","rank_fno":"Ranked"}.get(name,name.replace("warm_1e-",r"$10^{-")+"}$")
                if name in loc:
                    zoom.plot(*xy,**style)
                    zoom.annotate(label, xy, xytext=loc[name], textcoords="axes fraction",
                                  ha="center",va="center",fontsize=9.5,
                                  arrowprops=dict(arrowstyle="-",lw=.7,color=col,shrinkA=1,shrinkB=3))
                else:
                    offset={"poly":(-10,7),"rank_fno":(-4,-13),"warm_1e-4":(-4,-15)}[name]
                    ax.annotate(label,xy,xytext=offset,textcoords="offset points")
            ax.set(ylim=(1.17,2.27),xlim=(.223,.390),ylabel=r"Mean relative $U$ error ($10^{-5}$)",title="Same tolerance")
        else:
            ax.semilogy(x,y,"o-",color=GREEN)
            for i,r in enumerate(rows):
                ax.annotate(f"K={r['K']}",(x[i],y[i]),xytext=(3,4),textcoords="offset points")
            ax.margins(x=.18,y=.19)
            ax.set(ylabel=r"Mean relative $U$ error",title="Fixed TMM budget")
    fig.supxlabel("Mean solver-loop time per reference pair (s)")
    save(fig,OUT/"exp3_pareto_plot.pdf")


def learning():
    rows=table(DATA/"learning_curves.csv")
    fig,axs=plt.subplots(2,2,figsize=(6.0,4.05),sharex=True,layout="constrained")
    for model,aa in zip(("mlp","fno"),axs):
        for regime,style in (("original","--"),("cosine","-")):
            rr=[r for r in rows if r["model"]==model and r["regime"]==regime]
            x=[int(r["epoch1"]) for r in rr]
            assert x==list(range(1,1+(2000 if regime=="cosine" else {"mlp":1000,"fno":1500}[model])))
            for ax,metric,title in zip(aa,("total","rel_n_phys"),("Total loss","Physical density RelL2")):
                for split,col in (("train",GREEN),("val",RED)):
                    ax.semilogy(x,[float(r[split+"_"+metric]) for r in rr],style,color=col,lw=.75,
                                label=f"{regime.capitalize()}, "+("training" if split=="train" else "validation"))
                ax.set_title(f"{model.upper()}: {title}")
    fig.supxlabel("Epoch")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside upper center",ncols=2)
    save(fig,OUT/"exp6_learning_curves.pdf")


if __name__=="__main__":
    # Keep mathematical indices legible after the graphic is inserted into TeX.
    from matplotlib import _mathtext
    _mathtext.SHRINK_FACTOR=.90
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.8,"axes.titlesize":10,
                         "axes.labelsize":9.8,"figure.labelsize":10,"legend.fontsize":9.3,
                         "xtick.labelsize":9.3,"ytick.labelsize":9.3,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.75,
                         "legend.frameon":False,"lines.linewidth":1.35,"lines.markersize":4})
    legacy()
    extrapolation()
    tradeoff()
    learning()
