"""Merge confirmed scientific outputs. Refuse partial/mismatched evaluation runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=("baseline","A","B","C")
RULES=("half","aa_aitken")


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def index(records,*keys):
    out={tuple(r[k] for k in keys):r for r in records}
    if len(out)!=len(records):
        raise ValueError("duplicate key: "+repr(keys))
    return out


def render(run,out):
    cov=json.loads((run/"coverage.json").read_text(encoding="utf-8"))
    if cov["ref_pool"]!=143 or cov["full_scan_methods"]!=8:
        raise RuntimeError("evaluations not complete")
    off=index(rows(run/"offline.csv"),"variant")
    conv=index(rows(run/"convergence.csv"),"variant","rule")
    acc=index(rows(run/"accuracy_timing.csv"),"variant","rule","cohort")
    spec=index(rows(run/"jacobian_spectrum.csv"),"variant","site","cohort")
    combined=[]
    for v in MODELS:
        o=off[v,]
        assert int(o["test_states"])==2075 and int(o["test_cases"])==171
        j=spec[v,"reference","matched_smooth_ref143"]
        for rule in RULES:
            q=conv[v,rule]
            assert int(q["completed"])==144 and int(q["not_run"])==0
            a=acc[v,rule,"all8_ref143"]
            assert a["cohort_ready"]=="True" and int(a["N"])==cov["all8_common"]
            paired=acc[v,rule,"paired_ref143"]
            attempts=acc[v,rule,"attempted"]
            rh=spec[v,rule,"matched_smooth_ref143"]
            row=dict(variant=v,rule=rule,offline_states=o["test_states"],
                     offline_n_RelL2_mean=o["density_rel_mean"],offline_charge_mean=o["charge_error_mean"],
                     attempted=q["attempted"],converged=q["converged"],not_reached=q["unreached"],
                     pair_with_ref_N=paired["N"],all8_with_ref_N=a["N"],
                     common_mean_U_RelL2=a["u_rel_mean"],common_median_U_RelL2=a["u_rel_median"],
                     common_current_N=a["e_J_N"],common_mean_current_error=a["e_J_mean"],
                     common_mean_updates=a["updates_mean"],common_mean_calls=a["calls_mean"],
                     common_mean_loop_seconds=a["t_loop_s_mean"],
                     common_sum_loop_seconds=float(a["t_loop_s_mean"])*int(a["t_loop_s_N"]) if a["t_loop_s_mean"] else None,
                     attempted_mean_loop_seconds=attempts["t_loop_s_mean"],
                     attempted_sum_loop_seconds=float(attempts["t_loop_s_mean"])*int(attempts["t_loop_s_N"]) if attempts["t_loop_s_mean"] else None,
                     smooth_reference_N=j["jac_rel_induced2_N"],reference_jac_rel_2_median=j["jac_rel_induced2_median"],
                     smooth_endpoint_N=rh["rho_map_N"],endpoint_rho_map_median=rh["rho_map_median"],
                     endpoint_rho_fixedpoint_formula_median=rh["rho_paper_fixedpoint_median"],
                     raw_negative_endpoints=q["neg_pre_nodes_negative_endpoints"],
                     raw_negative_checked=q["neg_pre_nodes_available_endpoints"],
                     returned_negative_endpoints=q["neg_post_nodes_negative_endpoints"],
                     returned_negative_checked=q["neg_post_nodes_available_endpoints"])
            combined.append(row)
    out.mkdir(exist_ok=True,parents=True)
    target=out/"exp2_ablation_table.csv"
    temp=target.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,combined[0]);w.writeheader();w.writerows(combined)
    temp.replace(target)
    fig,axes=plt.subplots(1,3,figsize=(11.8,3.7),layout="constrained")
    specs=[("reference_jac_rel_2_median","Relative density Jacobian error","median induced 2-norm"),
           ("endpoint_rho_map_median","Local spectral radius","half-step map at endpoint"),
           ("common_mean_U_RelL2","Relative potential error","mean on common endpoints")]
    keyed=index(combined,"variant","rule")
    for ax,(col,title,ylabel) in zip(axes,specs):
        for ir,(rule,label,color,marker) in enumerate([("half","Fixed half-step","#187578","o"),
                                                       ("aa_aitken","AA(3) + Aitken","#ab4d25","s")]):
            shared=(col=="reference_jac_rel_2_median")
            if shared and ir:continue
            yy=[float(keyed[v,rule][col] or "nan") for v in MODELS]
            xx=np.arange(4)+(0 if shared else (-.08 if ir==0 else .08))
            ax.scatter(xx,yy,c="#414141" if shared else color,marker=marker,s=45,
                       label="At the TMM reference" if shared else label)
        ax.set(xticks=np.arange(4),xticklabels=["Base","A","B","C"],xlim=(-.45,3.45),
               title=title,ylabel=ylabel)
        if col=="common_mean_U_RelL2":ax.set_yscale("log")
        if col=="endpoint_rho_map_median":ax.axhline(1,ls=":",lw=1,color=".5")
        ax.grid(axis="y",alpha=.22)
        ax.legend(fontsize=8,loc="best",frameon=False)
    fig.savefig(out/"exp2_spectral_comparison.png",dpi=180)
    plt.close(fig)
    return combined


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    ap.add_argument("--out",type=Path,default=HERE)
    a=ap.parse_args();render(a.run,a.out)
