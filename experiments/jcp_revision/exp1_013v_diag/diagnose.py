"""Orthogonal quadrature/update tests at one archived continuation start."""
import os
for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse, csv, hashlib, json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/"work/fupeng_full_local_20261209"
SRC=ROOT/"NEW/summit/releases/fno_initial_guess_20261209/study_release/programs/aitken_matrix"
sys.path[:0]=[str(RUN/"extensions/rtd_py"),str(SRC)]
import solver as S
import run_matrix as M
M.S=S
RAW=ROOT/"NEW/summit/experiments/aitken_matrix_20261209"
EF=.067097
TOL=1e-6
RULES=["aa3","half","full","aa1","aa5","guard3"]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save_rows(path,rows):
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(path)
def dump(p,data):
    p.write_text(json.dumps(data,indent=2),encoding="utf-8")
def records(tag):
    return pickle.loads((RAW/("aa_aitken_"+tag+"_s0_ef1.pkl")).read_bytes())
def norm(x):return float(np.max(np.abs(x)))
def qkeys(nodes):return set(zip(*nodes))
def test(dev,nx,rec,rule,grid,out,cap,extra):
    ub=rec["ub"]; vl=-ub*S.Q; u=rec["u0"].copy()
    ni,fr=S.density(dev,u,vl,EF,return_nodes=True)
    np.testing.assert_allclose(ni,S.density_fixed_nodes(dev,u,vl,EF,fr),rtol=1e-11,atol=1e-15)
    hist=[]; prev_n=None;prev_s=None; rprev=None
    M.MEMORY=int(rule[-1]) if rule.startswith(("aa","guard")) else 3
    rows=[];states=[]; status="budget"; key=f"b{rec['idx']:02d}_{grid}_{rule}"
    t0=time.perf_counter()
    for k in range(cap):
        if grid=="adaptive":n,nodes=S.density(dev,u,vl,EF,return_nodes=True)
        else:nodes=fr;n=S.density_fixed_nodes(dev,u,vl,EF,fr)
        s=qkeys(nodes); delta=0 if prev_s is None else len(s.symmetric_difference(prev_s))
        d,r,_=S.newton_direction(dev,u,n,nx); R=norm(d)/(2*S.Q)
        if not np.isfinite(R) or not np.all(np.isfinite(n)):raise ValueError(f"nonfinite {key} {k}")
        fixed=rule in ("half","full")
        hh=(hist+[(u[1:-1],-d)])[-(M.MEMORY+1):]
        cond=None
        if len(hh)>1:
            df=np.diff(np.stack([z[1] for z in hh],axis=1),axis=1)
            cond=float(np.linalg.cond(df))
        reset=rule=="guard3" and hist and ((cond is not None and cond>1e6) or R>1.5*rprev)
        if reset:hist=[]
        alpha=.5 if rule=="half" else (1. if fixed or not hist else M.omega(hist[-1],u[1:-1],-d))
        row=dict(k=k,step_norm_V=R,algebraic_inf=norm(r),omega=None,update_inf_V=None,
                 density_change_l2=None if prev_n is None else float(np.linalg.norm(n-prev_n)),
                 intervals=len(s),changed_intervals=delta,df_cond=cond,restart=int(bool(reset)))
        rows.append(row); states.append(u.copy())
        if R<TOL:status="converged";break
        v,hist=(S.apply_update(u,d,alpha),[]) if fixed else M.proposal(u,d,"aa_aitken",hist)
        row.update(omega=alpha,update_inf_V=norm(v-u)/S.Q)
        u=v;prev_n=n;prev_s=s;rprev=R
    wall=time.perf_counter()-t0
    n=S.density(dev,u,vl,EF);d,r,_=S.newton_direction(dev,u,n,nx)
    cert=norm(d)/(2*S.Q); ok=status=="converged" and cert<TOL
    np.testing.assert_allclose(u[[0,-1]],rec["u0"][[0,-1]],atol=1e-14,rtol=0)
    J=float(S.current_density(dev,u,vl,EF)) if ok else None
    fno=records("FNO")[rec["idx"]]
    pair=ok and fno["ok"]
    case=dict(bias=ub,grid=grid,update=rule,own_status=status,evals=len(rows),
              R_last=rows[-1]["step_norm_V"],adaptive_R=cert,adaptive_raw_inf=norm(r),
              certified=ok,J=J,relU_FNO=float(np.linalg.norm(fno["u"]-u)/np.linalg.norm(u)) if pair else None,
              relJ_FNO=float(abs(fno["J"]-J)/abs(J)) if pair and J else None,
              node_switches=sum(row["changed_intervals"]>0 for row in rows),restarts=sum(row["restart"] for row in rows),
              instrumented_seconds=wall)
    save_rows(out/(key+".csv"),rows)
    np.savez_compressed(out/(key+".npz"),u0=rec["u0"],u=u,n=n,iterates=np.stack(states))
    if extra and grid=="adaptive" and rule=="aa3":
        # At the same new state, vary only the integration partition. Sample
        # late events, not the large physical changes at the start of a scan.
        candidates=[i for i in range(1,len(rows)) if rows[i]["changed_intervals"] and rows[i-1]["step_norm_V"]<1e-3]
        keep=sorted(set(sorted(candidates,key=lambda i:rows[i]["step_norm_V"]/max(rows[i-1]["step_norm_V"],1e-30),reverse=True)[:6]+[len(rows)-1]))
        probe=[]
        for i in keep:
            if i==0:continue
            a,b=states[i-1],states[i]
            n0,g0=S.density(dev,a,vl,EF,return_nodes=True)
            n1,g1=S.density(dev,b,vl,EF,return_nodes=True)
            old=S.density_fixed_nodes(dev,b,vl,EF,g0)
            fine,gf=S.density(dev,b,vl,EF,eps=1e-6,return_nodes=True)
            c=lambda n:S.newton_direction(dev,b,n,nx)[0]
            # Find narrow spectral features specifically where the adaptive
            # intervals differ. Use the spatially summed density integrand,
            # not a transmission peak from a different energy or bias.
            intervals=qkeys(g0)^qkeys(g1)
            feat=sorted(intervals,key=lambda z:z[1]-z[0])
            pk_width=pk_k=peak_spacing=None
            if feat:
                k0,k1=feat[0];span=k1-k0
                kgrid=np.linspace(k0-2*span,k1+2*span,301)
                spec=S._integrand(dev,kgrid,dev.VR0+b,dev.VL0+b,vl,EF,dev.m1).real.sum(axis=1)
                j=int(spec.argmax()); hm=.5*spec[j]
                left=np.where(spec[:j]<hm)[0];right=np.where(spec[j+1:]<hm)[0]
                if left.size and right.size:
                    pk_width=float(kgrid[j+1+right[0]]-kgrid[left[-1]])
                pk_k=float(kgrid[j]);peak_spacing=float(span)
                np.savez_compressed(out/f"spectrum_k{i}.npz",k=kgrid,integrand=spec)
            probe.append(dict(k=i,grid_swap_dU_V=norm(c(n1)-c(old))/(2*S.Q),
                              R_adapt=norm(c(n1))/(2*S.Q),R_precise=norm(c(fine))/(2*S.Q),
                              grid_swap_dn=float(np.linalg.norm(n1-old)),same_grid_dn=float(np.linalg.norm(old-n0)),
                              native_intervals=len(g1[0]),tight_intervals=len(gf[0]),local_peak_k=pk_k,
                              local_width_k=pk_width,changed_interval_width_k=peak_spacing))
        if probe:save_rows(out/"same_state_quadrature.csv",probe)
    print(key,status,len(rows),"adaptive R =",f"{cert:.6g}",flush=True)
    return case

def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);args=p.parse_args()
    dest=args.directory.resolve();dest.mkdir(parents=True,exist_ok=False)
    dev=S.Device();nx=dev.doping(S.contact_density(dev,EF))
    rr=records("TMM");assert rr[12]["ok"] and rr[13]["status"]=="budget"
    np.testing.assert_array_equal(rr[13]["u0"],rr[12]["u"]+dev.bias_increment())
    dump(dest/"protocol.json",dict(Ef_internal=EF,Ef_eV=EF/S.EV,rules=RULES,grids=["adaptive","fixed_u0"],tol=TOL,
         solver=sha(Path(S.__file__)),matrix=sha(Path(M.__file__)),script=sha(Path(__file__)),
         TMM_records=sha(RAW/"aa_aitken_TMM_s0_ef1.pkl"),FNO_records=sha(RAW/"aa_aitken_FNO_s0_ef1.pkl"),
         guard="reset AA and relaxation when cond(DF)>1e6 or R_current>1.5 R_previous",
         fixed_nodes="accepted intervals from adaptive density at the archived entrance potential; retest using original adaptive density",
         torch_threads=torch.get_num_threads(),env={k:os.environ[k] for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")}))
    smoke=dest/"smoke";smoke.mkdir()
    st=time.perf_counter();rows=[]
    for i in (11,12):
        for grid in ("adaptive","fixed_u0"):
            for rule in RULES:
                rows.append(test(dev,nx,rr[i],rule,grid,smoke,32,False))
        b=next(x for x in rows if x["bias"]==rr[i]["ub"] and x["grid"]=="adaptive" and x["update"]=="aa3")
        assert b["certified"] and b["evals"]==rr[i]["tmm"]
        np.testing.assert_allclose(np.load(smoke/f"b{i:02d}_adaptive_aa3.npz")["u"],rr[i]["u"],rtol=0,atol=1e-12)
    save_rows(smoke/"summary.csv",rows)
    assert (time.perf_counter()-st)<300 and all(np.isfinite(x["adaptive_R"]) for x in rows)
    dump(smoke/"passed.json",dict(cases=2,comparisons=len(rows),seconds=time.perf_counter()-st))
    out=dest/"full";out.mkdir();rows=[]
    for rule in RULES:
        for grid in ("adaptive","fixed_u0"):
            rows.append(test(dev,nx,rr[13],rule,grid,out,2001,True))
            save_rows(out/"summary.csv",rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for j,grid in enumerate(("adaptive","fixed_u0")):
        for rule in RULES:
            with (out/f"b13_{grid}_{rule}.csv").open() as f:series=list(csv.DictReader(f))
            R=[float(z["step_norm_V"]) for z in series]
            for i,lim in enumerate((200,None)):
                axes[i,j].semilogy(R[:lim],label=rule,lw=.9)
        for a in axes[:,j]:
            a.axhline(TOL,c=".35",ls="--",lw=.8);a.set(xlabel="Density evaluation (zero-based)",ylabel="Unmixed correction norm (V)")
        axes[0,j].set_title(grid.replace("_"," "))
    axes[0,0].legend(ncol=2,fontsize=7)
    fig.savefig(out/"exp1_013v_residual.png",dpi=170);plt.close(fig)
    dump(dest/"complete.json",dict(comparisons=len(rows),seconds=time.perf_counter()-st,certified=sum(x["certified"] for x in rows)))
if __name__=="__main__":main()
