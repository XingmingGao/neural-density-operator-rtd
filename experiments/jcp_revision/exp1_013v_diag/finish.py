"""Probe a late adaptive partition change and summarize the pointwise evidence."""
import argparse
import csv
from pathlib import Path
from diagnose import S, EF, RULES, TOL, dump, norm, np, save_rows

def rd(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def partition(g):return tuple(zip(*g))
def composite_density(dev,u,base,sub):
    a,b=base
    qq=a[:,None]+(b-a)[:,None]*np.linspace(0,1,sub+1)
    x,y=qq[:,:-1].ravel(),qq[:,1:].ravel()
    total=np.zeros_like(u)
    for i in range(0,len(x),40):
        total+=S.density_fixed_nodes(dev,u,-.13*S.Q,EF,(x[i:i+40],y[i:i+40]))
    return total
def boundary(out):
    dev=S.Device();nx=dev.doping(S.contact_density(dev,EF))
    ev=lambda u:S.density(dev,u,-.13*S.Q,EF,return_nodes=True)
    def step(u,n):return S.newton_direction(dev,u,n,nx)[0]/(2*S.Q)
    csvpath=out/"same_state_quadrature.csv"
    if not csvpath.exists():return None
    probe=rd(csvpath); raw=np.load(out/"b13_adaptive_aa3.npz")["iterates"]
    valid=[p for p in probe if int(p["k"])>0 and float(p["grid_swap_dU_V"])>0]
    if not valid:return None
    ix=int(max(valid,key=lambda p:float(p["grid_swap_dU_V"]))["k"])
    lo,hi=raw[ix-1].copy(),raw[ix].copy();seedlo=lo.copy();seedhi=hi.copy()
    _,g=ev(lo);left=partition(g)
    if left==partition(ev(hi)[1]):return None
    for j in range(38):
        mid=(hi+lo)/2
        if np.array_equal(mid,lo) or np.array_equal(mid,hi):break
        if partition(ev(mid)[1])==left:lo=mid
        else:hi=mid
    n0,g0=ev(lo);n1,g1=ev(hi)
    # Re-evaluate the same physical state on either set of quadrature nodes.
    n1old=S.density_fixed_nodes(dev,hi,-.13*S.Q,EF,g0)
    n0tight=S.density(dev,lo,-.13*S.Q,EF,eps=1e-6)
    n1tight=S.density(dev,hi,-.13*S.Q,EF,eps=1e-6)
    # The legacy adaptive loop has an eps-dependent depth cutoff, so a smaller
    # requested eps is not a convergence test. Refine a common mesh explicitly.
    edges=np.unique(np.concatenate([*g0,*g1]))
    mesh=(edges[:-1],edges[1:]);refined=[]
    for sub in (1,2,4,8):
        na=composite_density(dev,lo,mesh,sub);nb=composite_density(dev,hi,mesh,sub)
        sl=step(lo,na);sr=step(hi,nb)
        refined.append(dict(subdivision=sub,intervals=len(edges[:-1])*sub,R_lo=norm(sl),R_hi=norm(sr),
                            jump_V=norm(sl-sr),change_from_previous_V=None if sub==1 else norm(sr-prev)))
        prev=sr
    save_rows(out/"common_mesh_refinement.csv",refined)
    def parts(g):return {(complex(a),complex(b)) for a,b in zip(*g)}
    old,new=parts(g0),parts(g1)
    regions=[]
    for a,b in sorted(old^new,key=lambda z:z[0].real):
        if any(k[0].real<=a.real and k[1].real>=b.real for k in (old^new) if k!=(a,b)):continue
        def contribution(nodes):
            leaf=[z for z in nodes if a.real<=z[0].real and z[1].real<=b.real]
            na,nb=map(np.array,zip(*leaf))
            return S.density_fixed_nodes(dev,hi,-.13*S.Q,EF,(na,nb))
        change=contribution(new)-contribution(old)
        pts=np.linspace(a-2*(b-a),b+2*(b-a),2001)
        spec=S._integrand(dev,pts,dev.VR0+hi,dev.VL0+hi,-.13*S.Q,EF,dev.m1).real.sum(axis=1)
        p=int(np.argmax(spec)); L=np.where(spec[:p]<spec[p]/2)[0];R=np.where(spec[p+1:]<spec[p]/2)[0]
        E=lambda k:float(((k*S.H_BAR)**2/(2*dev.m1*S.EV)).real)
        # FWHM refers to the sampled, spatially integrated density integrand,
        # not the peak width in an applied-bias I-V curve.
        width=abs(E(pts[p+1+R[0]])-E(pts[L[-1]])) if L.size and R.size else None
        regions.append(dict(k_left=a.real,k_right=b.real,norm_dn=float(np.linalg.norm(change)),
                            energy_span_eV=abs(E(a)-E(b)),kinetic_peak_eV=E(pts[p]),sampled_FWHM_eV=width,
                            source_side="left" if a.real>=0 else "right"))
        np.savez_compressed(out/f"boundary_spectrum_{len(regions)}.npz",k=pts,density_integrand=spec)
    if regions:save_rows(out/"boundary_intervals.csv",regions)
    np.savez_compressed(out/"boundary_bracket.npz",lo=lo,hi=hi,seed_lo=seedlo,seed_hi=seedhi)
    result=dict(trajectory_pair=ix,bracket_inf_V=norm(hi-lo)/S.Q,intervals_lo=len(g0[0]),intervals_hi=len(g1[0]),
                R_lo=norm(step(lo,n0)),R_hi=norm(step(hi,n1)),
                adaptive_jump_V=norm(step(hi,n1)-step(lo,n0)),
                frozen_jump_V=norm(step(hi,n1old)-step(lo,n0)),
                tighter_jump_V=norm(step(hi,n1tight)-step(lo,n0tight)),
                density_jump_l2=float(np.linalg.norm(n1-n0)),common_mesh=refined,regions=regions)
    dump(out/"boundary.json",result)
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument("directory",type=Path);base=ap.parse_args().directory;out=base/"full"
    assert (base/"complete.json").exists()
    rows=rd(out/"summary.csv"); assert len(rows)==12
    info=boundary(out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout="constrained")
    for j,grid in enumerate(("adaptive","fixed_u0")):
        for rule in RULES:
            history=rd(out/f"b13_{grid}_{rule}.csv")
            for i,col in enumerate(("step_norm_V","algebraic_inf")):
                ax=axes[i,j];ax.semilogy([float(r[col]) for r in history],label=rule,alpha=.87)
                ax.set(xlabel="Density evaluation (zero-based)",ylabel=["Unmixed correction norm (V)","Algebraic residual (in solver units)"][i])
        axes[0,j].axhline(TOL,c=".3",ls=":",lw=1)
        axes[0,j].set_title(grid.replace("_"," "))
    axes[0,0].legend(ncol=2,fontsize=7)
    fig.savefig(out/"norms_and_residuals.png",dpi=170);plt.close(fig)
    body=["# 0.13 V：积分节点与势能更新对照","",
          "所有组合使用同一传统扫描的入口势能。own 指该组离散积分规则的停止判据；certified 还要求用原自适应 TMM 在返回势能处通过同一判据。仪器化采样和复核不用于论文加速比。","",
          "|积分|更新|求值数|own|自适应复核 R (V)|可作候选参考|",
          "|---|---|---:|---|---:|---|"]
    for r in rows:body.append(f"|{r['grid']}|{r['update']}|{r['evals']}|{r['own_status']}|{float(r['adaptive_R']):.4g}|{r['certified']}|")
    body+=["","guard3 在差分矩阵条件数超过 1e6 或本步校正范数超过前一步 1.5 倍时，清除混合历史并重置松弛。固定节点使用入口势能的区间，不是收敛后重建的网格。"]
    if info:
        body+=["",f"局部沿原 AA3 轨迹夹逼节点切换：两侧势能差 {info['bracket_inf_V']:.3g} V；原自适应校正向量的差为 {info['adaptive_jump_V']:.3g} V，同一固定分区为 {info['frozen_jump_V']:.3g} V，收紧积分容差后为 {info['tighter_jump_V']:.3g} V。诊断只针对所取的局部跨界点，不是不存在其他根或其他分区跳变的证明。"]
        body+=["",f"等分公共网格至八倍后，两侧校正向量差为 {info['common_mesh'][-1]['jump_V']:.3g} V。旧积分器同时根据分配给子区间的容差强制停止，因此 same_state_quadrature.csv 的 R_precise 只是设置 eps=1e-6 的敏感性对照，不是高精度参考值。显式公共网格加密结果另见 common_mesh_refinement.csv。"]
        for rr in info["regions"]:
            if rr["sampled_FWHM_eV"] is not None:
                body+=["",f"切换区间宽 {1000*rr['energy_span_eV']:.3g} meV；其中 {rr['source_side']} 入射的密度积分被积函数峰的采样半高全宽为 {1000*rr['sampled_FWHM_eV']:.3g} meV。该宽度不是 I–V 峰宽或态寿命。固定全步及半步也未通过原协议；节点切换对未混合校正的影响有直接证据，不能将故障单归于 Anderson。"]
    valid=[r for r in rows if r["certified"]=="True"]
    for r in valid:
        body.append(f"\n{r['grid']} / {r['update']} 的候选参考 J（原程序单位）={float(r['J']):.8g}；纯 FNO 相对势能误差 {float(r['relU_FNO']):.4g}、相对电流误差 {float(r['relJ_FNO']):.4g}。同名 NPZ 保存势能。")
    if not valid:body+=["","未取得满足原自适应方程容差的参考态，不给出该点的 FNO 相对参考误差。"]
    (out/"REPORT.md").write_text("\n".join(body)+"\n",encoding="utf-8")
if __name__=="__main__":main()
