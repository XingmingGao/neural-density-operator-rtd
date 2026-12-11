"""Physical density Jacobians and derivatives of a ONE-state map, not AA."""
from pathlib import Path
from core import REF, SRC, ahash, load, np, readj, save, sha


def identity(r,c,i,ref_sha,solver_sha):
    return dict(c=c,i=i,ef_internal=r["Ef"],bias_V=float(r["ub"]),f0=float(r["F0"]),
                u_sha256=ahash(r["u"]),ref_sha256=ref_sha,solver_sha256=solver_sha,
                h=1e-5,units="solver_density / (1e-19 J)",grid="dx=1nm; 136 nodes; T=300K",
                axes="row=n[1:135], column=U[1:135], ascending x; fixed boundaries",
                quadrature="central difference on adaptive nodes frozen at conventional U*")


def checked(p,key):
    meta,a=load(p)
    d=a["Dn"]
    if (meta["identity"]!=key or d.shape!=(134,134) or not np.isfinite(d).all()
            or d.dtype!=np.float64 or ahash(d)!=meta["matrix_sha256"]):
        raise RuntimeError("reference Jacobian identity, ordering, or integrity mismatch: "+str(p))
    return d,meta["origin"]


class RefCache:
    def __init__(self,directory,index=None):
        self.directory=directory
        self.rh,self.sh=sha(REF),sha(SRC/"solver.py")
        self.entries={}
        if index:
            index=Path(index).resolve()
            for row in readj(index)["entries"]:
                k=(row["c"],row["i"])
                if k in self.entries:
                    raise ValueError("duplicate external reference site")
                self.entries[k]=(index.parent/row["path"],row["sha256"])

    def get(self,s,dev,r,c,i):
        key=identity(r,c,i,self.rh,self.sh)
        dest=self.directory/f"ef{c}_b{i:02}.npz"
        if dest.exists():
            return checked(dest,key)
        u,vl,ef=r["u"],-r["ub"]*s.Q,r["Ef"]
        ns,nodes=s.density(dev,u,vl,ef,return_nodes=True)
        fixed=s.density_fixed_nodes(dev,u,vl,ef,nodes)
        np.testing.assert_allclose(ns,fixed,rtol=1e-10,atol=1e-14)
        h=key["h"]
        def col(j):
            delta=np.zeros_like(u)
            delta[j+1]=h
            return ((s.density_fixed_nodes(dev,u+delta,vl,ef,nodes)-
                     s.density_fixed_nodes(dev,u-delta,vl,ef,nodes))/(2*h))[1:-1]
        if (c,i) in self.entries:
            p,file_hash=self.entries[c,i]
            if sha(p)!=file_hash:
                raise ValueError("external matrix file hash mismatch")
            dn,_=checked(p,key)
            for j in (0,67,133):
                np.testing.assert_allclose(dn[:,j],col(j),rtol=1e-8,atol=1e-12)
            origin="verified_archive"
        else:
            dn=np.column_stack([col(j) for j in range(134)])
            origin="computed"
        if not np.isfinite(dn).all():
            raise ArithmeticError("nonfinite conventional density Jacobian")
        save(dest,dict(identity=key,origin=origin,matrix_sha256=ahash(dn)),Dn=dn)
        return checked(dest,key)


def density_jac(net,u,f0,variant):
    """AD through deployed channels, frozen weights, actual post-transform."""
    import torch
    if list(net.input_names).count("u")!=1:
        raise ValueError("ambiguous potential channel")
    ch=list(net.input_names).index("u")
    x=torch.as_tensor(net.channels(u,f0),dtype=net.dtype,device="cpu")
    def forward(ui):
        if hasattr(net,"evaluation_density_tensor"):
            boundary=torch.as_tensor(u,dtype=ui.dtype)
            return net.evaluation_density_tensor(torch.cat((boundary[:1],ui,boundary[-1:])),f0)[1:-1]
        inputs=x.clone()
        # Match channels()' float64 normalization before the network's float32 cast.
        inputs[0,ch,1:-1]=((ui-float(net.stats["u_mean"]))/float(net.stats["u_std"])).to(net.dtype)
        return net.inverse(net.model(inputs)[:,0,:])[0,1:-1]
    phys=torch.as_tensor(u[1:-1],dtype=torch.float64)
    y=forward(phys).detach().numpy()
    n=net(u,f0)
    np.testing.assert_allclose(y,n[1:-1],rtol=2e-6,atol=1e-12)
    dn=torch.autograd.functional.jacobian(forward,phys).detach().numpy().astype(float,copy=False)
    if not np.isfinite(dn).all():
        raise ArithmeticError("nonfinite surrogate Jacobian")
    smooth="smooth_transform" if variant=="A" else "raw_unavailable"
    if variant!="A" and hasattr(net,"raw_inverse_unclamped"):
        raw=net.raw_inverse_unclamped(u,f0)[1:-1]
        if np.isfinite(raw).all():
            smooth="clamp_kink_subgradient" if np.any(raw==0) else "differentiable_at_site"
    return n,dn,smooth


def map_derivatives(A,beta,q2,n,d,dn):
    # B=A-beta diag(n); DB[v]d=-beta diag(d) Dn v. Keep it away from exact roots.
    B=A-beta*np.diag(n)
    J=A+q2*dn
    ident=np.eye(len(d))
    rhs=np.column_stack((J,J+beta*d[:,None]*dn))
    root,actual=np.hsplit(np.linalg.solve(B,rhs),2)
    return ident-.5*root,ident-.5*actual


def diag_site(s,dev,net,u,f0,variant,reference_dn=None):
    n,dn,smooth=density_jac(net,u,f0,variant)
    d,r,_=s.newton_direction(dev,u,n,dev.doping(f0))
    diag,lo,up=dev.A
    a=np.diag(diag)+np.diag(lo,-1)+np.diag(up,1)
    paper,actual=map_derivatives(a,s.Q**2/s.KT,s.Q**2,n[1:-1],d,dn)
    rho=lambda m: float(np.max(abs(np.linalg.eigvals(m))))
    result=dict(status="ok",ad_status=smooth,algebraic_inf=float(np.linalg.norm(r,np.inf)),
                step_V=float(np.linalg.norm(d,np.inf)/(2*s.Q)),rho_paper_fixedpoint=rho(paper),
                rho_map=rho(actual),u_sha256=ahash(u))
    if reference_dn is not None:
        norm=float(np.linalg.norm(reference_dn,ord=2))
        result["jac_rel_induced2"]=float(np.linalg.norm(dn-reference_dn,ord=2)/norm) if norm else None
    return result
