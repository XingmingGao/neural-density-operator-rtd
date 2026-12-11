"""Numerical stages, called only by the budget supervisor."""
import importlib.util
import os
import sys
import time
from datetime import datetime, timezone

from design import (CAP, EFS, ENGINE, EV, METHODS, OUT, RUN, SCALE, SMOKE, TOL, archives,
                    grid, indices, load, np, paired, path, ratio, readj, save, select, writej,
                    equilibrium_current_ok, zero_current_band)


def event(action, **kwargs):
    import json
    with (OUT/"events.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), action=action, **kwargs),
                         allow_nan=False), file=f)


def active(**data):
    writej(OUT/"active.json", data)


class Physics:
    def __init__(self):
        spec = importlib.util.spec_from_file_location("matrix5", ENGINE)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        self.dev, self.sur, _ = m.init(RUN)
        self.m, self.s = m, m.S
        import torch
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
        writej(OUT/"runtime.json",dict(pools=pools,torch_threads=torch.get_num_threads(),
               torch_interop=torch.get_num_interop_threads(),device=str(self.sur.device)))
        if (torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1
                or any(p["num_threads"] != 1 for p in pools) or self.sur.device != "cpu"
                or self.s.T_K != 300 or self.s.KT != self.s.K_B*300 or self.dev.J != 135
                or self.dev.dx != 1 or self.s.Q != EV or m.TOL != TOL or m.LIMIT != CAP):
            raise RuntimeError("paper/device/thread mismatch")
        self.arc, self.f0 = archives(), {}
        self.contact(0)
        t = self.m.Case(self.dev,self.sur,EFS[0],self.f0[0],self.dev.doping(self.f0[0]),0.)
        z = np.zeros(self.dev.J+1)
        for neural in (False, True):
            t.direction(z, t.density(z, neural))

    def contact(self, c):
        if c not in self.f0:
            self.f0[c] = float(self.s.contact_density(self.dev,EFS[c]))
            if not np.isfinite(self.f0[c]) or self.f0[c] <= 0:
                raise ArithmeticError("invalid equilibrium contact")
        return self.f0[c]

    def start(self,c,i,m):
        if i == 0:
            return np.zeros(self.dev.J+1),"zero",False
        if i == 36:
            r = self.arc[c,35,m]
            gap = any(not self.arc[c,j,m]["ok"] for j in range(36))
            return r["u"] + self.dev.bias_increment(),"archive_35",gap
        prev, arrays = load(path(c,i-1,m))
        if not prev["can_continue"]:
            return None,prev["status"],True
        return arrays["u"]+self.dev.bias_increment(),prev["status"],prev["gap"] or not prev["ok"]

    def solve(self,c,i,m):
        dest = path(c,i,m)
        if dest.exists():
            return
        started = time.monotonic()
        u, source, gap = self.start(c,i,m)
        head = dict(c=c,i=i,method=m,start_source=source,gap=bool(gap),ok=False,can_continue=False,
                    cap=CAP,tol=TOL,J_raw=None,J_A_cm2=None,tmm=0,nn=0,updates=0)
        active(stage="solve",c=c,i=i,method=m,progress=0)
        event("begin",stage="solve",c=c,i=i,method=m,start_source=source)
        if u is None:
            save(dest,dict(**head,status="not_reached",seconds=0))
            return
        try:
            f0 = self.contact(c)
        except (ArithmeticError,np.linalg.LinAlgError) as exc:
            save(dest,dict(**head,status="contact_numerical_failure",exception=repr(exc),
                           seconds=time.monotonic()-started),u0=u)
            event("contact_numerical_failure",c=c,i=i,method=m,error=repr(exc))
            return
        case = self.m.Case(self.dev,self.sur,EFS[c],f0,self.dev.doping(f0),i/100)
        original = case.density
        def density(v, neural):
            if case.k and case.k%32 == 0:
                elapsed=time.monotonic()-t
                active(stage="solve",c=c,i=i,method=m,progress=case.k,tmm=case.tmm,nn=case.nn,
                       elapsed_s=elapsed,remaining_if_hits_cap_s=(CAP-case.k)*elapsed/case.k)
            return original(v, neural)
        case.density = density
        t = time.monotonic()
        try:
            uf, passed, st, r = case.run(u.copy(),"aa_aitken",m)
        except (ArithmeticError,np.linalg.LinAlgError) as exc:
            uf, passed, st, r = u, False, "numerical_exception", np.nan
            head["exception"] = repr(exc)
        tloop = time.monotonic()-t
        finite = bool(np.isfinite(uf).all())
        head.update(t_loop=tloop,tmm=case.tmm,nn=case.nn,updates=case.k,f0=f0,
                    last_checked_step=float(case.tail[-1][2]) if case.tail and np.isfinite(case.tail[-1][2]) else None)
        arr = dict(u0=u,u=uf)
        if passed and finite:
            # Independent endpoint check, outside loop counts and timing.
            try:
                n = self.s.density(self.dev,uf,case.vl,EFS[c]) if m=="TMM" else self.sur(uf,f0)
                d,rvec,_ = self.s.newton_direction(self.dev,uf,n,case.nx)
                check = float(.5*np.linalg.norm(d,np.inf)/EV)
                raw = float(self.s.current_density(self.dev,uf,case.vl,EFS[c]))
            except (ArithmeticError,np.linalg.LinAlgError) as exc:
                head["exception"] = repr(exc)
                n,rvec,check,raw = np.array([np.nan]),np.array([np.nan]),np.nan,np.nan
            if (np.isfinite(n).all() and np.isfinite(rvec).all() and check < TOL
                    and np.isfinite(raw) and np.isclose(r,check, rtol=1e-9, atol=1e-14)
                    and np.allclose(uf[[0,-1]],[0,-i/100*EV],atol=1e-12,rtol=0)):
                head.update(ok=True,J_raw=raw,J_A_cm2=raw*SCALE,check_step=check,
                            algebraic_inf=float(np.linalg.norm(rvec,np.inf)))
                arr.update(n=n,r=rvec)
            else:
                st = "endpoint_check_failed"
        head.update(status=st,can_continue=finite and (head["ok"] or st=="budget"),
                    seconds=time.monotonic()-started)
        save(dest,head,**arr)
        event("end",**head)

    def jac(self,c,i):
        dest = path(c,i,"jac")
        if dest.exists():
            return load(dest)[0]
        ref, a = load(path(c,i,"TMM"))
        fno, b = load(path(c,i,"FNO"))
        active(stage="jac",c=c,i=i,progress=0)
        t = time.monotonic()
        if not ref["ok"] or not fno["ok"]:
            info = dict(status="no_pair",ref=ref["status"],fno=fno["status"],seconds=0)
            save(dest,info)
            return info
        part = path(c,i,"columns")
        try:
            J = self.dev.J
            u, uh, ef, vl = a["u"], b["u"], EFS[c], -i/100*EV
            ns,nodes = self.s.density(self.dev,u,vl,ef,return_nodes=True)
            fixed = self.s.density_fixed_nodes(self.dev,u,vl,ef,nodes)
            if not np.allclose(fixed, ns, rtol=1e-10, atol=1e-14) or not np.allclose(ns,a["n"],atol=1e-14,rtol=1e-11):
                raise ArithmeticError("reference quadrature mismatch")
            old, data = load(part) if part.exists() else (dict(cols=0,seconds=0),{})
            dn = data.get("dn",np.zeros((J-1,J-1)))
            h = 1e-5
            for col in range(old["cols"],J-1):
                du = np.zeros(J+1)
                du[col+1] = h
                n1 = self.s.density_fixed_nodes(self.dev,u+du,vl,ef,nodes)
                n2 = self.s.density_fixed_nodes(self.dev,u-du,vl,ef,nodes)
                dn[:,col] = ((n1-n2)/(2*h))[1:-1]
                if not np.isfinite(dn[:,col]).all():
                    raise ArithmeticError(f"nonfinite Jacobian column {col}")
                if (col+1)%16 == 0 or col in (1,J-2):
                    sec = old["seconds"]+time.monotonic()-t
                    save(part,dict(cols=col+1,seconds=sec),dn=dn)
                    active(stage="jac",c=c,i=i,progress=col+1,projected_seconds=sec*(J-1)/(col+1))
            diag,lo,hi = self.dev.A
            jac = np.diag(diag)+np.diag(lo,-1)+np.diag(hi,1)+EV**2*dn
            nt = self.s.density(self.dev,uh,vl,ef)
            nh = self.sur(uh,self.contact(c))
            nx = self.dev.doping(self.contact(c))
            rh = self.s.newton_direction(self.dev,uh,nh,nx)[1]
            rs = self.s.newton_direction(self.dev,u,ns,nx)[1]
            eta = (nh-nt)[1:-1]
            rhs = rh-EV**2*eta
            pred, residual_effect = np.linalg.solve(jac,np.column_stack((rhs,rs))).T
            e = (uh-u)[1:-1]
            nrm = np.linalg.norm
            actual = float(nrm(e))
            noise = max(float(nrm(residual_effect)), 64*np.finfo(float).eps*max(1,nrm(u)))
            near = actual <= noise
            info = dict(status="noise_floor" if near else "ok",actual=actual,pred=float(nrm(pred)),
                        vector_gap=None if near else ratio(nrm(pred-e),actual),
                        ref_adjusted_gap=None if near else ratio(nrm(pred-residual_effect-e),actual),
                        abs_vector_gap=float(nrm(pred-e)),noise_floor=noise,ref_r=float(nrm(rs)),
                        fno_r=float(nrm(rh)),condJ=float(np.linalg.cond(jac)),eta_rel=ratio(nrm(nh-nt),nrm(nt)),
                        fixed_density_calls=2*(J-1)+1,seconds=old["seconds"]+time.monotonic()-t)
            if not all(np.isfinite(v) for v in info.values() if isinstance(v,float)):
                raise ArithmeticError("nonfinite endpoint diagnostic")
            save(dest,info,e=e,p_lin=pred,p_ref_adjusted=pred-residual_effect,r_hat=rh,r_star=rs,
                 eta=eta,n_true_at_hat=nt,rhs=rhs,jac=jac)
        except (ArithmeticError,np.linalg.LinAlgError) as exc:
            info=dict(status="jac_numerical_failure",reason=repr(exc),seconds=time.monotonic()-t)
            save(dest,info)
        event("jac_end",c=c,i=i,**info)
        return info

    def currents(self,c,m):
        y = np.full(indices(c).stop,np.nan)
        if c<4:
            for i in range(36):
                rec = self.arc[c,i,m]
                if rec["ok"]:
                    y[i] = rec["J"]*SCALE
        for i in indices(c):
            r = load(path(c,i,m))[0]
            if r["ok"]:
                y[i] = r["J_A_cm2"]
        return y

    def smoke(self):
        if (OUT/"smoke_gate.json").exists():
            return readj(OUT/"smoke_gate.json")["passed"]
        checks, costs, zero_rows = [], [], []
        band = zero_current_band(self.arc)
        for c,i in SMOKE:
            for m in METHODS:
                self.solve(c,i,m)
            t,f = [load(path(c,i,m)) for m in METHODS]
            metrics = paired(t,f,i)
            checks.append(bool(t[0]["ok"] and f[0]["ok"] and t[0]["tmm"]==t[0]["updates"]+1
                               and f[0]["nn"]==f[0]["updates"]+1 and t[0]["nn"]==f[0]["tmm"]==0
                               and metrics and all(metrics[k] is not None for k in ("u_rel","n_rel","e_Q"))
                               and all(np.min(q[1]["n"]) >= 0 and q[0]["f0"]>0 for q in (t,f))
                               and (metrics["e_J_c"] is not None and t[0]["J_raw"]>0 and f[0]["J_raw"]>0 if i else
                                    all(equilibrium_current_ok(q[0]["J_raw"],band["atol_raw"]) for q in (t,f)))))
            if not i:
                zero_rows.append(dict(c=c,TMM_raw=t[0]["J_raw"],FNO_raw=f[0]["J_raw"]))
            costs.append(t[0]["seconds"]+f[0]["seconds"])
            event("pilot_pair",c=c,i=i,seconds=costs[-1],passed=checks[-1])
        j = self.jac(*SMOKE[0]) if all(checks) else {"status":"not_attempted","seconds":0}
        scan_eta = sum(n*sec for n,sec in zip((39,35,35),costs))
        remaining = float(os.environ["EXP5_END"])-time.time()
        info = dict(point_checks=checks,pilot=j,seconds_by_smoke_pair=costs,
                    zero_bias_gate=band,zero_bias_currents=zero_rows,
                    estimated_remaining_scan_s=scan_eta,estimated_remaining_jac_s=29*j["seconds"],
                    remaining_worker_s=remaining,
                    passed=all(checks) and j["status"]=="ok" and scan_eta < remaining,
                    note="Three-condition extrapolation, not a bound; zero-bias Ef pilot costs may be atypical.")
        writej(OUT/"smoke_gate.json",info)
        event("smoke_gate",**info)
        return info["passed"]

    def full(self):
        for idx,(c,i) in enumerate(grid(),1):
            for m in METHODS:
                self.solve(c,i,m)
            if idx%6 == 0:
                done = [sum(load(path(k,j,m))[0]["seconds"] for m in METHODS) for k,j in grid()[:idx]]
                event("estimate",pairs=idx,scan_s=(112-idx)*float(np.mean(done)),
                      recent_scan_s=(112-idx)*float(np.mean(done[-12:])))
        plan = [(c,i,roles) for c in range(6) for i,roles in select(c,self.currents(c,"TMM")).items()]
        # Schedule first representative of every curve before its second, etc.
        plan = [p for k in range(5) for c in range(6) for p in [p for p in plan if p[0]==c][k:k+1]]
        writej(OUT/"selection.json",plan)
        for c,i,_ in plan:
            self.jac(c,i)
        active(stage="finished")


def main(stage):
    engine = Physics()
    if stage in ("smoke","all"):
        if not engine.smoke():
            return 3
    if stage in ("full","all"):
        gate = OUT/"smoke_gate.json"
        if not gate.exists() or not readj(gate)["passed"]:
            raise RuntimeError("full requires successful physical smoke")
        engine.full()
    return 0


if __name__=="__main__":
    if not os.environ.get("EXP5_END") or not os.environ.get("EXP5_TOKEN"):
        sys.exit("Use run.py (cumulative wall budget required).")
    # In case the supervisor itself is killed, leave no detached solver running.
    import threading
    def leased():
        try:
            return (time.time()<float(os.environ["EXP5_END"])
                    and (readj(OUT/"budget.json").get("lease") or {}).get("token")==os.environ["EXP5_TOKEN"])
        except (OSError,ValueError):
            return False
    if not leased():
        sys.exit("Invalid or expired supervisor lease.")
    def watchdog():
        while leased():
            time.sleep(.5)
        os._exit(124)
    threading.Thread(target=watchdog,daemon=True).start()
    sys.exit(main(sys.argv[1]))
