"""One serial source-bound batch; default 'check' has no physics or inference."""
import argparse
from contextlib import contextmanager
import os
import pickle
import sys
import time
sys.dont_write_bytecode=True
import domain as E
from domain import C,D,np


@contextmanager
def lock():
    with (E.HERE/"evaluation.lock").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


class Runtime:
    def __init__(self,api):
        self.api=api
        orig=E.module("stage21_reader",E.PREV/"run.py")
        self.s,self.dev,self.matrix,self.pools=orig.init()
        self.refs=C.references()
        self.quiet=E.Quiet()
        self.tables=E.module("offline_metrics",E.PREV/"tables.py")
        self.f0={c:float(self.s.contact_density(self.dev,ef)) for c,ef in enumerate(C.EFS)}
        np.testing.assert_allclose(list(self.f0.values()),[self.refs[c,0]["F0"] for c in range(4)],
                                   rtol=1e-12,atol=1e-14)

    def load(self,r):
        n=self.api.load_variant(r["name"],seed=r["seed"],criterion=r["criterion"],device="cpu")
        if E.model_digest(n)!=r["model_state_sha256"]:
            raise RuntimeError("deployment changed during evaluation")
        n.evaluation_density_tensor=lambda u,f0:self.api.density_tensor(n,u,f0)
        return n

    def density(self,c,i,net):
        if net is not None:
            return net
        vl=-(i/100)*self.s.Q
        return lambda u,f0:self.s.density(self.dev,u,vl,C.EFS[c])

    def warm(self,net):
        z=np.zeros(self.dev.J+1)
        f0=self.f0[0]
        self.s.newton_direction(self.dev,z,self.density(0,0,net)(z,f0),self.dev.doping(f0))
        if any(p["num_threads"]!=1 for p in self.pools()):
            raise RuntimeError("threadpool left single-thread setting")

    def wait_quiet(self):
        while (pids:=self.quiet.blockers()):
            E.progress("waiting_for_quiet",competing_pids=pids)
            time.sleep(20)

    def scan(self,phase,r,net,rule,keys):
        dest=E.OUT/phase/r["id"]
        self.warm(net)
        start=time.monotonic()
        for c,i in keys:
            p=C.point_path(dest,rule,c,i)
            if p.exists():
                continue
            head=dict(c=c,i=i,rule=rule,id=r["id"],bias_V=i/100,ef_internal=C.EFS[c])
            if i:
                prev,a=C.load(C.point_path(dest,rule,c,i-1))
                if prev["status"] not in ("budget","converged"):
                    C.save(p,dict(**head,status="not_reached",reason=prev["status"],inherited_gap=True))
                    continue
                u0=a["u"]+self.dev.bias_increment()
                gap=prev["status"]!="converged" or prev["inherited_gap"]
            else:
                u0=np.zeros(self.dev.J+1)
                gap=False
            f0=self.f0[c]
            density=self.density(c,i,net)
            while True:
                self.wait_quiet()
                if i%6==0 or (c,i)==(1,13):
                    E.progress(phase,id=r["id"],rule=rule,c=c,i=i,elapsed_scan_s=time.monotonic()-start)
                wall=time.time()
                u,rec=C.solve(self.s,self.dev,density,f0,self.dev.doping(f0),u0,rule,self.matrix.proposal)
                if not self.quiet.blockers():
                    break
                print("Discarding noisy measurement and retrying",head,flush=True)
            try:
                arr=C.endpoint(self.s,self.dev,density,u,self.refs[c,i],rec)
            except (ArithmeticError,np.linalg.LinAlgError) as exc:
                rec.update(status="endpoint_numerical_failure",error=repr(exc))
                arr={}
            C.save(p,dict(**head,**rec,timed_start_epoch=wall,inherited_gap=bool(gap)),u=u,u0=u0,**arr)
            if rec["status"]!="converged" or i==35:
                print(phase,r["id"],rule,c,i,rec["status"],rec["updates"],round(rec["t_loop_s"],4),flush=True)

    def radius(self,phase,r,net,rule,c,i,prior):
        folder=E.OUT/phase/r["id"]
        p=folder/"rho"/rule/f"ef{c}_b{i:02}.json"
        if p.exists():
            return C.readj(p)
        row,a=C.load(C.point_path(folder,rule,c,i))
        res=dict(c=c,i=i,rule=rule,status="no_converged_endpoint",source="none")
        if row["status"]=="converged":
            u=a["u"]
            res["u_sha256"]=C.ahash(u)
            prior_scope=(prior/"full") if prior else None
            if prior_scope and phase=="full":
                oldp=prior_scope/"diagnostics"/rule/f"ef{c}_b{i:02}.json"
                if oldp.is_file():
                    old=C.readj(oldp)
                    oldrow,olda=C.load(C.point_path(prior_scope,rule,c,i))
                    if (old["status"]=="ok" and oldrow["status"]=="converged"
                            and old["u_sha256"]==res["u_sha256"] and np.array_equal(a["n"],olda["n"])
                            and np.array_equal(u,olda["u"])):
                        res.update(old,source="bound_prior_endpoint",source_json_sha256=C.sha(oldp))
            if res["source"]=="none":
                try:
                    variant="A" if r["name"]=="AC" else "baseline"
                    measures=D.diag_site(self.s,self.dev,net,u,self.f0[c],variant)
                    res.update(measures,source="fresh_endpoint_AD")
                except (ArithmeticError,np.linalg.LinAlgError) as exc:
                    res.update(status="numerical_failure",source="fresh_endpoint_AD",error=repr(exc))
        C.writej(p,res)
        return res

    def smoke(self,models):
        p=E.OUT/"smoke_gate.json"
        if p.exists() and C.readj(p)["passed"]:
            return
        pilot=[]
        for r in models:
            tmm=r["id"]=="TMM"
            net=None if tmm else self.load(r)
            for rule in (("aa_aitken",) if tmm else C.RULES):
                self.scan("smoke",r,net,rule,C.SMOKE)
                for c,i in C.SMOKE:
                    row,a=C.load(C.point_path(E.OUT/"smoke"/r["id"],rule,c,i))
                    if tmm:
                        arch=pickle.loads((C.MATRIX_DATA/f"aa_aitken_TMM_s0_ef{c}.pkl").read_bytes())[i]
                        if row["updates"]!=arch["updates"] or not arch["ok"] or row["status"]!="converged":
                            raise RuntimeError("TMM AA smoke fails archived algorithm parity")
                        np.testing.assert_allclose(a["u"],arch["u"],atol=1e-11,rtol=1e-9)
                    if row["status"]=="converged":
                        if not (row["calls"]==row["updates"]+1 and row["endpoint_step_V"]<C.TOL
                                and row["t_loop_s"]>0 and np.isfinite(a["n"]).all()
                                and np.allclose(a["u"][[0,-1]],[0,-i*C.Q/100],rtol=0,atol=1e-12)):
                            raise RuntimeError("smoke: endpoint/count failure")
                        if not tmm:
                            rho=self.radius("smoke",r,net,rule,c,i,None)
                            if rho["status"]!="ok":
                                raise RuntimeError("cannot exercise endpoint AD in smoke")
                    elif not tmm:
                        # Legitimate numerical failures are not implementation failures.
                        # Still exercise deployment AD at a finite reference state.
                        D.density_jac(net,self.refs[c,i]["u"],self.f0[c],"A" if r["name"]=="AC" else "baseline")
                    pilot.append(dict(id=r["id"],rule=rule,c=c,i=i,status=row["status"]))
        C.writej(p,dict(passed=True,sites=C.SMOKE,checks=pilot,threads=1,wall=time.time()))

    def scientific(self,r,net):
        folder=E.OUT/"full"/r["id"]
        prior=E.exact_prior(r)
        if prior:
            # Bind transform parity by fresh density and derivative at smoke endpoints.
            for rule in C.RULES:
                for c,i in C.SMOKE:
                    old=C.readj(prior/"full"/"diagnostics"/rule/f"ef{c}_b{i:02}.json")
                    new=C.readj(E.OUT/"smoke"/r["id"]/"rho"/rule/f"ef{c}_b{i:02}.json")
                    if (old.get("u_sha256")!=new.get("u_sha256") or old["status"]!=new["status"]
                            or not np.isclose(old.get("rho_map",np.nan),new.get("rho_map",np.nan),rtol=1e-7,atol=1e-10)):
                        prior=None
                        break
                if prior is None: break
        if not (folder/"offline.json").exists():
            if prior and C.sha(E.PREV/"tables.py")==C.readj(E.OLD/"protocol.json")["hashes"][(E.PREV/"tables.py").relative_to(E.ROOT).as_posix()]:
                old=C.readj(prior/"offline.json")
                if old["dataset_sha256"]!=C.readj(E.JCP/"probe.json")["artifacts"]["dataset"]["sha256"]:
                    raise ValueError("stale offline dataset")
                C.writej(folder/"offline.json",dict(old,source="bound_prior_offline",
                         source_sha256=C.sha(prior/"offline.json"),source_path=prior.relative_to(E.ROOT).as_posix()))
            else:
                self.tables.offline(folder,net,r["id"])
        for rule in C.RULES:
            for c,i in C.GRID:
                if i==0:
                    self.wait_quiet()
                    E.progress("rho",id=r["id"],rule=rule,c=c)
                self.radius("full",r,net,rule,c,i,prior)
        print("diagnostics complete:",r["id"],flush=True)


def main(mode):
    api=E.module("step1_training_api",E.TRAIN/"phase3_api.py")
    state=E.train_state()
    if mode=="check":
        refs=C.references()
        cat=E.inventory(api)
        print("read-only; valid paper references:",sum(r["converged"] for r in refs.values()),
              "training:",state.get("status"),"entries ready:",sum(r["status"]=="ready" for r in cat))
        return
    with lock():
        quiet=E.Quiet()
        if mode=="queue":
            while True:
                state=E.train_state()
                blocked=quiet.blockers()
                E.progress("waiting_for_step1_training",training=state,competing_pids=blocked)
                if state.get("status")=="complete" and not blocked:
                    time.sleep(10)
                    if not quiet.blockers(): break
                time.sleep(20)
        if E.train_state().get("status")!="complete":
            raise RuntimeError("training has not finished")
        quiet.require()
        rt=Runtime(api)
        rows=E.bind_catalog(api,E.inventory(api))
        ready=[r for r in rows if r["status"]=="ready"]
        unique=[r for r in ready if r["measured_as"]==r["id"]]
        if not any(r["name"] in ("C","C_REPLAY") and r["seed"]==50 and r["criterion"]==E.SELECT[1] for r in ready):
            raise ValueError("missing seed-50 C physical selector/replay; do not substitute the loss checkpoint")
        C.bind(E.OUT/"protocol.json",E.protocol(rows))
        tmm=dict(id="TMM")
        rt.smoke([tmm,*unique])
        print("three-condition smoke passed for TMM and",len(unique),"unique model deployments",flush=True)
        rt.scan("full",tmm,None,"aa_aitken",C.GRID)
        for r in unique:
            net=rt.load(r)
            for rule in C.RULES:
                rt.scan("full",r,net,rule,C.GRID)
            print("timings complete:",r["id"],flush=True)
        C.writej(E.OUT/"timing_complete.json",dict(epoch=time.time(),methods=1+2*len(unique),fresh_reference=True))
        for r in unique:
            rt.scientific(r,rt.load(r))
        import aggregate
        aggregate.finish(rows)
        E.progress("complete",output=E.OUT.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",nargs="?",default="check",choices=("check","run","queue"))
    args=parser.parse_args()
    try:
        main(args.mode)
    except Exception as exc:
        if args.mode!="check":
            E.progress("review_required",error=repr(exc))
        raise
