"""Stage 2.1 evaluation. Default 'check' never imports a model or runs physics."""
import argparse
import contextlib
import importlib.util
import os
import pickle
import platform
import re
import sys
from time import time

sys.dont_write_bytecode=True
import core as C
import spectra as D


@contextlib.contextmanager
def exclusive():
    with (C.HERE/"evaluation.lock").open("a+b") as f:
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


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quiet():
    pids=C.blockers()
    if pids:
        raise RuntimeError(f"training/experiment CPU conflict (PID {pids}); timing paused. Resume in a quiet window.")


def deploy(name):
    if name=="B":
        from b_release import attest
        attest()  # BEFORE invoking even the model loader; never test a legacy MAE-B.
    api=C.TRAIN/"artifacts.py"
    hashes={}
    if api.is_file():
        art=module("evaluation_training_artifacts",api)
        net=art.load_variant(name,device="cpu")
        if hasattr(art,"density_tensor"):
            net.evaluation_density_tensor=lambda u,f0: art.density_tensor(net,u,f0)
        ck=C.CKPT if name=="baseline" else art.OUT/name/"best.pt"
        files=[api,ck]
        if name!="baseline":
            files.extend(ck.parent/p for p in ("published.json","interface_check.json"))
        if name=="C":
            files.append(art.C_SELECTION)
        hashes={p.relative_to(C.ROOT).as_posix():C.sha(p) for p in files}
    elif name=="baseline":
        import predictors
        net=predictors.Surrogate(C.CKPT,device="cpu")
        hashes[C.CKPT.relative_to(C.ROOT).as_posix()]=C.sha(C.CKPT)
    else:
        raise RuntimeError("Training deployment API not available")
    if str(net.device)!="cpu" or net.model.training or net.n_points!=136:
        raise ValueError("Invalid inference mode/device/grid")
    return net,hashes


def init():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str(C.SRC))
    import solver as s
    from threadpoolctl import threadpool_info
    m=module("evaluation_paper_matrix",C.MATRIX)
    m.S=s
    dev=s.Device()
    if (s.T_K!=300 or s.Q!=C.Q or dev.J!=135 or dev.dx!=1
            or m.TOL!=C.TOL or m.LIMIT!=C.CAP["aa_aitken"]
            or tuple(m.EFS)!=C.EFS or torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1):
        raise ValueError("paper runtime mismatch")
    return s,dev,m,threadpool_info


def scan(root,keys,refs,s,dev,m,net):
    for rule in C.RULES:
        # One untimed forward/direction per rule and invocation (including resume).
        z=C.np.zeros(dev.J+1)
        f0=refs[0,0]["F0"]
        s.newton_direction(dev,z,net(z,f0),dev.doping(f0))
        for c,i in keys:
            dest=C.point_path(root,rule,c,i)
            if dest.exists():
                continue
            ref=refs[c,i]
            prev=None
            if i:
                prev,arr=C.load(C.point_path(root,rule,c,i-1))
            head=dict(c=c,i=i,rule=rule,ef_internal=C.EFS[c],bias_V=i/100,ref_ok=bool(ref["converged"]),
                      inherited_gap=bool(i and (prev["status"]!="converged" or prev["inherited_gap"])))
            if prev and prev["status"] not in ("converged","budget"):
                C.save(dest,dict(**head,status="not_reached",reason=prev["status"]))
                continue
            u0=arr["u"]+dev.bias_increment() if i else z.copy()
            quiet()
            start=time()
            u,meta=C.solve(s,dev,net,ref["F0"],dev.doping(ref["F0"]),u0,rule,m.proposal)
            quiet()  # never commit a sample known to have overlapped another job
            try:
                details=C.endpoint(s,dev,net,u,ref,meta)
            except (FloatingPointError,OverflowError,C.np.linalg.LinAlgError) as exc:
                details={}
                meta.update(status="endpoint_numerical_failure",exception=repr(exc))
            C.save(dest,dict(**head,**meta,timed_start_epoch=start),u=u,u0=u0,**details)
            if i==35 or meta["status"]!="converged":
                print(root.parent.name,rule,c,i,meta["status"],flush=True)


def diagnostic(root,keys,refs,s,dev,net,name,cache):
    for c,i in keys:
        ref=refs[c,i]
        for site in ("reference",*C.RULES):
            dest=root/"diagnostics"/site/f"ef{c}_b{i:02}.json"
            if dest.exists():
                continue
            status="ok"
            origin=None
            dn=None
            if site=="reference":
                u=ref["u"]
                if not ref["converged"]:
                    status="no_reference"
            else:
                p=C.point_path(root,site,c,i)
                if not p.exists():
                    raise RuntimeError("finish scan before endpoint diagnostics")
                r,a=C.load(p)
                u=a.get("u")
                if r["status"]!="converged":
                    status="no_converged_endpoint"
            row=dict(c=c,i=i,site=site,status=status)
            if status=="ok":
                try:
                    if site=="reference":
                        dn,origin=cache.get(s,dev,ref,c,i)
                    row.update(D.diag_site(s,dev,net,u,ref["F0"],name,dn),reference_matrix_origin=origin)
                except (FloatingPointError,ArithmeticError,C.np.linalg.LinAlgError) as exc:
                    row.update(status="derivative_numerical_failure",reason=repr(exc))
            C.writej(dest,row)
        if i==35:
            print("diagnostic curve committed:",name,c,flush=True)


def gate(root,keys,name):
    """Implementation parity/coverage only. No error, speed or rho targets."""
    for rule in C.RULES:
        for c,i in keys:
            r,a=C.load(C.point_path(root,rule,c,i))
            if r["status"]=="converged" and not (
                    r["endpoint_step_V"]<C.TOL and r["calls"]==r["updates"]+1
                    and C.np.isfinite(a["n"]).all() and r["t_loop_s"]>0
                    and C.np.allclose(a["u"][[0,-1]],[0,-i*C.Q/100],atol=1e-12,rtol=0)):
                raise RuntimeError("invalid converged record")
            if r["status"]=="budget" and r["updates"]!=C.CAP[rule]:
                raise RuntimeError("invalid budget outcome")
            if rule=="aa_aitken" and name=="baseline":
                old=pickle.loads((C.MATRIX_DATA/f"aa_aitken_FNO_s0_ef{c}.pkl").read_bytes())[i]
                if old["ok"]!=(r["status"]=="converged") or old["updates"]!=r.get("updates"):
                    raise RuntimeError("baseline AA smoke does not replay original driver")
                C.np.testing.assert_allclose(a["u"],old["u"],rtol=1e-9,atol=1e-12)
    checks=[C.readj(root/"diagnostics"/"reference"/f"ef{c}_b{i:02}.json") for c,i in keys]
    if not any(r["status"]=="ok" and r.get("jac_rel_induced2") is not None for r in checks):
        raise RuntimeError("smoke could not exercise reference diagnostic; inspect numerical failures")
    C.writej(root/"gate.json",dict(passed=True,sites=keys,wall_epoch=time(),basis="implementation only"))


def main(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_id):
        raise ValueError("invalid run ID")
    dest=C.HERE/"runs"/args.run_id
    refs=C.references()
    base=C.protocol()
    imported=C.Path(args.jac_index).resolve() if args.jac_index else None
    if imported is None and args.run_id=="seed50_sqB_02":
        imported=C.HERE/"runs/seed50_01/reference_index.json"
        if not imported.is_file() and args.phase=="check":
            print("waiting for preparation reference index:",imported)
            imported=None
    from b_release import attest
    base.update(B_release_guard_sha256=C.sha(C.HERE/"b_release.py"))
    base.update(external_jac_index_sha256=C.sha(imported) if imported else None,
                cpu=platform.processor(),host=platform.node(),platform=platform.platform())
    print("reference:",sum(r["converged"] for r in refs.values()),"/144; training PIDs:",C.blockers())
    if args.phase=="check":
        print("deployment API:",(C.TRAIN/"artifacts.py").exists(),"published:",
              [v for v in C.MODELS[1:] if (C.TRAIN/"run_seed50"/v/"published.json").exists()])
        return
    if args.phase=="report":
        from tables import report
        if not (dest/"protocol.json").exists() or C.readj(dest/"protocol.json")!=base:
            raise RuntimeError("missing/stale run")
        report(dest,refs)
        return
    if not args.go or (args.phase!="prepare" and not args.quiet_confirmed):
        raise SystemExit("Execution requires GO and an independently confirmed quiet CPU window.")
    with exclusive():
        if args.phase!="prepare":
            quiet()
            if "B" in args.variants:
                release=attest()
        C.bind(dest/"protocol.json",base)
        if args.phase!="prepare" and "B" in args.variants:
            release_path=dest/"B_squared_attestation.json"
            if release_path.exists() and C.readj(release_path)!=release:
                raise RuntimeError("canonical B release changed; refusing to resume")
            C.writej(release_path,release)
        s,dev,m,poolinfo=init()
        cache=D.RefCache(dest/"reference_cache",imported)
        def deployment(name):
            net,hashes=deploy(name)
            pools=poolinfo()
            if any(p["num_threads"]!=1 for p in pools):
                raise RuntimeError("non-single-threaded math runtime")
            model=dest/name
            choice=C.readj(C.TRAIN/"run_seed50/c_selection.json") if name=="C" else {}
            C.bind(model/"model.json",dict(variant=name,hashes=hashes,
                   selection={k:choice.get(k) for k in ("selection_label","screen_passed","lambda_dir")},
                   runtime=[(p["internal_api"],p["version"],p["num_threads"]) for p in pools]))
            return net,model
        if args.phase=="prepare":
            from tables import offline,report
            net,model=deployment("baseline")
            offline(model,net,"baseline")
            print("baseline test set (untimed):",C.readj(model/"offline.json"),flush=True)
            old=pickle.loads((C.RUN/"extensions/results/jacobian_check.pkl").read_bytes())
            old={r["key"]:r["fno"]["jac_err_star"] for r in old}
            pilots=[]
            for c,i in C.SMOKE:
                ref=refs[c,i]
                dn,origin=cache.get(s,dev,ref,c,i)
                metrics=D.diag_site(s,dev,net,ref["u"],ref["F0"],"baseline",dn)
                raw=net.raw_inverse_unclamped(ref["u"],ref["F0"])[1:-1]
                original=float(old[(ref["Ef"],i)])
                comparable=bool((raw>0).all())
                if comparable:
                    C.np.testing.assert_allclose(metrics["jac_rel_induced2"],original,rtol=2e-4,atol=1e-7)
                pilots.append(dict(c=c,i=i,origin=origin,original_unclamped=original,
                                   comparable=comparable,**metrics))
            C.writej(dest/"reference_smoke.json",dict(passed=True,sites=pilots,timing="not benchmarked"))
            print("passed untimed 3-site reference/AD smoke",flush=True)
            for c,i in C.GRID:
                if refs[c,i]["converged"]:
                    cache.get(s,dev,refs[c,i],c,i)
                if i%12==11:
                    print("reference cache through",c,i,flush=True)
            report(dest,refs)
            return
        for name in args.variants:
            quiet()
            net,model=deployment(name)
            if args.phase in ("all","smoke") and not (model/"smoke/gate.json").exists():
                scan(model/"smoke",C.SMOKE,refs,s,dev,m,net)
                diagnostic(model/"smoke",C.SMOKE,refs,s,dev,net,name,cache)
                gate(model/"smoke",C.SMOKE,name)
                print("passed physical smoke:",name,flush=True)
            if not C.readj(model/"smoke/gate.json")["passed"]:
                raise RuntimeError("missing smoke gate")
        if args.phase=="smoke":
            return
        # Group timed scans in one quiet window before untimed diagnostics.
        stages=("scan","diagnostics","offline") if args.phase=="all" else (args.phase,)
        for stage in stages:
            for name in args.variants:
                quiet()
                net,model=deployment(name)
                if stage=="scan":
                    scan(model/"full",C.GRID,refs,s,dev,m,net)
                elif stage=="diagnostics":
                    diagnostic(model/"full",C.GRID,refs,s,dev,net,name,cache)
                else:
                    from tables import offline
                    offline(model,net,name)
                print("stage committed:",stage,name,flush=True)
            from tables import report
            report(dest,refs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",nargs="?",default="check",
                        choices=("check","prepare","smoke","scan","diagnostics","offline","report","all"))
    parser.add_argument("--run-id",default="seed50_sqB_02")
    parser.add_argument("--variants",nargs="+",choices=C.MODELS,default=C.MODELS)
    parser.add_argument("--jac-index",help="content-bound compatible archived Dn index")
    parser.add_argument("--go",action="store_true")
    parser.add_argument("--quiet-confirmed",action="store_true")
    main(parser.parse_args())
