"""B-only v2 driver. Does not edit or reimport a changed v1 source."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
import train as v1
import artifacts as art
import numpy as np
import torch
import torch.nn.functional as F
from protocol import ARGS,B_REL,B_CHARGE,atomic,audit,signature

LEGACY = art.OUT
ROOT = art.HERE/"run_seed50_B_squared_v2"
TARGET = LEGACY/"B"
GUARD = "RESERVED_FOR_SQUARED_CHARGE_B_V2"
LOSS = "per_state_signed_relative_charge_squared_mean"
RULE = dict(objective_id=LOSS,charge_penalty="mean(((sum_nhat - sum_nref)/sum_nref)**2)",
            charge_metric="mean(abs((sum_nhat - sum_nref)/sum_nref))",den_floor=1e-30,
            lambda_rel=B_REL,lambda_charge=B_CHARGE,val_selection="minimum original base validation total",
            epochs=1500,updates=112500,seed=50,batch_size=128,
            source="original task 2 line 29, corrected before full B; not a post-results retune")


def guarded():
    return TARGET.is_file() and TARGET.read_text(encoding="utf8").splitlines()[0]==GUARD


def prepare():
    old=v1.read(LEGACY/"protocol.json")
    for name,h in old["source_hashes"].items():
        if art.sha(art.HERE/name)!=h:
            raise RuntimeError("v1 source mismatch: "+name)
    path=ROOT/"predeclaration.json"
    obj=dict(rule=RULE,v1_signature=signature(old),v1_source_hashes=old["source_hashes"],
             corrected_driver_sha256=art.sha(Path(__file__).resolve()),
             legacy_B_probe="absolute-charge MAE; not a squared-B runtime or gradient check",
             canonical_loader="training.artifacts.load_variant('B')",
             offline_test_owner="evaluation only")
    if path.exists() and v1.read(path)!=obj:
        raise RuntimeError("predeclaration mismatch; do not silently replace a frozen B recipe")
    if not path.exists():
        if not guarded():
            raise RuntimeError("no v1 B guard before predeclaration")
        atomic(path,obj)
    return obj


def charge_terms(pred,ref):
    qref=ref.sum(dim=-1)
    ratio=(pred.sum(dim=-1)-qref)/qref.clamp_min(RULE["den_floor"])
    return ratio.square().mean(),ratio.abs().mean()


def objective(model,buf,idx,variant,weight,st,eps,train):
    if variant!="B" or weight!=0.:
        raise ValueError("this process is for squared B only")
    y=buf.y[idx]
    raw=model(buf.x[idx])
    pred,truth=(art.physical(a,st,"B") for a in (raw,y))
    base=F.mse_loss(raw,y)+ARGS["lambda_grad"]*F.mse_loss(raw.diff(dim=-1),y.diff(dim=-1))
    rel=((pred-truth).flatten(1).norm(dim=1)/truth.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
    sq,mae=charge_terms(pred,truth)
    loss=base+B_REL*rel+B_CHARGE*sq
    # Keep charge as MAE so existing evaluation and progress readers remain valid.
    return loss,torch.stack((base,rel,mae,loss,loss.new_zeros(()),sq)).detach()


def gpu_smoke(tr,fact,sig):
    path=ROOT/"gpu_probe.json"
    if path.exists():
        if v1.read(path)["signature"]!=sig:
            raise RuntimeError("stale B probe")
        return
    model,opt=v1.seed_model()
    idx=torch.arange(128,device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        torch.cuda.synchronize()
        t=time.perf_counter()
        diag,grad=v1.update(model,opt,tr,idx,"B",0.,fact["stats"],fact["epsilon_dir"])
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
    metrics=dict(zip(v1.METRICS,diag.cpu().tolist()))
    if (not np.isfinite([*metrics.values(),float(grad)]).all() or float(grad)<=0 or
            not np.isclose(metrics["objective"],metrics["base"]+B_REL*metrics["rel_phys"]+B_CHARGE*metrics["charge_mse"],rtol=2e-6)):
        raise RuntimeError("squared B GPU probe failed")
    obj=dict(signature=sig,objective_id=LOSS,metrics=metrics,grad_norm=float(grad),
             peak_allocated_bytes=torch.cuda.max_memory_allocated(),seconds_per_update=seconds)
    atomic(path,obj)
    print("SQUARED B GPU PREFLIGHT PASSED",obj,flush=True)


def publish(data,fact,sig):
    source=ROOT/"B"
    # Check the exact v2 checkpoint and tensor/solver interface before exposure.
    i=int(data["splits"]["val_idx"][0])
    u=data["u"][i].numpy()
    f0=float(data["Nd_heavy"][i])
    # Private compatibility check on v2 before publishing to the legacy API path.
    old_out=art.OUT
    try:
        art.OUT=ROOT
        predictor=art._load("B","cpu",False)
    finally:
        art.OUT=old_out
    n=predictor(u,f0)
    with torch.no_grad():
        tensor=art.density_tensor(predictor,torch.from_numpy(u),f0).numpy()
        expected=art.physical(predictor.model(data["input"][i:i+1])[:,0],fact["stats"],"B").numpy()[0]
    if (n.shape!=(136,) or not np.isfinite(n).all() or not np.allclose(tensor,n,rtol=2e-5,atol=1e-9)
            or not np.allclose(expected,n,rtol=2e-4,atol=2e-8)):
        raise RuntimeError("squared B deployment parity failed")
    path=source/"best.pt"
    manifest=v1.read(source/"published.json")
    completed=v1.read(source/"completed.json")
    if (completed["updates"]!=112500 or manifest["run_signature"]!=sig or completed["key"]["signature"]!=sig):
        raise RuntimeError("wrong B budget/signature")
    # Bind the native publication and API copy to the full v2 objective protocol.
    manifest.update(objective_id=LOSS,charge_reporting="MAE",training_protocol="../../run_seed50_B_squared_v2/protocol.json")
    atomic(source/"published.json",manifest)
    atomic(source/"interface_check.json",dict(status="pass",objective_id=LOSS,sha256=art.sha(path),
           signature=sig,max_abs_diff=float(np.max(abs(n-expected))),best_val=completed["best"]["val"]))
    staging=ROOT/"api_staging"
    if not TARGET.is_dir():
        staging.mkdir(exist_ok=True)
        for name in ("best.pt","published.json","interface_check.json","completed.json"):
            shutil.copyfile(source/name,staging/name)
            if art.sha(source/name)!=art.sha(staging/name):
                raise RuntimeError("B deployment copy mismatch")
        archived=ROOT/"legacy_B_guard.txt"
        if guarded() and not archived.exists():
            TARGET.rename(archived)
        if TARGET.exists() or not archived.exists():
            raise RuntimeError("unsafe B deployment destination")
        staging.rename(TARGET)
    if v1.read(TARGET/"published.json")!=manifest or not np.array_equal(art.load_variant("B")(u,f0),n):
        raise RuntimeError("unverified B canonical deployment")
    atomic(ROOT/"finished.json",dict(status="published",objective_id=LOSS,run_signature=sig,
           updates=112500,best=completed["best"],sha256=manifest["sha256"]))
    print("CANONICAL SQUARED B PUBLISHED",completed["best"],flush=True)


def run():
    pre=prepare()
    if (not all((LEGACY/m/"interface_check.json").is_file() and v1.read(LEGACY/m/"interface_check.json")["status"]=="pass"
                for m in ("A","C")) or not (LEGACY/"failure.json").is_file()):
        raise RuntimeError("v1 C/A must publish and v1 must reach the deliberate B boundary first")
    stop=v1.read(LEGACY/"failure.json")
    if "FileExistsError" not in stop["error"] or stop["signature"]!=pre["v1_signature"]:
        raise RuntimeError("unexpected v1 failure; inspect before starting B")
    # Obtain the same OS lock. No heavy work overlaps the original process.
    with v1.lock():
        fact,data,_=audit()
        if signature(fact)!=pre["v1_signature"]:
            raise RuntimeError("v1 inputs/runtime changed")
        fact["B_only_amendment"]=pre
        sig=signature(fact)
        protocol=ROOT/"protocol.json"
        if protocol.exists() and signature(v1.read(protocol))!=sig:
            raise RuntimeError("cannot resume different B recipe")
        atomic(protocol,fact)
        v1.OUT=ROOT
        v1.METRICS=(*v1.METRICS,"charge_mse")
        v1.objective=objective
        tr,va=v1.Batches(data,"train"),v1.Batches(data,"val")
        gpu_smoke(tr,fact,sig)
        v1.run_stage("B","B",0.,1500,tr,va,fact,sig)
        publish(data,fact,sig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","execute"))
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.action=="prepare":
        obj=prepare()
        pred=torch.tensor([[[0.5]],[[3.]]],dtype=torch.float64,requires_grad=True)
        sq,mae=charge_terms(pred,torch.ones_like(pred))
        sq.backward()
        assert sq.item()==2.125 and mae.item()==1.25 and pred.grad.flatten().tolist()==[-.5,2.]
        print("B rule frozen; analytic reduction/gradient check passed:",obj["rule"],flush=True)
    else:
        try:
            run()
        except Exception as exc:
            atomic(ROOT/"failure.json",dict(error=repr(exc),time=time.time()))
            raise
