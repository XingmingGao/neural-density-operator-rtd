"""Stage 2.1 training only. No solver, closed-loop evaluation or test loader."""
import argparse
from contextlib import contextmanager
import json
import os
import random
import sys
import time

sys.dont_write_bytecode = True
for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler
from artifacts import (C_SELECTION, DATASET, HERE, ORIGINAL_CHECKPOINT, OUT, SHA, _load, density_tensor, fitted,
                       load_variant, physical, predictor_module, sha)
from protocol import ARGS, B_CHARGE, B_REL, C_FALLBACK, C_FALLBACK_LABEL, LAMBDAS, MODEL, NAMES, PILOT_EPOCHS, atomic, audit, signature

METRICS = ("base","rel_phys","charge","objective","dir")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@contextmanager
def lock():
    # Windows closes the process handle and releases its byte-range lock on crash.
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/"writer.lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


class Batches:
    def __init__(self,data,split,pairs=None):
        ids = torch.as_tensor(data["splits"][split+"_idx"],dtype=torch.long)
        self.x = data["input"][ids].float().to("cuda")
        self.y = data["target"][ids,0:1].float().to("cuda")
        self.n = len(ids)
        if pairs is not None:
            a,b = torch.from_numpy(pairs.T.copy())
            # Exactly one tangent and label per adjacent training pair/epoch;
            # unpaired terminal samples still contribute the standard fit loss.
            dx = torch.zeros((self.n,136))
            dn = torch.zeros_like(dx)
            dx[a] = ((data["u"][ids[b]].double()-data["u"][ids[a]].double())/float(data["stats"]["u_std"])).float()
            dn[a] = (data["n"][ids[b]].double()-data["n"][ids[a]].double()).float()
            self.dx,self.dn = dx.cuda(),dn.cuda()
            mask = torch.zeros(self.n)
            mask[a] = 1
            self.mask = mask.cuda()

    def loader(self,shuffle):
        # Same base-seed draw, RandomSampler, permutation and final short batch
        # as the archived DataLoader, but gather whole batches from GPU tensors.
        from collections.abc import Sequence
        class BatchIndices(Sequence):
            def __len__(_):
                return self.n
            def __getitem__(_, indices):
                return indices
        ds = BatchIndices()
        sampler = RandomSampler(ds) if shuffle else SequentialSampler(ds)
        return DataLoader(ds,batch_size=None,sampler=BatchSampler(sampler,128,False),
                          collate_fn=lambda x:x,num_workers=0)


def seed_model():
    p = predictor_module()
    # Load classes before seeding; the original constructs its weights on CPU.
    p.model_class("fno")
    import operator_training_common as c
    from artifacts import COMMON
    if os.path.realpath(c.__file__)!=os.path.realpath(COMMON):
        raise RuntimeError("training-common resolution mismatch")
    c.set_seed(50)
    m = p.build_model(MODEL).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=ARGS["lr"],weight_decay=ARGS["weight_decay"])
    return m,opt


def objective(model,buf,idx,variant,weight,st,eps,train):
    x,y = buf.x[idx],buf.y[idx]
    dl = x.new_zeros(())
    if train and variant=="C":
        direction = torch.zeros_like(x)
        direction[:,0] = buf.dx[idx]
        def fields(x):
            raw = model(x)
            return raw, physical(raw,st,"C")
        (raw,n),(_,jvp) = torch.func.jvp(fields,(x,),(direction,))
        dn = buf.dn[idx]
        mask = buf.mask[idx]
        terms = (jvp[:,0]-dn).square().sum(-1)/(dn.square().sum(-1)+eps)
        dl = (mask*terms).sum()/mask.sum().clamp_min(1.)
    else:
        raw = model(x)
        n = physical(raw,st,variant)
    pred = fitted(raw,st,variant)
    base = F.mse_loss(pred,y)+ARGS["lambda_grad"]*F.mse_loss(pred.diff(dim=-1),y.diff(dim=-1))
    truth = physical(y,st,"BASELINE")
    rel = ((n-truth).flatten(1).norm(dim=1)/truth.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
    q = ((n.sum(-1)-truth.sum(-1)).abs()/truth.sum(-1).abs().clamp_min(1e-30)).mean()
    total = base
    if variant=="B":
        total = total+B_REL*rel+B_CHARGE*q
    if variant=="C":
        total = total+weight*dl
    return total,torch.stack((base,rel,q,total,dl)).detach()


def update(model,opt,buf,idx,variant,weight,st,eps):
    loss,diag = objective(model,buf,idx,variant,weight,st,eps,True)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),ARGS["grad_clip"],error_if_nonfinite=True)
    opt.step()
    return diag,grad.detach()


def gpu_probe(tr,st,eps):
    # Real user-authorized kernels, not nvidia-smi throughput extrapolation.
    info = {}
    for v in ("BASELINE","A","B","C"):
        m,opt = seed_model()
        torch.cuda.reset_peak_memory_stats()
        ix = torch.arange(128,device="cuda")
        update(m,opt,tr,ix,v,.1,st,eps)
        torch.cuda.synchronize()
        t = time.perf_counter()
        diag,grad = update(m,opt,tr,ix,v,.1,st,eps)
        torch.cuda.synchronize()
        dt = time.perf_counter()-t
        vals = diag.cpu().tolist()
        if not np.isfinite(vals+[float(grad)]).all() or not float(grad)>0:
            raise RuntimeError(f"{v}: finite-gradient preflight failed")
        info[v] = dict(seconds_per_timed_update=dt,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       unclipped_grad_norm=float(grad),metrics=dict(zip(METRICS,vals)))
        del m,opt
    return info


def state_rng():
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),
                python=random.getstate())


def restore(r):
    torch.set_rng_state(r["cpu"])
    torch.cuda.set_rng_state(r["cuda"])
    np.random.set_state(r["numpy"])
    random.setstate(r["python"])


def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def run_stage(name,variant,weight,epochs,tr,va,fact,sig,initial=None):
    stage = OUT/name
    stage.mkdir(exist_ok=True)
    last,done = stage/"resume.pt",stage/"completed.json"
    decision = read(C_SELECTION) if name=="C" else {}
    labels = {k:decision[k] for k in ("screen_passed","selection_label") if k in decision}
    key = dict(stage=name,variant=variant,weight=weight,epochs=epochs,signature=sig,
               selection_sha256=sha(C_SELECTION) if name=="C" else None,**labels)
    if done.exists():
        res = read(done)
        if res["key"]!=key or res["resume_sha256"]!=sha(last):
            raise RuntimeError(f"{name}: stale completed stage")
        return res
    atomic(OUT/"active.json",dict(stage=name,status="training",signature=sig))
    model,opt = seed_model()
    history,best,beststate = [],None,None
    if last.exists() or initial:
        snap = load(last if last.exists() else initial)
        other = snap["key"]
        if (last.exists() and other!=key) or (not last.exists() and
                (other["variant"]!="C" or other["signature"]!=sig or other["weight"]!=weight
                 or other["epochs"]!=50 or len(snap["history"])!=50)):
            raise RuntimeError("incompatible continuation checkpoint")
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["optimizer"])
        history,best,beststate = snap["history"],snap["best"],snap["best_model"]
        restore(snap["rng"])
        del snap
    train_loader,val_loader = tr.loader(True),va.loader(False)
    checkpoint_epoch = len(history)
    for epoch in range(len(history)+1,epochs+1):
        t = time.perf_counter()
        model.train()
        # Accumulate on device; synchronize once per epoch for reporting.
        acc = torch.zeros(len(METRICS),device="cuda",dtype=torch.float64)
        maxgrad = acc.new_zeros(())
        used = 0
        for batch in train_loader:
            idx = torch.tensor(batch,device="cuda")
            diag,grad = update(model,opt,tr,idx,variant,weight,fact["stats"],fact["epsilon_dir"])
            acc += diag
            maxgrad = torch.maximum(maxgrad,grad)
            used += len(batch)
        model.eval()
        vacc = torch.zeros_like(acc)
        with torch.no_grad():
            for batch in val_loader:
                _,diag = objective(model,va,torch.tensor(batch,device="cuda"),variant,weight,
                                 fact["stats"],fact["epsilon_dir"],False)
                vacc += diag
        train,val = [dict(zip(METRICS,v.cpu().tolist())) for v in
                     (acc/len(train_loader),vacc/len(val_loader))]
        if (used!=9565 or len(train_loader)!=75 or not np.isfinite([*train.values(),*val.values(),float(maxgrad)]).all()):
            raise RuntimeError(f"{name} epoch {epoch}: nonfinite metric or incorrect sample budget")
        row = dict(epoch=epoch,updates=epoch*75,train=train,val=val,max_unclipped_grad=float(maxgrad),
                   seconds=time.perf_counter()-t)
        history.append(row)
        if best is None or val["base"]<best["val"]["base"]:
            best = row
            beststate = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch%10==0 or epoch==epochs or epoch==1:
            atomic(last,dict(key=key,model=model.state_dict(),optimizer=opt.state_dict(),rng=state_rng(),
                             history=history,best_model=beststate,best=best),torch.save)
            checkpoint_epoch = epoch
        atomic(stage/"progress.json",dict(stage=name,latest=row,best_epoch=best["epoch"],
               target_epochs=epochs,resumable_epoch=checkpoint_epoch,
               remaining_seconds_estimate=(epochs-epoch)*float(np.median([r["seconds"] for r in history[-10:]]))))
        if epoch==1 or epoch%50==0:
            print(f"{name}: epoch {epoch}/{epochs}, val base={val['base']:.6g}, {row['seconds']:.2f} s/epoch",flush=True)
    atomic(stage/"history.json",history)
    res = dict(key=key,best=best,epochs_completed=len(history),updates=75*len(history),resume_sha256=sha(last))
    if epochs==1500:
        path = stage/"best.pt"
        atomic(path,dict(model_state=beststate,model=MODEL,stats=fact["stats"],input_names=NAMES,
                         variant=variant,source_sha256=SHA[ORIGINAL_CHECKPOINT],dataset_sha256=SHA[DATASET],
                         run_signature=sig,lambda_dir=weight,selection_sha256=key["selection_sha256"],
                         best_epoch=best["epoch"],**labels),torch.save)
        atomic(stage/"published.json",dict(name=variant,epochs_completed=1500,run_signature=sig,sha256=sha(path),**labels))
    atomic(done,res)
    print(f"STAGE COMPLETE {name}: best epoch {best['epoch']}, validation {best['val']}",flush=True)
    return res


def screen_decision(screen):
    expected = {"pilot_base":0., **{f"pilot_C_{w:g}":w for w in LAMBDAS}}
    if set(screen)!=set(expected):
        raise RuntimeError("missing pilot; no C fallback")
    for name,r in screen.items():
        if (r["epochs_completed"]!=PILOT_EPOCHS or r["updates"]!=PILOT_EPOCHS*75
                or r["key"]["weight"]!=expected[name] or not np.isfinite(list(r["best"]["val"].values())).all()):
            raise RuntimeError(f"{name}: incomplete, mismatched or nonfinite pilot; no C fallback")
    baseline = screen["pilot_base"]["best"]["val"]
    scores = []
    for name,res in screen.items():
        if name=="pilot_base":
            continue
        v = res["best"]["val"]
        if v["base"]<=1.05*baseline["base"] and v["rel_phys"]<=1.05*baseline["rel_phys"]:
            scores.append((v["rel_phys"],v["charge"],v["base"],res["key"]["weight"],name))
    w = min(scores)[3] if scores else C_FALLBACK
    return dict(status="frozen",screen_passed=bool(scores),
                selection_label="validation-selected" if scores else C_FALLBACK_LABEL,
                eligible_weights=sorted(s[3] for s in scores),lambda_dir=w,chosen=f"pilot_C_{w:g}")


def select(screen,sig):
    obj = dict(**screen_decision(screen),signature=sig,screens={k:sha(OUT/k/"completed.json") for k in screen})
    if C_SELECTION.exists():
        if read(C_SELECTION)!=obj:
            raise RuntimeError("C selection stale")
    else:
        atomic(C_SELECTION,obj)
    print(f"C LAMBDA FROZEN: {obj['lambda_dir']} ({obj['selection_label']})",flush=True)
    return obj


def execution(fact,data,pairs):
    sig = signature(fact)
    protocol = OUT/"protocol.json"
    if protocol.exists() and signature(read(protocol))!=sig:
        raise RuntimeError("training recipe, inputs, code or runtime changed; preserve and review prior run")
    atomic(protocol,fact)
    tr,va = Batches(data,"train",pairs),Batches(data,"val")
    # Deployment parity on a validation input only; no test metrics/targets.
    i = int(data["splits"]["val_idx"][0])
    u,f0 = data["u"][i].numpy().copy(),float(data["Nd_heavy"][i])
    expected = data["input"][i:i+1].clone()
    del data
    base = load_variant("Baseline")
    if not np.allclose(base.channels(u,f0),expected.numpy(),rtol=2e-5,atol=2e-5):
        raise RuntimeError("archived preprocessing disagrees with surrogate interface")
    if not np.isfinite(base(u,f0)).all():
        raise RuntimeError("nonfinite cached baseline")
    with torch.no_grad():
        if not np.allclose(base(u,f0),density_tensor(base,torch.from_numpy(u),f0).numpy(),rtol=2e-5,atol=1e-9):
            raise RuntimeError("cached baseline tensor API mismatch")
    if not (OUT/"gpu_probe.json").exists():
        measured = gpu_probe(tr,fact["stats"],fact["epsilon_dir"])
        atomic(OUT/"gpu_probe.json",dict(signature=sig,measurements=measured))
        print("GPU PREFLIGHT COMPLETE:",measured,flush=True)
    elif read(OUT/"gpu_probe.json")["signature"]!=sig:
        raise RuntimeError("stale GPU preflight")
    def stage(n,v,w,epochs,initial=None):
        return run_stage(n,v,w,epochs,tr,va,fact,sig,initial)
    screen = {"pilot_base":stage("pilot_base","BASELINE",0.,PILOT_EPOCHS)}
    for w in LAMBDAS:
        tag = f"pilot_C_{w:g}"
        screen[tag] = stage(tag,"C",w,PILOT_EPOCHS)
    choice = select(screen,sig)
    for v in ("C","A","B"):
        ini = OUT/choice["chosen"]/"resume.pt" if v=="C" else None
        res = stage(v,v,choice["lambda_dir"] if v=="C" else 0.,1500,ini)
        s = _load(v,device="cpu",require_check=False)
        raw = s(u,f0)
        with torch.no_grad():
            expected_n = physical(s.model(expected)[:,0,:],fact["stats"],v).numpy()[0]
            actual_tensor = density_tensor(s,torch.from_numpy(u),f0).numpy()
        if (raw.shape!=(136,) or not np.isfinite(raw).all() or (v=="A" and np.min(raw)<=0)
                or not np.allclose(actual_tensor,raw,rtol=2e-5,atol=1e-9)
                or not np.allclose(raw,expected_n,rtol=2e-4,atol=2e-8)):
            raise RuntimeError(f"{v}: deployed predictor failed validation-state round trip")
        atomic(OUT/v/"interface_check.json",dict(status="pass",signature=sig,sha256=sha(OUT/v/"best.pt"),
               max_abs_diff=float(np.max(abs(raw-expected_n))),best_val=res["best"]["val"]))
    atomic(OUT/"active.json",dict(stage="2.1-training",status="complete",signature=sig,
                                 C_selection=choice["selection_label"],C_screen_passed=choice["screen_passed"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("audit","execute"))
    ap.add_argument("--go-after-u50",action="store_true")
    args = ap.parse_args()
    if args.action=="execute" and not args.go_after_u50:
        ap.error("explicit GO after U50 required")
    torch.set_num_threads(1)
    fact,data,pairs = audit()
    if args.action=="audit":
        atomic(HERE/"materials.json",fact)
        print("metadata audit only:",fact["split_states"],fact["train_adjacent_pairs"],fact["gpu"])
        return
    with lock():
        try:
            execution(fact,data,pairs)
        except Exception as exc:
            atomic(OUT/"failure.json",dict(error=repr(exc),time=time.time(),signature=signature(fact)))
            raise


if __name__=="__main__":
    main()
