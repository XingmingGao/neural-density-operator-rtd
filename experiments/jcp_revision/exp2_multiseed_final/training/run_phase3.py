"""Sequential seed 50,1,2 training. No solver or test-set selection."""
import os
import sys
sys.dont_write_bytecode=True
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import time
import json
import hashlib
from contextlib import contextmanager
from pathlib import Path
import phase3_api as api
import train as old
import protocol as p
import artifacts as art
import numpy as np
import torch
import torch.nn.functional as F
from phase3_api import HERE,ROOT,V1,CRITERIA

OUT=HERE/"run01"
OLD=V1/"run_seed50"
LAMBDA=.01
N=1500
ORDER=[("AC",50),("C",50),("C",1),("AC",1),("C",2),("AC",2)]
atomic,read,sha=p.atomic,old.read,art.sha
relpath=lambda path:path.relative_to(ROOT).as_posix()


def seeded(seed):
    factory=art.predictor_module()
    factory.model_class("fno")
    import operator_training_common as src
    if Path(src.__file__).resolve()!=art.COMMON:
        raise RuntimeError("wrong operator training source")
    src.set_seed(seed)
    m=factory.build_model(p.MODEL).cuda()
    return m,torch.optim.AdamW(m.parameters(),lr=p.ARGS["lr"],weight_decay=p.ARGS["weight_decay"])


def loss(model,buf,idx,variant,st,eps,training):
    if variant=="C":
        return old.objective(model,buf,idx,"C",LAMBDA,st,eps,training)
    x,y=buf.x[idx],buf.y[idx]
    def fields(v):
        raw=model(v)
        return raw,art.physical(raw,st,"A")
    dl=x.new_zeros(())
    if training:
        tangent=torch.zeros_like(x)
        tangent[:,0]=buf.dx[idx]
        (raw,n),(_,dn)=torch.func.jvp(fields,(x,),(tangent,))
        label,mask=buf.dn[idx],buf.mask[idx]
        v=(dn[:,0]-label).square().sum(-1)/(label.square().sum(-1)+eps)
        dl=(v*mask).sum()/mask.sum().clamp_min(1.)
    else:
        raw,n=fields(x)
    pred=art.fitted(raw,st,"A")
    base=F.mse_loss(pred,y)+p.ARGS["lambda_grad"]*F.mse_loss(pred.diff(dim=-1),y.diff(dim=-1))
    truth=art.physical(y,st,"BASELINE")
    rel=((n-truth).flatten(1).norm(dim=1)/truth.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
    charge=((n.sum(-1)-truth.sum(-1)).abs()/truth.sum(-1).abs().clamp_min(1e-30)).mean()
    total=base+LAMBDA*dl
    return total,torch.stack((base,rel,charge,total,dl)).detach()


def update(m,opt,buf,idx,name,st,eps):
    l,d=loss(m,buf,idx,name,st,eps,True)
    opt.zero_grad(set_to_none=True)
    l.backward()
    g=torch.nn.utils.clip_grad_norm_(m.parameters(),p.ARGS["grad_clip"],error_if_nonfinite=True)
    opt.step()
    return d,g.detach()


def smoke(tr,st,eps,sig):
    path=OUT/"gpu_smoke.json"
    if path.exists():
        if read(path)["signature"]!=sig: raise RuntimeError("stale smoke")
        return
    m,opt=seeded(50)
    idx=torch.arange(128,device="cuda")
    x=tr.x[idx]
    v=torch.zeros_like(x)
    v[:,0]=tr.dx[idx]
    raw,dr=torch.func.jvp(m,(x,),(v,))
    n,dn=torch.func.jvp(lambda x:art.physical(m(x),st,"A"),(x,),(v,))
    t=raw*st["n_std"]+st["n_mean"]
    chain=st["n_scale"]*torch.exp(art.smooth_transform(raw,st))*torch.where(10*t>20,1.,torch.sigmoid(10*t))*st["n_std"]*dr
    err=float((dn-chain).norm()/dn.norm())
    if (not torch.isfinite(dn).all() or not float(n.min())>0 or not err<2e-5 or not float(dn.norm())>0):
        raise RuntimeError("smooth physical JVP parity failed")
    del n,dn,raw,dr,chain,t
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    d,g=update(m,opt,tr,idx,"AC",st,eps)
    torch.cuda.synchronize()
    vals=d.cpu().tolist()
    if not np.isfinite(vals+[float(g)]).all() or not float(g)>0 or not vals[-1]>0:
        raise RuntimeError("nonfinite or inactive directional-loss smoke")
    rec=dict(signature=sig,batch=128,lambda_dir=LAMBDA,relative_smooth_jvp_error=err,
             grad_before_clip=float(g),metrics=dict(zip(old.METRICS,vals)),seconds=time.perf_counter()-t,
             peak_gpu_bytes=torch.cuda.max_memory_allocated())
    atomic(path,rec)
    print("AC GPU SMOKE PASS",rec,flush=True)


def cpu_state(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}


def same_state(a,b):
    return set(a)==set(b) and all(torch.equal(v.cpu(),b[k].cpu()) for k,v in a.items())


def publish_entry(name,seed,criterion,path,row,origin,fact,sig,example,histpath):
    s=api.from_path(path,name,"cpu")
    u,f0,expected=example
    n=s(u,f0)
    with torch.no_grad():
        nt=api.density_tensor(s,torch.from_numpy(u),f0).numpy()
        ny=s.inverse(s.model(expected)[:,0]).numpy()[0]
    if (not np.isfinite(n).all() or not np.allclose(n,nt,rtol=2e-5,atol=1e-9)
            or not np.allclose(n,ny,rtol=2e-4,atol=2e-8) or (name=="AC" and not n.min()>0)):
        raise RuntimeError("deployment parity failed")
    entry=dict(status="ready",name=name,seed=seed,criterion=criterion,epoch_one_based=row["epoch"],
               trained_epochs=N,updates=N*75,checkpoint=relpath(path),sha256=sha(path),origin=origin,
               history=relpath(histpath),history_sha256=sha(histpath),val=row["val"],
               dataset_sha256=art.SHA[art.DATASET],split_hashes=fact["split_hashes"],signature=sig)
    atomic(api.entry_path(name,seed,criterion),entry)


def stage(name,seed,tr,va,fact,sig,example):
    dest=OUT/f"{name}_s{seed}"
    dest.mkdir(exist_ok=True)
    last=dest/"resume.pt"
    key=dict(name=name,seed=seed,signature=sig,epochs=N)
    if (dest/"completed.json").exists():
        done=read(dest/"completed.json")
        if done["key"]!=key: raise RuntimeError("stale completed job")
        for path,h in done["published"].items():
            if sha(ROOT/path)!=h: raise RuntimeError("corrupt published state")
        return
    m,opt=seeded(seed)
    hist,best,states=[],{},{}
    replay=(name,seed)==("C",50)
    archived=read(OLD/"C/history.json") if replay else None
    if replay:
        pilot=OLD/"pilot_C_0.01/resume.pt"
        if sha(pilot)!=read(OLD/"pilot_C_0.01/completed.json")["resume_sha256"]:
            raise RuntimeError("incorrect pilot checkpoint")
    checkpoint_epoch=0
    if last.exists() or replay:
        snap=old.load(last if last.exists() else pilot)
        m.load_state_dict(snap["model"])
        opt.load_state_dict(snap["optimizer"])
        hist=snap["history"]
        if last.exists():
            if snap["key"]!=key: raise RuntimeError("stale restart")
            best,states=snap["best"],snap["states"]
        else:
            if len(hist)!=50 or hist!=archived[:50] or snap["key"]["weight"]!=LAMBDA:
                raise RuntimeError("pilot/history mismatch")
            for c,k in CRITERIA.items():
                r=min(hist,key=lambda x:x["val"][k])
                if r["epoch"]!=snap["best"]["epoch"]:
                    raise RuntimeError("pilot physical minimum weight absent")
                best[c],states[c]=r,snap["best_model"]
        checkpoint_epoch=len(hist)
        old.restore(snap["rng"])
        del snap
    train_loader,val_loader=tr.loader(True),va.loader(False)
    atomic(OUT/"active.json",dict(**key,status="training",start_epoch=len(hist)+1))
    print("LAUNCHED",name,seed,"epoch",len(hist)+1,flush=True)
    for epoch in range(len(hist)+1,N+1):
        t=time.perf_counter()
        m.train()
        acc=torch.zeros(5,device="cuda",dtype=torch.float64)
        maxgrad=acc.new_zeros(())
        used=0
        for batch in train_loader:
            idx=torch.tensor(batch,device="cuda")
            d,g=update(m,opt,tr,idx,name,fact["stats"],fact["epsilon_dir"])
            acc+=d
            maxgrad=torch.maximum(maxgrad,g)
            used+=len(batch)
        m.eval()
        vacc=torch.zeros_like(acc)
        with torch.no_grad():
            for batch in val_loader:
                _,d=loss(m,va,torch.tensor(batch,device="cuda"),name,fact["stats"],fact["epsilon_dir"],False)
                vacc+=d
        train,val=[dict(zip(old.METRICS,a.cpu().tolist())) for a in (acc/len(train_loader),vacc/len(val_loader))]
        if used!=9565 or len(train_loader)!=75 or not np.isfinite([*train.values(),*val.values(),float(maxgrad)]).all():
            raise RuntimeError("nonfinite result or wrong update budget")
        row=dict(epoch=epoch,updates=epoch*75,train=train,val=val,max_unclipped_grad=float(maxgrad),seconds=time.perf_counter()-t)
        hist.append(row)
        for criterion,k in CRITERIA.items():
            if criterion not in best or val[k]<best[criterion]["val"][k]:
                best[criterion]=row
                states[criterion]=cpu_state(m)
        if replay and epoch in (51,354,1368):
            match={k:val[k]-archived[epoch-1]["val"][k] for k in old.METRICS}
            compare=dict(epoch=epoch,actual=val,archive=archived[epoch-1]["val"],difference=match)
            if epoch==354:
                compare["identical_archived_model_state"]=same_state(cpu_state(m),old.load(OLD/"C/best.pt")["model_state"])
            atomic(dest/f"compare_{epoch}.json",compare)
        if epoch%10==0 or epoch==1 or epoch==N:
            if replay and epoch==50: raise RuntimeError("pilot charged twice")
            atomic(last,dict(key=key,model=m.state_dict(),optimizer=opt.state_dict(),rng=old.state_rng(),
                             history=hist,best=best,states=states),torch.save)
            checkpoint_epoch=epoch
        atomic(dest/"progress.json",dict(key=key,latest=row,best_epochs={k:v["epoch"] for k,v in best.items()},
               resumable_epoch=checkpoint_epoch))
        if epoch==1 or epoch%250==0: print("PROGRESS",name,seed,epoch,val,flush=True)
    histpath=dest/"history.json"
    atomic(histpath,hist)
    publish_name=name
    if replay:
        exact=all(r["val"]==a["val"] and r["train"]==a["train"] for r,a in zip(hist,archived))
        identical=read(dest/"compare_354.json")["identical_archived_model_state"]
        publish_name="C" if exact and identical else "C_REPLAY"
        atomic(dest/"replay_verdict.json",dict(identical_all_epoch_metrics=exact,
               identical_epoch354_state=identical,publish_name=publish_name,
               original_physical_epoch=min(archived,key=lambda r:r["val"]["rel_phys"])["epoch"],
               replay_physical_epoch=best["val_rel_n_phys"]["epoch"]))
    hashes={}
    for criterion in CRITERIA:
        path=dest/f"{criterion}.pt"
        row=best[criterion]
        atomic(path,dict(model_state=states[criterion],model=p.MODEL,stats=fact["stats"],input_names=p.NAMES,
                         seed=seed,variant=name,criterion=criterion,best_epoch_one_based=row["epoch"],lambda_dir=LAMBDA,
                         signature=sig),torch.save)
        hashes[relpath(path)]=sha(path)
        if not (replay and publish_name=="C" and criterion=="val_total"):
            publish_entry(publish_name,seed,criterion,path,row,"archived-pilot replay" if replay else "new training",
                          fact,sig,example,histpath)
    atomic(dest/"completed.json",dict(key=key,total_epochs=N,new_epochs=N-50 if replay else N,
           updates_total=N*75,published=hashes,published_as=publish_name,best=best))
    print("PUBLISHED",publish_name,seed,{k:(r["epoch"],r["val"]) for k,r in best.items()},flush=True)


@contextmanager
def lock():
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/"writer.lock").open("a+b") as f:
        if not f.tell(): f.write(b"1"); f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def main():
    torch.set_num_threads(1)
    fact,data,pairs=p.audit()
    if p.signature(fact)!=p.signature(read(OLD/"protocol.json")):
        raise RuntimeError("previous training inputs changed")
    meta=dict(inherited=fact,code={q.name:sha(q) for q in [Path(__file__).resolve(),HERE/"phase3_api.py"]},
              method_order=ORDER,seed_list=[50,1,2],lambda_dir=LAMBDA,criteria=CRITERIA,
              previous_C_sha256=sha(OLD/"C/best.pt"),pilot_sha256=sha(OLD/"pilot_C_0.01/resume.pt"),
              previous_C_history_sha256=sha(OLD/"C/history.json"),epochs=N,
              split_policy="no held-out selector; test owned by evaluator",
              C50_recovery="archived epoch 50 optimizer/RNG; exact 354 state and complete history required for identity")
    sig=p.signature(meta)
    path=OUT/"protocol.json"
    if path.exists() and read(path)!=json.loads(json.dumps(meta)):
        raise RuntimeError("stale training output")
    atomic(path,meta)
    tr,va=old.Batches(data,"train",pairs),old.Batches(data,"val")
    i=int(data["splits"]["val_idx"][0])
    ex=data["u"][i].numpy().copy(),float(data["Nd_heavy"][i]),data["input"][i:i+1].clone()
    del data
    smoke(tr,fact["stats"],fact["epsilon_dir"],sig)
    for name,seed in ORDER:
        stage(name,seed,tr,va,fact,sig,ex)
    atomic(OUT/"active.json",dict(status="complete",signature=sig))


if __name__=="__main__":
    with lock():
        try: main()
        except Exception as exc:
            atomic(OUT/"failure.json",dict(error=repr(exc),time=time.time()))
            raise
