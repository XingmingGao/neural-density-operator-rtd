"""Equal-update DAgger control and three sampling ablations (no TMM relabeling)."""
import argparse
import time
from pathlib import Path
from shared import *

activate()
import numpy as np
import torch
import operator_training_common as C
import predictors as P


def atom_pt(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp);tmp.replace(path)


def take_cycles(pool,count,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(pool) for _ in range((count+len(pool)-1)//len(pool))])[:count] if count else np.array([],int)


def schedule(arm,near):
    t=np.arange(STEPS+1,dtype=np.int64)
    if arm=="augmented":quota=np.diff(t*BATCH*6290//15855)
    elif arm in ("near","weighted"):quota=np.full(STEPS,16)
    else:quota=np.zeros(STEPS,int)
    q=int(sum(quota))
    orig=take_cycles(np.arange(9565),STEPS*BATCH-q,119)
    subset=near if arm=="near" else np.arange(6290)
    extra=take_cycles(subset,q,347)+9565
    schedule=np.empty((STEPS,BATCH),dtype=np.int32)
    a=b=0
    for i,k in enumerate(quota):
        schedule[i,:BATCH-k]=orig[a:a+BATCH-k];a+=BATCH-k
        schedule[i,BATCH-k:]=extra[b:b+k];b+=k
    assert a+b==STEPS*BATCH and b==q
    return schedule,q


def data(d,x,groups):
    tr=d["splits"]["train_idx"]
    net=P.Surrogate(CK)
    st=net.stats
    X=torch.as_tensor(np.concatenate([net.channels(u,f) for u,f in zip(x["U"],x["F0"])]),dtype=torch.float32)
    Y=torch.as_tensor((np.log1p(np.maximum(x["N"],0)/st["n_scale"])-st["n_mean"])/st["n_std"],dtype=torch.float32)[:,None,:]
    np.testing.assert_allclose(net.channels(d["u"][tr[0]].numpy(),d["Nd_heavy"][tr[0]].item())[0],d["input"][tr[0]].numpy(),atol=1e-5)
    near=np.array(sorted(v for g in groups.values() for j,v in g.items() if max(g)-j<=2))
    assert len(near)==1093 and sum(len([j for j in g if max(g)-j<=2])==1 for g in groups.values())==995
    return torch.cat((d["input"][tr],X)).cuda(),torch.cat((d["target"][tr,:1],Y)).cuda(),near


def update(model,opt,x,y):
    pred=model(x)
    loss=(pred-y).square().mean()+.01*(pred.diff(dim=-1)-y.diff(dim=-1)).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward()
    gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    return loss.detach(),gn.detach()


def model_opt():
    C.set_seed(SEED)
    model=P.Surrogate(CK).model.cuda().train()
    return model,torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-6)


def publish(path,m,st,step,val):
    orig=torch.load(CK,map_location="cpu",weights_only=False)
    atom_pt(path,dict(model=orig["model"],input_names=orig["input_names"],stats=st,
                      model_state={k:v.detach().cpu() for k,v in m.state_dict().items()},
                      step=step,val=val,initial_sha256=digest(CK)))


def run(out,go):
    if not go:raise SystemExit("training requires --go after the stage-1 report")
    if not torch.cuda.is_available():raise RuntimeError("no CUDA device")
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    rule=signed_rules("existing only; within last 3 integer iterations; 995 one, 49 two")
    rp=out/"protocol.json"
    if rp.exists():assert readj(rp)==rule
    else:writej(rp,rule)
    d,x,groups=load_inputs();X,Y,near=data(d,x,groups)
    from types import SimpleNamespace
    val_loader=C.build_loaders(d,SimpleNamespace(batch_size=BATCH))[-2]
    cases=d["case_id"][d["splits"]["train_idx"]].numpy()
    smoke_idx=np.concatenate([np.flatnonzero(cases==c)[:4] for c in np.unique(cases)[:3]])
    model,opt=model_opt()
    loss,gn=update(model,opt,X[smoke_idx],Y[smoke_idx])
    assert np.isfinite([loss.item(),gn.item()]).all() and gn.item()>0
    writej(out/"smoke.json",dict(train_cases=3,passed=True,states=len(smoke_idx),loss=loss.item(),grad=gn.item()))
    schedules={}
    for arm in ARMS:
        s,q=schedule(arm,near);h=hashlib.sha256(s.tobytes()).hexdigest()
        schedules[arm]=dict(original_draws=STEPS*BATCH-q,aggregated_draws=q,distinct_added=len(np.unique(s[s>=9565])),
                          sha256=h,min_added_per_batch=int((s>=9565).sum(1).min()),max_added_per_batch=int((s>=9565).sum(1).max()))
        csvout(out/"exposure.csv",[dict(arm=k,**v) for k,v in schedules.items()])
        dest=out/arm;dest.mkdir(exist_ok=True)
        complete=dest/"complete.json"
        if complete.exists():
            old=readj(complete)
            assert old["steps"]==STEPS and all(digest(dest/(k+".pt"))==old[k] for k in ("best","last"))
            continue
        model,opt=model_opt();best=float("inf");best_step=0;start=0;hist=[]
        statefile=dest/"resume.pt"
        if statefile.exists():
            rec=torch.load(statefile,weights_only=False)
            assert rec["schedule"]==h
            model.load_state_dict(rec["model"]);opt.load_state_dict(rec["opt"])
            start,best,best_step,hist=rec["step"],rec["best"],rec["best_step"],rec["history"]
        b=torch.as_tensor(s,dtype=torch.long,device="cuda")
        for i in range(start,STEPS):
            model.train()
            loss,gn=update(model,opt,X[b[i]],Y[b[i]])
            step=i+1
            if step%75:continue
            v=C.evaluate(model,val_loader,torch.device("cuda"),d["stats"],.01)
            assert np.isfinite([*v.values(),gn.item(),loss.item()]).all()
            hist.append(dict(step=step,**v))
            if v["total"]<best:
                best,best_step=v["total"],step
                publish(dest/"best.pt",model,d["stats"],step,v)
            if step%750==0 or step==STEPS:
                atom_pt(statefile,dict(step=step,schedule=h,model=model.state_dict(),opt=opt.state_dict(),
                                     history=hist,best=best,best_step=best_step))
                csvout(dest/"validation.csv",hist)
                writej(dest/"progress.json",dict(step=step,best_step=best_step,validation_total=v["total"]))
        publish(dest/"last.pt",model,d["stats"],STEPS,hist[-1])
        writej(complete,dict(steps=STEPS,batch=BATCH,lr=LR,best_step=best_step,best=digest(dest/"best.pt"),last=digest(dest/"last.pt")))
        print(arm,readj(complete),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE/"run01");p.add_argument("--go",action="store_true")
    a=p.parse_args();run(a.out,a.go)
