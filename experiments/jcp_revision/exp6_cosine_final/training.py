"""Numerical functions; imported only by the explicitly authorized entrypoint."""
import csv
import hashlib
import math
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import operator_training_common as common
import predictors as P
from design import DATA, EPOCHS, MODELS, ROOT, SEEDS, original, sha, write


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def inputs(protocol):
    d = load(DATA)
    ids = [np.asarray(d["splits"][s+"_idx"], dtype="<i8") for s in ("train","val","test")]
    cases = [set(np.asarray(d["case_id"])[idx].tolist()) for idx in ids]
    for s,idx,g in zip(("train","val","test"),ids,cases):
        if (hashlib.sha256(idx.tobytes()).hexdigest() != protocol["split_hashes"][s]
                or g != set(np.asarray(d["splits"][s+"_cases"]).tolist())):
            raise ValueError("split changed: "+s)
    if (list(map(len,cases)) != protocol["split_cases"] or list(map(len,ids)) != protocol["split_states"]
            or len(set.union(*cases)) != sum(map(len,cases))
            or not np.array_equal(np.sort(np.concatenate(ids)),np.arange(len(d["input"])))):
        raise ValueError("not the original disjoint case/state partition")
    for m in MODELS:
        ck = load(original(m))
        recipe = protocol["recipes"][m]
        if (ck["model"] != recipe["model"] or ck["stats"] != d["stats"]
                or ck["input_names"] != d["input_names"] or ck["target_names"] != d["target_names"]
                or any(ck["args"][k] != v for k,v in recipe["args"].items())
                or ck["best"]["epoch"] != recipe["best_epoch0"]):
            raise ValueError("checkpoint provenance mismatch: "+m)
    return d


def api(m):
    return P.model_class("mlp")[1] if m == "mlp" else common


def fit(folder,m,d,recipe,smoke=False):
    folder.mkdir()
    a = SimpleNamespace(**recipe["args"])
    t = api(m)
    t.set_seed(a.seed)
    *_,train,val,_ = t.build_loaders(d,a)
    net = P.build_model(recipe["model"]).to("cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=0.0)
    best = math.inf
    path = folder / "best_val_total.pt"
    with (folder / "curve.csv").open("x",encoding="utf8",newline="") as f:
        writer = None
        for ep in range(1 if smoke else EPOCHS):
            net.train()
            lr = opt.param_groups[0]["lr"]
            start = perf_counter()
            acc = {}
            n = steps = 0
            for batch in train:
                loss,diag = t.batch_loss(net,batch,"cuda",d["stats"],a.lambda_grad)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),a.grad_clip,error_if_nonfinite=True)
                opt.step()
                for k,v in diag.items():
                    acc[k] = acc.get(k,0.) + v
                n += len(batch["input"])
                steps += 1
                if smoke:
                    break
            torch.cuda.synchronize()
            train_s = perf_counter()-start
            td = {k:v/steps for k,v in acc.items()}
            vd = t.evaluate(net,val,"cuda",d["stats"],a.lambda_grad)
            if not all(map(math.isfinite,[*td.values(),*vd.values()])):
                raise FloatingPointError(f"{m} nonfinite training/validation at epoch {ep}")
            if not smoke and (n != len(train.dataset) or steps != len(train)):
                raise RuntimeError("incomplete training epoch")
            row = dict(epoch0=ep,lr_used=lr,train_states=n,updates=steps,train_s=train_s,
                       train_states_s=n/train_s,epoch_s=perf_counter()-start,
                       **{"train_"+k:v for k,v in td.items()},**{"val_"+k:v for k,v in vd.items()})
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if vd["total"] < best:
                best = vd["total"]
                state = dict(model_state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                             model=recipe["model"],input_names=d["input_names"],stats=d["stats"],
                             seed=SEEDS[m],epoch0=ep,val=vd,dataset=DATA.relative_to(ROOT).as_posix(),
                             schedule_T_max=EPOCHS,smoke=smoke)
                tmp = path.with_suffix(".partial")
                torch.save(state,tmp)
                tmp.replace(path)
            sched.step()
            if (ep+1)%50 == 0:
                print(f"{m} epoch {ep+1}/{EPOCHS}, val_total={vd['total']:.6g}",flush=True)
    ck = load(path)
    if smoke != ck["smoke"] or (not smoke and sched.get_last_lr() != [0.0]):
        raise ValueError("incomplete cosine schedule or checkpoint mismatch")
    write(folder/"selection.json",dict(best_epoch0=ck["epoch0"],val_total=best,sha256=sha(path),
                                      optimizer_steps=steps*(ep+1),smoke=smoke))
    return path


@torch.no_grad()
def offline(out,tag,m,path,d,recipe,smoke=False):
    """Original equal-batch diagnostics plus state-weighted raw physical errors."""
    t = api(m)
    a = SimpleNamespace(**recipe["args"])
    net = P.Surrogate(path,device="cuda").model
    *_,val,test = t.build_loaders(d,a)
    rows = []
    original_ck = load(path) if tag.endswith("_original") else None
    for split,loader in ((("val",val),) if smoke else (("val",val),("test",test))):
        paper = t.evaluate(net,loader,"cuda",d["stats"],a.lambda_grad)
        vals = []
        torch.cuda.synchronize()
        tic = perf_counter()
        for b in loader:
            y = t.inverse_n_norm(net(b["input"].to("cuda")),d["stats"]).cpu().double().flatten(1)
            idx = b["sample_idx"]
            truth = d["n"][idx].double().reshape(len(idx),-1)
            norm = truth.norm(dim=1)
            q = truth.sum(dim=1).abs()
            if not ((norm>0).all() and (q>0).all()):
                raise ValueError("undefined physical denominator")
            rel = (y-truth).norm(dim=1)/norm
            charge = (y-truth).sum(dim=1).abs()/q
            vals.extend(zip(idx.tolist(),b["case_id"].tolist(),rel.tolist(),charge.tolist()))
        seconds = perf_counter()-tic
        if len(vals)!=len(loader.dataset) or [v[0] for v in vals]!=loader.dataset.indices.tolist():
            raise ValueError("incomplete or reordered held-out states: "+tag)
        if not np.isfinite(np.asarray(vals)).all() or not all(map(math.isfinite,paper.values())):
            raise FloatingPointError("offline endpoint is nonfinite: "+tag)
        with (out/f"{tag}_{split}_states.csv").open("x",encoding="utf8",newline="") as f:
            w = csv.writer(f)
            w.writerow(("state_id","case_id","physical_rel_l2","abs_rel_charge"))
            w.writerows(vals)
        replay = None
        if original_ck is not None:
            target = original_ck["test"] if split=="test" else original_ck["best"]["diag"]["val"]
            replay = all(math.isclose(v,target[k],rel_tol=1e-3,abs_tol=1e-10) for k,v in paper.items())
        rows.append(dict(arm=tag,split=split,n=len(vals),physical_rel_l2=np.mean([v[2] for v in vals]),
                         abs_rel_charge=np.mean([v[3] for v in vals]),checkpoint_sha256=sha(path),
                         offline_metric_pass_s=seconds,offline_states_s=len(vals)/seconds,archive_replay=replay,
                         **{"source_"+k:v for k,v in paper.items()}))
    return rows
