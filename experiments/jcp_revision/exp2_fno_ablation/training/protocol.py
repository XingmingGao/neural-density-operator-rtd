"""Read-only reconstruction and split audit. No neural-net computation."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from artifacts import ARCH, COMMON, DATASET, HERE, ORIGINAL_CHECKPOINT, PRED, ROOT, SHA, check_input, sha

ARGS = dict(seed=50, epochs=1500, batch_size=128, lr=1e-5, weight_decay=1e-6,
            grad_clip=1.,lambda_grad=.01,width=96,modes=32,blocks=4,dropout=0.,
            selection_metric="val_total",device="cuda")
MODEL = dict(name="FNODensityNet",model_type="fno1d",in_channels=3,out_channels=1,
             n_points=136,width=96,modes=32,blocks=4,dropout=0.)
NAMES = ["u","x_over_L","log10_Nd_heavy"]
LAMBDAS = (.001,.01,.1)
C_FALLBACK = .001
C_FALLBACK_LABEL = "failed-screen/least-intervention fallback"
B_REL = B_CHARGE = 1.
PILOT_EPOCHS = 50
POLICY = dict(C_weights=LAMBDAS,C_screen_epochs=PILOT_EPOCHS,B_rel=B_REL,B_charge=B_CHARGE,
              A_softplus_beta=10., A_transformed_floor=1e-12,C_eps_relative_median=.01,
              validation_fit_gate=1.05,checkpoints_every=10,
              selection="eligible if val_total and val_rel<=1.05*matched baseline; rank by val_rel, val_charge, val_total, smaller lambda",
              finite_no_pass=dict(lambda_dir=C_FALLBACK,label=C_FALLBACK_LABEL,screen_passed=False,
                                  total_epochs=1500,requires_all_four_finite_completed_pilots=True),
              offline_test_metrics_owner="evaluation; training selects using validation only, never test or closed-loop metrics",
              checkpoint_selection="minimum validation base MSE + 0.01*gradient MSE, equal batch means, first tie")


def atomic(path,obj,save=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    if save:
        save(obj,tmp)
    else:
        with tmp.open("w",encoding="utf8",newline="\n") as f:
            json.dump(obj,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp,path)


def hash_array(a):
    return hashlib.sha256(np.asarray(a,dtype="<i8").tobytes()).hexdigest()


def audit():
    for p in SHA:
        check_input(p)
    ck,d = [torch.load(p,map_location="cpu",weights_only=False) for p in (ORIGINAL_CHECKPOINT,DATASET)]
    if any(ck["args"][k]!=v for k,v in ARGS.items()) or ck["model"]!=MODEL:
        raise ValueError("published recipe mismatch")
    if d["stats"]!=ck["stats"] or ck["input_names"]!=NAMES or d["input_names"]!=NAMES:
        raise ValueError("preprocessing mismatch")
    tr,va,te = indices = [np.asarray(d["splits"][s+"_idx"],dtype=np.int64) for s in ("train","val","test")]
    case,it = (np.asarray(d[k]) for k in ("case_id","iter_id"))
    if list(map(len,indices))!=[9565,1896,2075] or not np.array_equal(np.sort(np.concatenate(indices)),np.arange(len(case))):
        raise ValueError("state partition is not exhaustive and disjoint")
    cases = [set(case[idx].tolist()) for idx in indices]
    if ([len(s) for s in cases]!=[797,171,171] or any(cases[i]&cases[j] for i,j in [(0,1),(0,2),(1,2)])
            or any(set(np.asarray(d["splits"][s+"_cases"]).tolist())!=g for s,g in zip(("train","val","test"),cases))):
        raise ValueError("case partition mismatch or leakage")
    # Local (train-only) indices. No adjacent validation/test targets created.
    by = {(int(case[k]),int(it[k])):j for j,k in enumerate(tr)}
    pairs = np.array([(j,by[c,i+1]) for (c,i),j in by.items() if (c,i+1) in by],dtype=np.int64)
    if len(by)!=len(tr) or pairs.shape!=(8768,2):
        raise ValueError("unexpected trajectory cardinality")
    a,b = tr[pairs[:,0]],tr[pairs[:,1]]
    if not np.array_equal(it[b],it[a]+1) or not np.array_equal(case[a],case[b]):
        raise ValueError("trajectory discontinuity")
    if not np.array_equal(d["input"][a,1:].numpy(),d["input"][b,1:].numpy()):
        raise ValueError("a supposedly fixed direction channel changed")
    delta = d["n"][b].double()-d["n"][a].double()
    norms = np.linalg.norm(delta.numpy(),axis=-1)
    du = np.linalg.norm((d["u"][b].double()-d["u"][a].double()).numpy(),axis=-1)
    if not (np.isfinite(norms).all() and np.min(norms)>0 and np.isfinite(du).all() and np.min(du)>0):
        raise ValueError("invalid training increment")
    median = float(np.median(norms))
    fact = dict(args=ARGS,model=MODEL,stats=ck["stats"],input_names=NAMES,best_epoch_zero_based=ck["best"]["epoch"],
        input_hashes={p.relative_to(ROOT).as_posix():h for p,h in SHA.items()},
        source_hashes={p:sha(HERE/p) for p in ("train.py","artifacts.py","protocol.py")},
        policy=POLICY,split_states=list(map(len,indices)),split_cases=list(map(len,cases)),
        split_hashes={s:hash_array(idx) for s,idx in zip(("train","val","test"),indices)},
        train_adjacent_pairs=len(a),train_pairs_global_sha256=hash_array(tr[pairs]),
        median_delta_n=median,epsilon_dir=(.01*median)**2,
        steps_per_epoch=75,updates_per_full=112500,updates_per_pilot=3750,
        torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        memory_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None)
    if fact["gpu"]!="NVIDIA GeForce RTX 4070" or fact["torch"]!="2.5.1+cu124" or fact["cuda"]!="12.4":
        raise RuntimeError(f"GPU/runtime mismatch, no fallback: {fact['gpu']}, {fact['torch']}, {fact['cuda']}")
    return fact,d,pairs


def signature(fact):
    return hashlib.sha256(json.dumps(fact,sort_keys=True).encode()).hexdigest()
