"""Shared conventions and read-only bindings for stage 3 step 1."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
JCP=HERE.parents[1]
ROOT=JCP.parents[1]
TRAIN=HERE.parent/"training"
PREV=JCP/"exp2_fno_ablation/evaluation"
OLD=PREV/"runs/seed50_sqB_02"
OUT=HERE/"run01"
sys.path.insert(0,str(PREV))
import core as C
import spectra as D
if Path(C.__file__).resolve()!=PREV/"core.py":
    raise RuntimeError("ambiguous solver imports")
np=C.np
SEEDS=(50,1,2)
VARIANTS=("BASELINE","C","AC")
SELECT=("val_total","val_rel_n_phys")
STUDY={"val_total":"primary_val_loss","val_rel_n_phys":"sensitivity_val_phys"}


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def label(v,seed,sel):
    return f"{v}_s{seed}_{sel}"


def train_state():
    d=TRAIN/"run01"
    if (d/"failure.json").exists():
        raise RuntimeError("training reports failure; no timing until reviewed")
    return C.readj(d/"active.json") if (d/"active.json").exists() else {}


def entry(api,v,seed,sel):
    p=api.entry_path(v,seed,sel)
    if not p.is_file():
        return dict(name=v,seed=seed,criterion=sel,status="missing_registry",reason="no published entry")
    row=C.readj(p)
    if (row["name"],row["seed"],row["criterion"])!=(v,seed,sel):
        raise RuntimeError(f"registry identity: {p}")
    if row["status"]=="ready":
        path=ROOT/row["checkpoint"]
        if not path.resolve().is_relative_to(ROOT) or C.sha(path)!=row["sha256"]:
            raise RuntimeError(f"checkpoint integrity: {p}")
        if row.get("history") and row.get("history_sha256") and C.sha(ROOT/row["history"])!=row["history_sha256"]:
            raise RuntimeError(f"validation history integrity: {p}")
    return dict(row,registry_sha256=C.sha(p))


def inventory(api):
    rows=[]
    for s in SEEDS:
        for v in VARIANTS:
            for criterion in SELECT:
                rows.append(entry(api,v,s,criterion))
    # Never substitute a numerically different replay for the historical seed.
    for sel in SELECT:
        p=api.entry_path("C_REPLAY",50,sel)
        if p.is_file():
            rows.append(entry(api,"C_REPLAY",50,sel))
    return rows


def signature(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()


def model_digest(net):
    h=hashlib.sha256()
    for name,t in sorted(net.model.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        h.update(repr((name,a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    h.update(json.dumps([net.stats,net.input_names,net.cfg if hasattr(net,"cfg") else {}],
                        sort_keys=True,default=str).encode())
    return h.hexdigest()


def bind_catalog(api,rows):
    first={}
    training_protocol=C.readj(TRAIN/"run01/protocol.json")
    expected=training_protocol["inherited"]
    sig=signature(training_protocol)
    if train_state().get("signature")!=sig:
        raise RuntimeError("training completion and protocol signatures differ")
    for p,h in training_protocol["code"].items():
        if C.sha(TRAIN/p)!=h:
            raise RuntimeError("training source differs from frozen protocol: "+p)
    for r in rows:
        v,s,k=r["name"],r["seed"],r["criterion"]
        r["id"]=label(v,s,k)
        if r["status"]!="ready":
            if v in ("AC","BASELINE","C") and not (s==50 and k==SELECT[1] and v in ("BASELINE","C")):
                raise ValueError("required checkpoint not ready: "+r["id"])
            continue
        if (r["split_hashes"]!=expected["split_hashes"] or r["trained_epochs"]!=1500 or r["updates"]!=112500
                or r["dataset_sha256"]!=C.readj(JCP/"probe.json")["artifacts"]["dataset"]["sha256"]
                or (r.get("signature") is not None and r["signature"]!=sig)):
            raise ValueError("training lineage/split/budget mismatch: "+r["id"])
        if r["origin"] in ("new training","archived-pilot replay"):
            history=C.readj(ROOT/r["history"])
            best=min(history,key=lambda x:x["val"][api.CRITERIA[k]])
            if len(history)!=1500 or best["epoch"]!=r["epoch_one_based"] or best["val"]!=r["val"]:
                raise ValueError("registered checkpoint is not validation minimum: "+r["id"])
        net=api.load_variant(v,seed=s,criterion=k,device="cpu")
        if str(net.device)!="cpu" or net.model.training or net.n_points!=136:
            raise ValueError("incompatible deployment "+r["id"])
        digest=model_digest(net)
        # Collapse identical choices WITHIN a trained model only; groups never gain a seed.
        ident=(v,s,digest)
        r.update(model_state_sha256=digest,measured_as=first.setdefault(ident,r["id"]))
    return rows


def protocol(rows):
    frozen=C.protocol()
    paths=[HERE/p for p in ("domain.py","evaluate.py","aggregate.py")]
    paths.extend(PREV/p for p in ("core.py","spectra.py","tables.py","run.py"))
    paths.extend([C.MATRIX,C.SRC/"predictors.py",C.SRC/"solver.py",C.REF,TRAIN/"phase3_api.py",
                  TRAIN/"run_phase3.py",TRAIN/"run01/protocol.json",JCP/"exp2_fno_ablation/training/artifacts.py"])
    return dict(schema=1,seed_order=SEEDS,selectors=STUDY,cap=C.CAP,tol=C.TOL,grid="4 x 36 forward",
                temp_K=300,threads=1,python=sys.version,cpu=platform.processor(),host=platform.node(),
                packages={k:importlib.metadata.version(k) for k in ("torch","numpy","psutil","threadpoolctl")},
                inputs={p.relative_to(ROOT).as_posix():C.sha(p) for p in paths},
                frozen_solver_hashes=frozen["hashes"],catalog=rows)


def exact_prior(r):
    """Only consider seed-50 released loss checkpoints; no prior timing imported."""
    if r["seed"]!=50 or r["name"] not in ("BASELINE","C"):
        return None
    name="baseline" if r["name"]=="BASELINE" else "C"
    d=OLD/name
    hashes=C.readj(d/"model.json")["hashes"]
    if not any(p.endswith(".pt") and h==r["sha256"] for p,h in hashes.items()):
        return None
    for p,h in hashes.items():
        if C.sha(ROOT/p)!=h:
            return None
    old=C.readj(OLD/"protocol.json")
    for p in (PREV/"core.py",PREV/"spectra.py",C.SRC/"solver.py",C.SRC/"predictors.py",C.REF):
        if C.sha(p)!=old["hashes"].get(p.relative_to(ROOT).as_posix()):
            return None
    return d


class Quiet:
    """Check known workloads between measured solves; cache unchanged PID identities."""
    def __init__(self):
        self.seen={}

    def blockers(self):
        import psutil
        blocked=[]
        for p in psutil.process_iter(["pid","name"]):
            if p.pid==os.getpid() or not (p.info["name"] or "").lower().startswith(("python","torchrun","matlab","baltamatica")):
                continue
            try:
                key=(p.pid,p.create_time())
                if key not in self.seen:
                    args=" ".join(p.cmdline()).lower().replace("\\","/")
                    self.seen[key]=any(x in args for x in (
                        "run_phase3.py","/training/","train.py","torchrun","dagger","cosine",
                        "u50_trapezoid","run_matrix","/exp5_ood","/exp3_hybrid","b_squared",
                        "exp6_training","exp4_dagger","-batch"))
                if self.seen[key]:
                    blocked.append(p.pid)
            except psutil.AccessDenied:
                blocked.append(p.pid)
            except psutil.NoSuchProcess:
                pass
        return blocked

    def require(self):
        pids=self.blockers()
        if pids:
            raise RuntimeError(f"quiet window lost: {pids}; in-flight sample not committed")


def progress(stage,**kw):
    C.writej(HERE/"execution/status.json",dict(stage=stage,epoch=time.time(),pid=os.getpid(),**kw))
