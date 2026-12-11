"""Frozen 2.1 evaluation design and numerical primitives. No training."""
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
TRAIN=HERE.parent/"training"
RUN=ROOT/"work/fupeng_full_local_20261209"
SRC=RUN/"extensions/rtd_py"
MATRIX=ROOT/"NEW/summit/releases/fno_initial_guess_20261209/study_release/programs/aitken_matrix/run_matrix.py"
MATRIX_DATA=ROOT/"NEW/summit/experiments/aitken_matrix_20261209"
REF=RUN/"extensions/results/benchmark/conventional.pkl"
CKPT=RUN/"study/data/models/FNO/overall_best_n_operator_full.pt"
MODELS=("baseline","A","B","C")
RULES=("half","aa_aitken")
EFS=(.023953,.067097,.098348,.123456)
GRID=tuple((c,i) for c in range(4) for i in range(36))
SMOKE=((0,0),(0,1),(3,0))
TOL=1e-6
CAP={"half":20001,"aa_aitken":2001}
Q=1.60218


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def ahash(x):
    return hashlib.sha256(np.asarray(x,dtype="<f8",order="C").tobytes()).hexdigest()


def readj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def writej(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(t,p)


def bind(p,data):
    data=json.loads(json.dumps(data,allow_nan=False))
    if p.exists():
        if readj(p)!=data:
            raise RuntimeError(f"stale provenance: {p}; use a fresh run ID")
    else:
        if p.parent.is_dir() and any(p.parent.iterdir()):
            raise RuntimeError(f"nonempty directory without protocol: {p.parent}")
        writej(p,data)


def save(p,meta,**arrays):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez(f,meta=json.dumps(meta,allow_nan=False),**arrays)
    os.replace(t,p)


def load(p):
    with np.load(p,allow_pickle=False) as z:
        return json.loads(z["meta"].item()),{k:z[k] for k in z.files if k!="meta"}


def references():
    if sha(REF)!=readj(MATRIX_DATA/"protocol.json")["inputs"]["conventional.pkl"]:
        raise ValueError("unrecognized conventional reference")
    records=pickle.loads(REF.read_bytes())
    refs={}
    if len(records)!=144:
        raise ValueError("reference grid length")
    for (c,i),r in zip(GRID,records):
        if not (r["Ef"]==EFS[c] and r["idx"]==i and np.isclose(r["ub"],i/100,rtol=0,atol=1e-15)):
            raise ValueError("reference ordering/units mismatch")
        if r["converged"] and not (r["u"].shape==(136,) and np.isfinite(r["u"]).all()
                and np.allclose(r["u"][[0,-1]],[0,-i*Q/100],atol=1e-12,rtol=0)
                and np.isfinite(r["J"]) and r["F0"]>0 and r["residuals"][-1]<TOL):
            raise ValueError("invalid conventional solution")
        refs[c,i]=r
    if [k for k,r in refs.items() if not r["converged"]]!=[(1,13)]:
        raise ValueError("unexpected 143-site pool")
    return refs


def protocol():
    import importlib.metadata as md
    frozen=readj(MATRIX_DATA/"protocol.json")["inputs"]
    files=[REF,CKPT,MATRIX,SRC/"solver.py",SRC/"predictors.py",SRC/"jacobian_check.py",
           RUN/"study/programs/offline_training_sources/FNO/train_fno_n_operator.py",
           RUN/"study/programs/operator_training_common.py"]
    files.extend(HERE/k for k in ("core.py","spectra.py","run.py","tables.py"))
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    probe=readj(HERE.parents[1]/"probe.json")
    for name in ("solver","predictors","FNO","jacobian_check"):
        a=probe["artifacts"][name]
        if hashes.get(a["path"])!=a["sha256"]:
            raise ValueError("probe mismatch: "+name)
    for p in files:
        if p.name in frozen and hashes[p.relative_to(ROOT).as_posix()]!=frozen[p.name]:
            raise ValueError("frozen input changed: "+p.name)
    return dict(schema=1,hashes=hashes,ef_internal=EFS,cap=CAP,tol=TOL,temperature_K=300,
                Python=sys.version,packages={s:md.version(s) for s in ("numpy","torch","threadpoolctl","psutil")},
                ref_pool=143,missing_ref=[1,13],threads=1,fd_h=1e-5,seed=50)


def blockers():
    """Only expose PID/name, not command lines. Reject ambiguous Python processes."""
    import psutil
    found=[]
    for p in psutil.process_iter(["pid","name"]):
        if p.pid==os.getpid() or not (p.info["name"] or "").lower().startswith(("python","torchrun")):
            continue
        try:
            args=" ".join(p.cmdline()).lower().replace("\\","/")
            if any(s in args for s in ("/training/", "train.py","b_squared.py","torchrun","run_seed50",
                                       "u50", "exp3_hybrid", "exp5_ood", "exp1_013",
                                       "diagnose.py","run_matrix.py")):
                found.append(p.pid)
        except psutil.AccessDenied:
            found.append(p.pid)
        except psutil.NoSuchProcess:
            pass
    return found


def point_path(out,rule,c,i):
    return out/rule/f"ef{c}_b{i:02}.npz"


def solve(s,dev,net,f0,nx,u0,rule,proposal):
    u=u0.copy()
    hist=[]
    k=calls=0
    status="budget"
    checked=None
    started=perf_counter()
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        try:
            while k<CAP[rule]:
                calls+=1
                n=net(u,f0)
                direction=s.newton_direction(dev,u,n,nx)[0]
                r=float(np.max(np.abs(direction))/(2*s.Q))
                if not np.isfinite(r) or not np.isfinite(n).all():
                    status="nonfinite"
                    break
                checked=r
                if r<TOL:
                    status="converged"
                    break
                if rule=="half":
                    u=s.apply_update(u,direction,.5)
                else:
                    u,hist=proposal(u,direction,"aa_aitken",hist)
                k+=1
                if not np.isfinite(u).all():
                    status="nonfinite"
                    break
        except (FloatingPointError,OverflowError,np.linalg.LinAlgError):
            status="numerical_exception"
    return u,dict(status=status,updates=k,calls=calls,last_checked_V=checked,
                  t_loop_s=perf_counter()-started,cap=CAP[rule])


def endpoint(s,dev,net,u,ref,meta):
    if meta["status"] not in ("converged","budget"):
        return {}
    f0=ref["F0"]
    n=net(u,f0)
    step=float(np.max(np.abs(s.newton_direction(dev,u,n,dev.doping(f0))[0]))/(2*s.Q))
    meta.update(endpoint_step_V=step if np.isfinite(step) else None)
    if not np.isfinite(n).all() or not np.isfinite(step):
        meta["status"]="endpoint_nonfinite"
        return {}
    if meta["status"]=="converged" and (step>=TOL or not np.isclose(step,meta["last_checked_V"],rtol=1e-9,atol=1e-14)):
        meta["status"]="endpoint_check_failed"
        return {}
    meta.update(neg_post_nodes=int((n<0).sum()),min_post=float(n.min()),neg_pre_nodes=None,min_pre=None)
    if hasattr(net,"raw_inverse_unclamped"):
        raw=net.raw_inverse_unclamped(u,f0)
        if np.isfinite(raw).all():
            meta.update(neg_pre_nodes=int((raw<0).sum()),min_pre=float(raw.min()))
    if meta["status"]=="converged":
        j=float(s.current_density(dev,u,-ref["ub"]*s.Q,ref["Ef"]))
        if not np.isfinite(j):
            meta["status"]="current_nonfinite"
            return {}
        meta["J_raw"]=j
        if ref["converged"]:
            meta["u_rel"]=float(np.linalg.norm(u-ref["u"])/np.linalg.norm(ref["u"]))
            meta["e_J"]=abs(j-ref["J"])/abs(ref["J"]) if ref["idx"] and ref["J"] else None
    return dict(n=n)
