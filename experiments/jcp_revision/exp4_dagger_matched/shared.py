"""Task 4: shared paths, predeclared choices, and provenance."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/"work/fupeng_full_local_20261209"
SRC=RUN/"extensions/rtd_py"
TRAIN=RUN/"study/programs"
CK=RUN/"study/data/models/FNO/overall_best_n_operator_full.pt"
DATA=RUN/"study/data/training/density_dataset_Nd.pt"
POOL=RUN/"extensions/results/dagger/fno_r1_data.pkl"
REF=RUN/"extensions/results/benchmark/conventional.pkl"
SPECTRA=HERE.parent/"exp2_fno_ablation/evaluation"
STEPS,BATCH,SEED,LR=11250,128,0,1e-5
ARMS=("control","augmented","weighted","near")


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def writej(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    t.replace(p)


def csvout(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    t=p.with_name(p.name+".tmp")
    with t.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    t.replace(p)


def readj(p):return json.loads(p.read_text(encoding="utf-8"))


def signed_rules(near_mode):
    probe=readj(HERE.parent/"probe.json")["artifacts"]
    assert digest(CK)==probe["FNO"]["sha256"] and digest(DATA)==probe["dataset"]["sha256"]
    assert digest(SRC/"solver.py")==probe["solver"]["sha256"]
    return dict(model="FNO",seed=SEED,start="identical published checkpoint",lr=LR,steps=STEPS,
                batch=BATCH,validation_every=75,near_mode=near_mode,weighted_quota=16,
                aug_quota="balanced cumulative fraction 6290 / 15855 (50 or 51 of 128)",
                sampling="deterministic shuffled cycles, source-dependent streams, no incomplete batches",
                eval_selection="minimum original validation total and separately last matched update",
                hashes={str(p.relative_to(ROOT)):digest(p) for p in
                        (DATA,CK,POOL,REF,SRC/"dagger.py",SRC/"solver.py",SRC/"predictors.py",
                         TRAIN/"operator_training_common.py",SPECTRA/"spectra.py",HERE/"train_matched.py",HERE/"shared.py")})


def load_inputs():
    import pickle
    import numpy as np
    import torch
    d=torch.load(DATA,weights_only=False,map_location="cpu")
    x=pickle.loads(POOL.read_bytes())
    assert all(np.isfinite(x[k]).all() for k in ("U","N","F0"))
    assert x["U"].shape==x["N"].shape==(6290,136) and abs(x["U"]).max()<1.
    assert all(bool(a[3]) for a in x["meta"]) and len(x["meta"])==6290
    groups={}
    for idx,(e,b,j,_) in enumerate(x["meta"]):
        g=groups.setdefault((float(e),float(b)),{})
        if int(j) in g:raise ValueError("duplicate trajectory sample")
        g[int(j)]=idx
    assert len(groups)==1044
    return d,x,groups


def activate():
    for p in (TRAIN,SRC):sys.path.insert(0,str(p))
