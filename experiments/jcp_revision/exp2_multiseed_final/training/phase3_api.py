"""Solver and offline-evaluation API for the frozen dual-selector experiment."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
V1=HERE.parents[1]/"exp2_fno_ablation/training"
sys.dont_write_bytecode=True
sys.path.insert(0,str(V1))
import artifacts as art
if Path(art.__file__).resolve()!=V1/"artifacts.py":
    raise RuntimeError("ambiguous legacy artifacts import; use a clean interpreter")
ROOT=art.ROOT
REG=HERE/"registry"
CRITERIA={"val_total":"base","val_rel_n_phys":"rel_phys"}
density_tensor=art.density_tensor


def canonical(name):
    name=name.upper()
    if name=="A+C":
        name="AC"
    if name not in ("BASELINE","C","AC","C_REPLAY"):
        raise ValueError(name)
    return name


def entry_path(name,seed,criterion):
    if seed not in (1,2,50) or criterion not in CRITERIA:
        raise ValueError((seed,criterion))
    return REG/f"{canonical(name)}_s{seed}_{criterion}.json"


def reference(name,seed=50,criterion="val_total"):
    return json.loads(entry_path(name,seed,criterion).read_text(encoding="utf8"))


def from_path(path,name,device):
    P=art.predictor_module()
    if canonical(name)!="AC":
        return P.Surrogate(path,device=device)
    class Smooth(P.Surrogate):
        def inverse(self,raw):
            return art.physical(raw,self.stats,"A")
        def raw_inverse_unclamped(self,u,f0):
            return self(u,f0)
    return Smooth(path,device=device)


def load_variant(name,seed=50,criterion="val_total",device="cpu"):
    rec=reference(name,seed,criterion)
    if rec["status"]!="ready":
        raise FileNotFoundError(rec["reason"])
    if (rec["name"],rec["seed"],rec["criterion"])!=(canonical(name),seed,criterion):
        raise RuntimeError("registry identity mismatch")
    path=ROOT/rec["checkpoint"]
    if art.sha(path)!=rec["sha256"]:
        raise RuntimeError("checkpoint digest mismatch")
    return from_path(path,name,device)
