"""Deployment API. No model construction, file writes or GPU work on import."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = ROOT / "work/fupeng_full_local_20261209"
STUDY = FROZEN / "study"
PROGRAM = STUDY / "programs"
PRED = FROZEN / "extensions/rtd_py/predictors.py"
ARCH = PROGRAM / "offline_training_sources/FNO/train_fno_n_operator.py"
COMMON = PROGRAM / "operator_training_common.py"
ORIGINAL_CHECKPOINT = STUDY / "data/models/FNO/overall_best_n_operator_full.pt"
DATASET = STUDY / "data/training/density_dataset_Nd.pt"
OUT = HERE / "run_seed50"
C_SELECTION = OUT / "c_selection.json"
SHA = {
    ORIGINAL_CHECKPOINT: "29e22160b651a0c44625c8ca7802bde96c623b1ef00f6e99c1a393ba70ee4203",
    DATASET: "852a5b33d7b76eacafe852c4c5fb30d5d101031ed344e36ff921c06b5d27aafb",
    COMMON: "8a32ed83cd2f2b927e07221e60aa849b21f6e56c981ddad1c3e101270c1270e4",
    ARCH: "236024fa8668f1853f63c1426220f30442699dacd262dc738577667930bf5969",
    PRED: "b83064e9fadd3858b166a0e08cb56fd3b680bb1df0e48c34a55554fd006756c4",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_input(path):
    if sha(path)!=SHA[path]:
        raise ValueError(f"Frozen input mismatch: {path}")


def predictor_module():
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(PRED.parent))
    import predictors
    if Path(predictors.__file__).resolve()!=PRED:
        raise RuntimeError("another predictors module is loaded")
    return predictors


def smooth_transform(raw, stats):
    # log(1+n/n_scale) must be positive before expm1. Avoid a hard clip,
    # including at negative logits. The tiny floor prevents float32 underflow.
    import torch.nn.functional as F
    t = raw*float(stats["n_std"])+float(stats["n_mean"])
    return F.softplus(t,beta=10.)+1e-12


def physical(raw, stats, variant):
    import torch
    if variant=="A":
        return torch.expm1(smooth_transform(raw,stats))*float(stats["n_scale"])
    t = raw*float(stats["n_std"])+float(stats["n_mean"])
    return (torch.expm1(t)*float(stats["n_scale"])).clamp_min(0.)


def fitted(raw, stats, variant):
    if variant!="A":
        return raw
    return (smooth_transform(raw,stats)-float(stats["n_mean"]))/float(stats["n_std"])


def density_tensor(s, u, f0):
    """Differentiable solver-units analogue of s(u,f0), including inverse map.

    s must be returned by load_variant. u: [N] or [B,N] tensor; f0 is scalar,
    held fixed. No NumPy conversion or detached potential on the gradient path.
    """
    import math
    import torch
    if u.ndim not in (1,2) or u.shape[-1]!=s.n_points or s.input_names!=["u","x_over_L","log10_Nd_heavy"]:
        raise ValueError("incorrect potential shape or channel schema")
    v = u.reshape(-1,s.n_points).to(device=s.device,dtype=torch.float64)
    st = s.stats
    z = torch.linspace(0.,1.,s.n_points,device=v.device,dtype=v.dtype).expand_as(v)
    lognd = (math.log10(max(float(f0),st["nd_heavy_floor"]))-st["nd_heavy_log_mean"])/st["nd_heavy_log_std"]
    x = torch.stack(((v-st["u_mean"])/st["u_std"],z,torch.full_like(v,lognd)),dim=1).to(s.dtype)
    n = s.inverse(s.model(x)[:,0,:])
    return n[0] if u.ndim==1 else n


def load_variant(name, device="cpu"):
    """Load Baseline/A/B/C. Vector or [batch,grid] in solver units -> same shape.

    For autograd use s.inverse(s.model(x)[:,0,:]) on s.channels(U,f0) tensor
    input. Do NOT bypass s.inverse for A. C is available only after selection
    has been frozen and the full 1500-epoch model published.
    """
    return _load(name,device,require_check=True)


def _load(name,device,require_check):
    import torch
    name = str(name).upper()
    if name not in ("BASELINE","A","B","C"):
        raise ValueError("name must be Baseline, A, B, or C")
    for path in (ORIGINAL_CHECKPOINT,ARCH,COMMON,PRED):
        check_input(path)
    p = predictor_module()
    if name=="BASELINE":
        return p.Surrogate(ORIGINAL_CHECKPOINT,device=device)
    stage = OUT/name
    manifest = json.loads((stage/"published.json").read_text(encoding="utf8"))
    path = stage/"best.pt"
    if manifest["name"]!=name or manifest["epochs_completed"]!=1500 or sha(path)!=manifest["sha256"]:
        raise RuntimeError("incomplete or stale variant deployment")
    if require_check:
        checked = json.loads((stage/"interface_check.json").read_text(encoding="utf8"))
        if (checked["status"]!="pass" or checked["sha256"]!=manifest["sha256"]
                or checked["signature"]!=manifest["run_signature"]):
            raise RuntimeError("variant has not passed its deployment check")
    meta = torch.load(path,map_location="cpu",weights_only=False)
    if (meta["variant"]!=name or meta["source_sha256"]!=SHA[ORIGINAL_CHECKPOINT]
            or meta["dataset_sha256"]!=SHA[DATASET] or meta["run_signature"]!=manifest["run_signature"]):
        raise RuntimeError("variant lineage mismatch")
    if name=="C":
        selection = json.loads(C_SELECTION.read_text(encoding="utf8"))
        if (selection["status"]!="frozen" or meta["lambda_dir"]!=selection["lambda_dir"]
                or any(meta[k]!=selection[k] or manifest[k]!=selection[k] for k in ("screen_passed","selection_label"))
                or meta["selection_sha256"]!=sha(C_SELECTION)):
            raise RuntimeError("C lambda does not match frozen validation decision")

    class VariantSurrogate(p.Surrogate):
        def inverse(self, y):
            return physical(y,self.stats,name)

        def raw_inverse_unclamped(self,U,nd_heavy):
            if name=="A":
                # This architecture's native inverse has no clamp.
                return self(U,nd_heavy)
            return super().raw_inverse_unclamped(U,nd_heavy)

    surrogate = VariantSurrogate(path,device=device)
    if name=="C":
        surrogate.selection_label = selection["selection_label"]
        surrogate.screen_passed = selection["screen_passed"]
        surrogate.lambda_dir = selection["lambda_dir"]
    return surrogate
