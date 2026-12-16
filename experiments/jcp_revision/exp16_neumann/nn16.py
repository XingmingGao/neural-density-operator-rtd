"""Only PyTorch training / inference. MATLAB supplies features, splits and labels."""
import sys
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "NEW" / "summit" / "programs"
sys.path.insert(0, str(SRC))
BASE = HERE / "run01"
DATA = BASE / "dataset.mat"
MODELS = {
    "FNO": ("FNO/train_fno_n_operator.py", "FNODensityNet",
            dict(n_points=136, width=96, modes=32, blocks=4), 1500, 1e-5),
    "MLP": ("MLP/train_mlp_n_operator.py", "MLPDensityNet",
            dict(n_points=136, hidden=512, layers=4), 1000, 1e-5),
    "UNet": ("U-Net/train_n_operator.py", "UNet1D",
             dict(out_channels=1, base_channels=64, depth=3), 1500, 1e-4),
    "DeepONet": ("DeepONet/train_deeponet_n_operator.py", "DeepONetDensityNet",
                 dict(n_points=136, branch_width=512, branch_layers=4, trunk_width=256,
                      trunk_layers=4, latent_dim=256, coord_channel=1), 1500, 1e-4)
}
torch.set_num_threads(1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def build(job):
    name, seed = job.split("_")
    filename, cls, kwargs, epochs, lr = MODELS["FNO" if name == "C" else name]
    source = SRC / "offline_training_sources" / filename
    spec = importlib.util.spec_from_file_location(cls, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(int(seed))
    model = getattr(module, cls)(in_channels=5, **kwargs)
    signature = dict(job=job, network=sha(source), common=sha(SRC / "operator_training_common.py"),
                     entry=sha(Path(__file__)), dataset=sha(DATA), epochs=epochs, lr=lr)
    return model, signature


class Predictor:
    def __init__(self, job, smoke=False):
        self.net, key = build(job)
        folder = BASE / ("smoke" if smoke else "models") / job
        manifest = json.loads((folder / "done.json").read_text(encoding="utf8"))
        weights = folder / "best.pt"
        if manifest["key"] != key or sha(weights) != manifest["weights"]:
            raise RuntimeError("stale training record")
        self.net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.net.eval()

    @torch.inference_mode()
    def raw(self, X):
        x = torch.tensor(np.asarray(X).reshape(-1, 5, 136), dtype=torch.float32)
        assert (x[:, 0, 0] == 0).all()
        return self.net(x)[:, 0].double().numpy().copy()


def fit(job, smoke=False):
    from scipy.io import loadmat
    model, key = build(job)
    folder = BASE / ("smoke" if smoke else "models") / job
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    if done.exists():
        Predictor(job, smoke)
        print("verified", job, flush=True)
        return
    data = loadmat(DATA, simplify_cells=True)
    st = data["st"]
    use_dir = job.startswith("C_")
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=key["lr"], weight_decay=1e-6)
    x = torch.tensor(data["X"], device="cuda", dtype=torch.float32).contiguous()
    y = torch.tensor(data["Y"], device="cuda", dtype=torch.float32).contiguous()
    ids = torch.as_tensor(data["group"], device="cuda")
    train = torch.where(ids == 1)[0]
    val = torch.where(ids == 2)[0]
    assert (x[:, 0, 0] == 0).all()
    if smoke:
        train, val = train[:256], val[:128]
    if use_dir:
        pairs = data["pairs"].astype(np.int64) - 1
        assert (ids[pairs] == 1).all() and (ids[pairs+1] == 1).all()
        mask = torch.zeros_like(y[:, 0])
        mask[pairs] = 1
        dx, dn = torch.zeros_like(x), torch.zeros_like(y)
        # Difference in double precision before transfer; variable muL must move too.
        dx[pairs] = torch.as_tensor(data["X"][pairs+1]-data["X"][pairs],
                                    device="cuda", dtype=x.dtype)
        dn[pairs] = torch.as_tensor(data["n"][pairs+1]-data["n"][pairs],
                                    device="cuda", dtype=x.dtype)

    def fields(u):
        raw = model(u)[:, 0]
        density = torch.expm1(raw * st["nstd"] + st["nmean"]) * st["nscale"]
        return raw, density.clamp_min(0)

    def base_loss(pred, target):
        return F.mse_loss(pred, target) + .01*F.mse_loss(pred.diff(), target.diff())

    resume = folder / "resume.pt"
    log, best, best_state = [], None, None
    if resume.exists():
        snap = torch.load(resume, weights_only=True, map_location="cpu")
        if snap["key"] != key:
            raise RuntimeError("refusing to mix data or protocols")
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["opt"])
        log, best, best_state = snap["log"], snap["best"], snap["best_state"]
        del snap
    epochs = 2 if smoke else key["epochs"]
    for epoch in range(len(log)+1, epochs+1):
        start = time.perf_counter()
        model.train()
        acc = torch.zeros(3, device="cuda", dtype=torch.float64)
        # Identical epoch permutation across the paired FNO/C runs and resumes.
        rng = torch.Generator(device="cuda").manual_seed(int(job.split("_")[1])*10000+epoch)
        order = train[torch.randperm(len(train), device="cuda", generator=rng)]
        for ix in order.split(128):
            direct = x.new_zeros(())
            if use_dir:
                (raw, _), (_, jvp) = torch.func.jvp(fields, (x[ix],), (dx[ix],))
                relative = (jvp-dn[ix]).square().sum(-1)/(dn[ix].square().sum(-1)+data["epsdir"])
                direct = (relative*mask[ix]).sum()/mask[ix].sum().clamp_min(1.)
            else:
                raw = model(x[ix])[:, 0]
            base = base_loss(raw, y[ix])
            loss = base + .01*direct
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            acc += len(ix)*torch.stack([loss, base, direct]).detach()
        model.eval()
        with torch.no_grad():
            score = sum(len(i)*base_loss(model(x[i])[:, 0], y[i]) for i in val.split(128))/len(val)
        total, base, direct = (acc/len(train)).tolist()
        row = dict(epoch=epoch, train=total, base=base, directional=direct,
                   validation=score.item(), seconds=time.perf_counter()-start)
        if best is None or row["validation"] < best["validation"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append(row)
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            atomic(resume, dict(key=key, log=log, model=model.state_dict(), opt=opt.state_dict(),
                                best=best, best_state=best_state))
            print(job, epoch, best["epoch"], row, flush=True)
        atomic(folder / "progress.json", dict(job=job, latest=row, target=epochs, best=best))
    atomic(folder / "best.pt", best_state)
    atomic(folder / "history.json", log)
    atomic(done, dict(key=key, weights=sha(folder/"best.pt"), best=best, epochs=len(log)))
    Predictor(job, smoke)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for job in args.jobs:
        fit(job, args.smoke)
