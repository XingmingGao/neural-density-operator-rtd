"""Matched training extension. No changes to the run01 source or its hashes."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

import nn16 as prior
from nn16 import DATA, atomic, sha

BASE = prior.HERE / "run02"
PARENT = prior.BASE / "models" / "MLP_49"
JOBS = ["MLP_49"] + [f"{name}_{seed}" for seed in (50, 1, 2) for name in ("A", "B", "AC")]


def build(job):
    if job not in JOBS:
        raise ValueError(job)
    method, seed = job.split("_")
    base = job if method == "MLP" else "FNO_" + seed
    model, key = prior.build(base)
    signature = dict(parent_recipe=key, job=job, epochs=1500, lr=key["lr"],
                     code=sha(Path(__file__)), parent=sha(PARENT/"resume.pt") if method=="MLP" else None)
    return model, signature


def smooth(raw, st):
    return F.softplus(raw*st["nstd"] + st["nmean"], beta=10.) + 1e-12


def parent(key):
    snap = torch.load(PARENT/"resume.pt", weights_only=True, map_location="cpu")
    info = json.loads((PARENT/"done.json").read_text(encoding="utf8"))
    history = json.loads((PARENT/"history.json").read_text(encoding="utf8"))
    if not (snap["key"] == info["key"] == key["parent_recipe"]
            and snap["log"] == history and len(history)==1000 and history[-1]["epoch"]==1000
            and snap["best"] == info["best"] and sha(PARENT/"best.pt")==info["weights"]):
        raise RuntimeError("parent training history or recipe changed")
    return snap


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
        self.positive = job.split("_")[0] in ("A","AC")
        if self.positive:
            from scipy.io import loadmat
            self.st = loadmat(DATA, variable_names=["st"], simplify_cells=True)["st"]

    @torch.inference_mode()
    def raw(self, X):
        x = torch.tensor(np.asarray(X).reshape(-1, 5, 136), dtype=torch.float32)
        assert (x[:, 0, 0] == 0).all()
        z = self.net(x)[:, 0]
        if self.positive:
            # Return a standardized log density for the unchanged MATLAB inverse.
            z = (smooth(z, self.st).double()-self.st["nmean"])/self.st["nstd"]
        return z.double().numpy().copy()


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
    method = job.split("_")[0]
    use_dir = method == "AC"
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

    if method == "B":
        weights = torch.ones(136,device="cuda")
        weights[0] = weights[-1] = .5

    def fields(u):
        raw = model(u)[:, 0]
        if method in ("A","AC"):
            t = smooth(raw, st)
            return (t-st["nmean"])/st["nstd"], torch.expm1(t)*st["nscale"]
        if method == "B":
            density = torch.expm1(raw * st["nstd"] + st["nmean"]) * st["nscale"]
            return raw, density.clamp_min(0)
        return raw, None

    def base_loss(pred, target):
        return F.mse_loss(pred, target) + .01*F.mse_loss(pred.diff(), target.diff())

    resume = folder / "resume.pt"
    log, best, best_state = [], None, None
    if resume.exists() or method == "MLP":
        snap = torch.load(resume, weights_only=True, map_location="cpu") if resume.exists() else parent(key)
        if resume.exists() and snap["key"] != key:
            raise RuntimeError("refusing to mix data or protocols")
        model.load_state_dict(snap["model"])
        opt.load_state_dict(snap["opt"])
        log, best, best_state = snap["log"], snap["best"], snap["best_state"]
        del snap
    epochs = (1002 if method=="MLP" else 2) if smoke else key["epochs"]
    for epoch in range(len(log)+1, epochs+1):
        start = time.perf_counter()
        model.train()
        acc = torch.zeros(5, device="cuda", dtype=torch.float64)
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
                raw, n_hat = fields(x[ix])
            base = base_loss(raw, y[ix])
            rel = charge = x.new_zeros(())
            if method == "B":
                truth = torch.expm1(y[ix]*st["nstd"]+st["nmean"])*st["nscale"]
                error = n_hat-truth
                rel = (error.norm(dim=1)/truth.norm(dim=1).clamp_min(1e-12)).mean()
                charge = ((error@weights).abs()/(truth@weights).clamp_min(1e-30)).mean()
            loss = base + .01*direct + rel + charge
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            acc += len(ix)*torch.stack([loss, base, direct, rel, charge]).detach()
        model.eval()
        with torch.no_grad():
            score = sum(len(i)*base_loss(fields(x[i])[0], y[i]) for i in val.split(128))/len(val)
        total, base, direct, rel, charge = (acc/len(train)).tolist()
        row = dict(epoch=epoch, train=total, base=base, directional=direct, relative=rel, charge=charge,
                   validation=score.item(), seconds=time.perf_counter()-start)
        if best is None or row["validation"] < best["validation"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append(row)
        if epoch in (1,1001) or epoch % 20 == 0 or epoch == epochs:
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
    jobs = JOBS if args.jobs==["all"] else args.jobs
    for job in jobs:
        if not args.smoke:
            Predictor(job.split("_")[0]+"_"+("49" if job=="MLP_49" else "50"), True)
        fit(job, args.smoke)
    print("TRAINING_COMPLETE", flush=True)
