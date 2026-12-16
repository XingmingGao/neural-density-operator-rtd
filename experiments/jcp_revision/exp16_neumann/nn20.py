"""S1 fine-tuning on MATLAB-labelled visits. No transport or paper metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.nn import functional as F

import nn16
import nn17
from nn16 import HERE, DATA, atomic, sha


ROOT = HERE / "run05"
ARMS = {"FNO_50": ("control", "augmented", "weighted", "near"),
        "MLP_49": ("control", "augmented", "converged")}


def recipe(job, arm, smoke):
    assert arm in ARMS[job]
    source = nn16 if job == "FNO_50" else nn17
    original = source.BASE / "models" / job
    labeldir = ROOT / "collect" / "full" / job
    assert (labeldir / "pass.mat").exists()
    meta = json.loads((original / "done.json").read_text(encoding="utf8"))
    assert meta["epochs"] == 1500
    labels = labeldir / "labels.mat"
    steps = 11250 if job == "FNO_50" else None
    key = dict(entry=sha(Path(__file__)), run=job, arm=arm, parent=meta["weights"],
               dataset=sha(DATA), labels=sha(labels), smoke=smoke, seed=0,
               lr=1e-5, batch=128, wd=1e-6, grad=0.01, steps=steps,
               epochs=None if steps else 300, rule="last" if steps else "best")
    folder = ROOT / ("tests" if smoke else "models") / job / arm
    return source, key, labels, folder


class Predictor(nn16.Predictor):
    def __init__(self, job, arm, smoke=False):
        source, key, _, folder = recipe(job, arm, smoke)
        self.net = source.Predictor(job).net
        meta = json.loads((folder / "done.json").read_text(encoding="utf8"))
        weight = folder / (key["rule"]+".pt")
        if meta["key"] != key or sha(weight) != meta[key["rule"]]:
            raise RuntimeError("unverified aggregation weights")
        self.net.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
        self.net.eval()


def cycle(pool, count, seed):
    if not count:
        return np.empty(0, dtype=np.int64)
    assert len(pool)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(pool)
                           for _ in range((count+len(pool)-1)//len(pool))])[:count]


def quotas(arm, old, extra, steps, batch):
    # Matched optimizer steps; retain the original proportional exposure rule
    # but compute its numerator and denominator from this training split.
    if arm == "augmented":
        t = np.arange(steps+1, dtype=np.int64)
        return np.diff(t*batch*extra//(old+extra))
    if arm in ("near", "weighted"):
        return np.full(steps, batch//8, dtype=np.int64)
    return np.zeros(steps, dtype=np.int64)


def fit(job, arm, smoke):
    source, key, labels, folder = recipe(job, arm, smoke)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"done.json").exists():
        Predictor(job, arm, smoke)
        return
    data = loadmat(DATA, simplify_cells=True)
    new = loadmat(labels, simplify_cells=True)
    assert new["weights"] == key["parent"]
    train = np.flatnonzero(data["group"] == 1)
    val = np.flatnonzero(data["group"] == 2)
    train_ids = np.unique(data["id"][train])
    assert np.isin(new["id"], train_ids).all()
    assert not np.isin(new["id"], data["id"][data["group"] != 1]).any()
    assert np.array_equal(new["near"].astype(bool), new["step"] >= new["limit"]-2)
    extra = np.arange(len(new["id"]))
    if arm == "near":
        extra = np.flatnonzero(new["near"])
    elif arm == "converged":
        extra = np.flatnonzero(new["passed"])
    if not len(extra):
        raise ValueError(f"No labelled cases for {job}/{arm}; do not substitute another arm")
    if smoke:
        # Keep all stored steps for the first three eligible new trajectories.
        train, val = train[:256], val[:128]
        cases = np.unique(new["id"][extra])[:3]
        extra = extra[np.isin(new["id"][extra], cases)]
        if len(cases) != 3:
            raise ValueError("insufficient eligible cases for smoke")
    device = "cpu" if smoke else "cuda"
    old, batch = len(train), key["batch"]
    x, y = [torch.as_tensor(np.concatenate([data[field][train], new[field][extra]]),
                            dtype=torch.float32, device=device).contiguous() for field in ("X", "Y")]
    vx, vy = [torch.as_tensor(data[field][val], dtype=torch.float32, device=device).contiguous()
              for field in ("X", "Y")]
    assert (x[:, 0, 0] == 0).all() and torch.isfinite(x).all() and torch.isfinite(y).all()
    model = source.Predictor(job).net.to(device)
    torch.manual_seed(key["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=key["lr"], weight_decay=key["wd"])
    if job == "FNO_50":
        steps = 3 if smoke else key["steps"]
        q = quotas(arm, old, len(extra), steps, batch)
        added = int(sum(q))
        idx = np.empty((steps, batch), dtype=np.int64)
        mask = np.arange(batch)[None, :] >= batch-q[:, None]
        idx[~mask] = cycle(np.arange(old), steps*batch-added, 119)
        idx[mask] = old+cycle(np.arange(len(extra)), added, 347)
        idx = torch.as_tensor(idx, device=device, dtype=torch.long)
        chunks = 1 if smoke else steps//75
    else:
        size = old if arm == "control" else len(x)
        chunks = 2 if smoke else key["epochs"]
        added = (size-old)*chunks
        steps = chunks*((size+batch-1)//batch)
    print("begin", job, arm, steps, added, flush=True)

    def loss(xb, yb):
        pred = model(xb)[:, 0]
        return F.mse_loss(pred, yb) + key["grad"]*F.mse_loss(pred.diff(), yb.diff())

    resume = folder/"resume.pt"
    log = []
    best = state = None
    count = 0
    if resume.exists():
        snap = torch.load(resume, weights_only=True, map_location="cpu")
        if snap["key"] != key:
            raise RuntimeError("aggregation protocol changed")
        model.load_state_dict(snap["net"])
        opt.load_state_dict(snap["opt"])
        best, state, log, count = snap["best"], snap["state"], snap["log"], snap["count"]
        del snap
    for chunk in range(len(log), chunks):
        if job == "FNO_50":
            batches = idx[chunk*(steps//chunks):(chunk+1)*(steps//chunks)]
        else:
            g = torch.Generator().manual_seed(key["seed"]+chunk)
            batches = torch.randperm(size, generator=g).to(device).split(batch)
        model.train()
        for i in batches:
            value = loss(x[i], y[i])
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            count += 1
        model.eval()
        with torch.no_grad():
            score = sum(len(a)*loss(a,b) for a,b in zip(vx.split(batch),vy.split(batch)))/len(vx)
        row = dict(chunk=chunk+1, step=count, validation=score.item(), last_batch=value.item())
        json.dumps(row, allow_nan=False)
        if best is None or row["validation"] < best["validation"]:
            best = row
            state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        log.append(row)
        if (chunk+1)%10 == 0 or chunk+1 == chunks:
            atomic(resume, dict(key=key, log=log, best=best, state=state, count=count,
                                net=model.state_dict(), opt=opt.state_dict()))
            atomic(folder/"progress.json", row)
            print(job, arm, row, flush=True)
    assert count == steps
    atomic(folder/"best.pt", state)
    atomic(folder/"last.pt", {k: v.detach().cpu() for k,v in model.state_dict().items()})
    atomic(folder/"validation.json", log)
    atomic(folder/"done.json", dict(key=key, steps=count, best_step=best["step"],
                                    labels=len(extra) if added else 0, added_draws=added,
                                    best=sha(folder/"best.pt"), last=sha(folder/"last.pt")))
    Predictor(job, arm, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=ARMS)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    if not options.smoke:
        for name in ARMS[options.job]:
            Predictor(options.job, name, True)
        assert (HERE/"run04"/"models"/"curve_FNO_50"/"done.json").exists(), "queue behind S1 training"
    for name in ARMS[options.job]:
        fit(options.job, name, options.smoke)
    print("AGGREGATION_TRAINED", options.job, "smoke", options.smoke, flush=True)
