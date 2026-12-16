"""Supplementary training only. MATLAB owns all solver and paper statistics."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from nn16 import HERE, DATA, Predictor as Base, atomic, build, sha


ROOT = HERE / "run04"
JOBS = [f"dual_{name}_{seed}" for seed in (1, 2, 3) for name in ("MLP", "FNO")]
JOBS += [f"{plan}_{job}" for job in ("MLP_49", "FNO_50") for plan in ("cos", "curve")]
RULES = ("validation", "physical")


def recipe(run, smoke):
    assert run in JOBS
    plan, job = run.split("_", 1)
    net, source = build(job)
    epochs = 2000 if plan == "cos" else 1500
    folder = ROOT / ("trial" if smoke else "models") / run
    key = dict(entry=sha(Path(__file__)), run=run, parent_recipe=source, smoke=smoke,
               epochs=2 if smoke else epochs, plan=plan, lr=source["lr"], batch=128,
               gradient=0.01, wd=1.e-6, clip=1.0, select=list(RULES))
    return net, key, folder


class Predictor(Base):
    def __init__(self, run, rule, smoke=False):
        assert rule in RULES
        self.net, key, folder = recipe(run, smoke)
        meta = json.loads((folder / "done.json").read_text(encoding="utf8"))
        weights = folder / (rule+".pt")
        if meta["key"] != key or sha(weights) != meta["hash"][rule]:
            raise RuntimeError(f"unverified weight or recipe: {run}/{rule}")
        self.net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        self.net.eval()


def fit(run, smoke=False):
    from scipy.io import loadmat
    net, key, folder = recipe(run, smoke)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    if done.exists():
        for rule in RULES:
            Predictor(run, rule, smoke)
        print("verified", run, flush=True)
        return
    data = loadmat(DATA, simplify_cells=True)
    st = data["st"]
    x, y, n = [torch.tensor(data[field], dtype=torch.float32, device="cuda").contiguous()
               for field in ("X", "Y", "n")]
    group = torch.as_tensor(data["group"], device="cuda")
    train, val = [torch.where(group == j)[0] for j in (1, 2)]
    assert (x[:, 0, 0] == 0).all() and len(train) == 11067 and len(val) == 2371
    if smoke:
        train, val = train[:256], val[:128]
    net.cuda()
    epochs = key["epochs"]
    opt = torch.optim.AdamW(net.parameters(), lr=key["lr"], weight_decay=key["wd"])
    scheduler = None
    if key["plan"] == "cos":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.)
    seed = int(run.rsplit("_", 1)[1])
    best, states, log = {}, {}, []
    resume = folder / "resume.pt"
    if resume.exists():
        snap = torch.load(resume, weights_only=True, map_location="cpu")
        if snap["key"] != key:
            raise ValueError("refusing to mix selection protocols")
        net.load_state_dict(snap["net"])
        opt.load_state_dict(snap["opt"])
        if scheduler is not None:
            scheduler.load_state_dict(snap["schedule"])
        best, states, log = snap["best"], snap["states"], snap["log"]
        del snap

    def scores(ix):
        out = net(x[ix])[:, 0]
        target = y[ix]
        loss = F.mse_loss(out, target) + key["gradient"]*F.mse_loss(out.diff(), target.diff())
        with torch.no_grad():
            # Validation checkpoint selection and training history only.
            density = torch.expm1(out*st["nstd"]+st["nmean"]).clamp_min(0)*st["nscale"]
            rel = ((density-n[ix]).norm(dim=1)/n[ix].norm(dim=1).clamp_min(1.e-30)).mean()
        return loss, rel

    for epoch in range(len(log)+1, epochs+1):
        start = time.perf_counter()
        net.train()
        lr = opt.param_groups[0]["lr"]
        rng = torch.Generator(device="cuda").manual_seed(seed*10000+epoch)
        order = train[torch.randperm(len(train), device="cuda", generator=rng)]
        acc = torch.zeros(2, device="cuda", dtype=torch.float64)
        for ix in order.split(key["batch"]):
            loss, rel = scores(ix)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), key["clip"], error_if_nonfinite=True)
            opt.step()
            acc += len(ix)*torch.stack((loss.detach(), rel))
        net.eval()
        with torch.no_grad():
            # Same sample weighting and summation as the main validation loss.
            totals = sum(len(i)*torch.stack(scores(i)) for i in val.split(key["batch"]))/len(val)
        total, phys = (acc/len(order)).tolist()
        validation, physical = totals.tolist()
        row = dict(epoch=epoch, train=total, train_physical=phys, validation=validation,
                   physical=physical, lr=lr, seconds=time.perf_counter()-start)
        json.dumps(row, allow_nan=False)
        for rule in RULES:
            if rule not in best or row[rule] < best[rule][rule]:
                best[rule] = row
                states[rule] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log.append(row)
        if scheduler is not None:
            scheduler.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            atomic(resume, dict(key=key, net=net.state_dict(), opt=opt.state_dict(),
                                schedule=scheduler.state_dict() if scheduler else None,
                                states=states, best=best, log=log))
            print(run, epoch, [best[s]["epoch"] for s in RULES], row, flush=True)
        atomic(folder / "progress.json", dict(run=run, latest=row, target=epochs, best=best))
    hashes = {}
    for rule in RULES:
        assert best[rule][rule] == min(row[rule] for row in log)
        atomic(folder / (rule+".pt"), states[rule])
        hashes[rule] = sha(folder / (rule+".pt"))
    # Curve controls remain independent. Only a bitwise match permits attaching
    # a reconstructed physical learning curve to an original checkpoint.
    original_match = None
    _, job = run.split("_", 1)
    if not smoke and job in ("MLP_49", "FNO_50", "FNO_1", "FNO_2") and key["plan"] != "cos":
        from nn17 import Predictor as Original
        ref = (Original if job == "MLP_49" else Base)(job)
        original_match = all(torch.equal(v, states["validation"][k]) for k, v in ref.net.state_dict().items())
    atomic(folder/"history.json", log)
    atomic(done, dict(key=key, best=best, hash=hashes, original_match=original_match, epochs=len(log)))
    for rule in RULES:
        Predictor(run, rule, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        from nn17 import Predictor as Main, JOBS as main_jobs
        for job in main_jobs:
            Main(job)
        for run in JOBS:
            for rule in RULES:
                Predictor(run, rule, True)
    for run in JOBS if args.jobs == ["all"] else args.jobs:
        fit(run, args.smoke)
    print("SUPPLEMENT_TRAINING_COMPLETE smoke=", args.smoke, flush=True)
