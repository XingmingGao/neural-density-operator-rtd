"""Closed-loop data aggregation (DAgger-type) for the density surrogates.

Motivation: at the surrogate's own fixed point the density error is 4-19x the
offline test error (self-induced distribution shift).  Here the surrogate is run
in closed loop on the *training* Fermi levels (the 29 grid values; the benchmark
Fermi levels are off-grid and untouched), states visited by the surrogate
iteration (log-spaced iterates and the final iterate) are labelled with the TMM
density, added to the training set, and the model is fine-tuned from the
reported checkpoint with the reported loss and optimizer.

Usage:
  python dagger.py collect --model mlp --round 1 [--ckpt path]
  python dagger.py finetune --model mlp --round 1 --epochs 300 [--device cpu]
"""
import argparse, copy, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "study" / "programs"))
import solver as S  # noqa: E402

UB = np.round(np.arange(0, 0.351, 0.01), 2)
OUT = ROOT / "extensions" / "results" / "dagger"
DATA = ROOT / "study" / "data" / "training" / "density_dataset_Nd.pt"


def train_efs():
    import torch
    p = torch.load(str(DATA), map_location="cpu", weights_only=False)
    return sorted(set(round(p["case_meta"][i]["E_f"], 6) for i in p["splits"]["train_cases"]))


def pick(L):
    idx = sorted(set([1, 2, 4, 8, 16, 64, 256, 1024]) & set(range(1, L)) | {L - 1})
    return idx


def collect_ef(args):
    ckpt, Ef, max_updates = args
    import torch
    torch.set_num_threads(1)
    import predictors as P
    sur = P.Surrogate(ckpt)
    dev = S.Device()
    F0 = S.contact_density(dev, Ef)
    NX = dev.doping(F0)
    u = np.zeros(dev.J + 1)
    U, N, meta = [], [], []
    for i, ub in enumerate(UB):
        V_L = -ub * S.Q
        if i > 0:
            u = u + dev.bias_increment()
        r = S.gummel(dev, u.copy(), V_L, Ef, NX, max_updates=max_updates, keep_history=True,
                     density_fn=lambda v: sur(v, F0))
        hist = [h for h in r.u_history if np.all(np.isfinite(h)) and np.max(np.abs(h)) < 10]
        for j in pick(len(hist)):
            U.append(hist[j]); N.append(S.density(dev, hist[j], V_L, Ef))
            meta.append((Ef, ub, j, r.converged))
        u = hist[-1] if hist else u
    return np.array(U), np.array(N), np.full(len(U), F0), meta


def collect(a):
    import predictors as P
    ckpt = a.ckpt or (P.STUDY / "data" / "models" / {"mlp": "MLP", "fno": "FNO"}[a.model]
                      / "overall_best_n_operator_full.pt")
    efs = train_efs()
    t = time.time()
    with Pool(a.procs) as p:
        res = p.map(collect_ef, [(str(ckpt), Ef, a.max_updates) for Ef in efs], chunksize=1)
    U = np.concatenate([r[0] for r in res]); N = np.concatenate([r[1] for r in res])
    F0 = np.concatenate([r[2] for r in res]); meta = [m for r in res for m in r[3]]
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(U=U, N=N, F0=F0, meta=meta, ckpt=str(ckpt)),
                open(OUT / f"{a.model}_r{a.round}_data.pkl", "wb"))
    print("collected", len(U), "states from", len(efs), "Fermi levels",
          "converged frac", np.mean([m[3] for m in meta]), f"{time.time()-t:.0f}s")


def finetune(a):
    import torch
    import operator_training_common as C
    import predictors as P
    C.set_seed(a.seed)
    payload = C.safe_torch_load(str(DATA))
    stats = payload["stats"]
    base = a.ckpt or (P.STUDY / "data" / "models" / {"mlp": "MLP", "fno": "FNO"}[a.model]
                      / "overall_best_n_operator_full.pt")
    sur = P.Surrogate(base)
    # check our channel/target construction against the stored dataset
    i0 = int(payload["splits"]["train_idx"][0])
    x0 = sur.channels(payload["u"][i0].double().numpy(), float(payload["Nd_heavy"][i0]))[0]
    assert np.allclose(x0, payload["input"][i0].numpy(), atol=1e-5), "input channel mismatch"

    def target(n):
        return (np.log1p(np.maximum(n, 0) / stats["n_scale"]) - stats["n_mean"]) / stats["n_std"]
    assert np.allclose(target(payload["n"][i0].double().numpy()), payload["target"][i0, 0].numpy(), atol=1e-4)

    Xs, Ys = [], []
    for r in range(1, a.round + 1):
        d = pickle.load(open(OUT / f"{a.model}_r{r}_data.pkl", "rb"))
        # drop divergent iterates (|U| far outside the training range, nonfinite TMM labels)
        keep = np.isfinite(d["N"]).all(1) & (np.abs(d["U"]).max(1) < 1.0)
        if a.conv_only:  # only states from surrogate runs that reached their own fixed point
            keep &= np.array([m[3] for m in d["meta"]], bool)
        d = {k: d[k][keep] for k in ("U", "N", "F0")}
        Xs.append(np.concatenate([sur.channels(u[None], f) for u, f in zip(d["U"], d["F0"])]))
        Ys.append(target(d["N"])[:, None, :])
    if Xs:
        Xn = torch.as_tensor(np.concatenate(Xs), dtype=torch.float32)
        Yn = torch.as_tensor(np.concatenate(Ys), dtype=torch.float32)
    else:  # round 0 = control: same fine-tuning budget, original data only
        Xn = torch.zeros((0,) + tuple(payload["input"].shape[1:]))
        Yn = torch.zeros((0, 1, payload["target"].shape[-1]))
    tr = payload["splits"]["train_idx"]
    Xo = payload["input"][tr]; Yo = payload["target"][tr][:, :1]
    X = torch.cat([Xo, Xn]); Y = torch.cat([Yo, Yn])
    print("train size", len(Xo), "+ aggregated", len(Xn))
    args = argparse.Namespace(batch_size=128)
    _, _, _, _, val_loader, test_loader = C.build_loaders(payload, args)
    dev = torch.device(a.device)
    model = sur.model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    best = [float("inf"), -1, None]
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 128):
            b = perm[k:k + 128]
            loss, _ = C.batch_loss(model, {"input": X[b], "target_n": Y[b]}, dev, stats, 0.01)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = C.evaluate(model, val_loader, dev, stats, 0.01)
        if v["total"] < best[0]:
            best = [v["total"], ep, copy.deepcopy(model.state_dict())]
        if ep % 25 == 0 or ep == a.epochs - 1:
            print(f"ep={ep} val_total={v['total']:.4e} rel={v['rel_n_phys']:.4e} t={time.time()-t0:.0f}s", flush=True)
    last = OUT / f"{a.model}_r{a.round}{'c' if a.conv_only else ''}_last.pt"
    torch.save({"model_state": {k: t.detach().cpu() for k, t in model.state_dict().items()}, "model": sur.cfg,
                "input_names": sur.input_names, "stats": stats, "best": {"metric": "last", "epoch": a.epochs - 1}}, last)
    model.load_state_dict(best[2])
    td = C.evaluate(model, test_loader, dev, stats, 0.01)
    out = OUT / f"{a.model}_r{a.round}{'c' if a.conv_only else ''}.pt"
    torch.save({"model_state": {k: t.cpu() for k, t in best[2].items()}, "model": sur.cfg,
                "input_names": sur.input_names, "stats": stats,
                "best": {"metric": "val_total", "epoch": best[1], "score": best[0]}, "test": td}, out)
    print("saved", out, "best epoch", best[1], "test", json.dumps(td))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "finetune"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--max_updates", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conv_only", action="store_true")
    a = ap.parse_args()
    collect(a) if a.stage == "collect" else finetune(a)
