"""Retrain the reported MLP / FNO configurations with new seeds.

Same data split, loss, optimizer and hyperparameters as the reported models
(Table 2 of the paper).  Two checkpoints are kept per run: the epoch with the
lowest validation total loss (the paper's rule) and the epoch with the lowest
validation density RelL2 after inverse normalization.
Usage: python train_seeds.py --model fno --seed 1 --device mps
"""
import argparse, copy, json, sys, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "study" / "programs"))
import operator_training_common as C  # noqa: E402
import predictors as P  # noqa: E402

CFG = {
    "mlp": dict(model={"name": "MLPDensityNet", "model_type": "mlp", "in_channels": 3, "out_channels": 1,
                       "n_points": 136, "hidden": 512, "layers": 4, "dropout": 0.0}, lr=1e-5, epochs=1000),
    "fno": dict(model={"name": "FNODensityNet", "model_type": "fno1d", "in_channels": 3, "out_channels": 1,
                       "n_points": 136, "width": 96, "modes": 32, "blocks": 4, "dropout": 0.0}, lr=1e-5, epochs=1500),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "extensions" / "results" / "seeds"))
    a = ap.parse_args()
    cfg = CFG[a.model]
    epochs = a.epochs or cfg["epochs"]
    C.set_seed(a.seed)
    payload = C.safe_torch_load(str(ROOT / "study" / "data" / "training" / "density_dataset_Nd.pt"))
    stats = payload["stats"]
    args = argparse.Namespace(batch_size=128)
    _, _, _, train_loader, val_loader, test_loader = C.build_loaders(payload, args)
    dev = torch.device(a.device)
    model = P.build_model(cfg["model"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-6)
    best = {"val_total": [float("inf"), -1, None], "val_rel_n_phys": [float("inf"), -1, None]}
    hist = []
    t_start = time.time()
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            loss, _ = C.batch_loss(model, batch, dev, stats, 0.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = C.evaluate(model, val_loader, dev, stats, 0.01)
        hist.append({"epoch": ep, "val": v, "elapsed": time.time() - t_start})
        for key, score in (("val_total", v["total"]), ("val_rel_n_phys", v["rel_n_phys"])):
            if score < best[key][0]:
                best[key] = [score, ep, copy.deepcopy(model.state_dict())]
        if ep % 50 == 0 or ep == epochs - 1:
            print(f"{a.model} seed={a.seed} ep={ep} val_total={v['total']:.4e} rel={v['rel_n_phys']:.4e} "
                  f"t={time.time()-t_start:.0f}s", flush=True)
    out = Path(a.out) / f"{a.model}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": a.model, "seed": a.seed, "epochs": epochs, "train_time_s": time.time() - t_start}
    for key, (score, ep, state) in best.items():
        model.load_state_dict(state)
        vd = C.evaluate(model, val_loader, dev, stats, 0.01)
        td = C.evaluate(model, test_loader, dev, stats, 0.01)
        torch.save({"model_state": {k: t.cpu() for k, t in state.items()}, "model": cfg["model"],
                    "input_names": payload.get("input_names"), "stats": stats,
                    "best": {"metric": key, "epoch": ep, "score": score}, "val": vd, "test": td},
                   out / f"best_{key}.pt")
        summary[key] = {"epoch": ep, "val": vd, "test": td}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    json.dump(hist, open(out / "history.json", "w"))
    print("done", json.dumps({k: summary[k] for k in ("train_time_s",)}))


if __name__ == "__main__":
    main()
