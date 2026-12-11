from pathlib import Path
import argparse
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


SEED = 42
BATCH_SIZE = 128
EPOCHS = 2000
LR = 1e-5
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0
LAMBDA_GRAD = 0.01
HIDDEN = 512
LAYERS = 4
DROPOUT = 0.0


def auto_dataset_path():
    here = Path(__file__).resolve().parent
    candidates = [
        Path(__file__).resolve().parents[3] / "data" / "training" / "density_dataset_Nd.pt",
        here / "density_dataset_Nd.pt",
        here / "iter_history_dataset_JX1.pt",
        here / "density_dataset.pt",
        here / "iter_history_dataset.pt",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


def auto_outdir(dataset_path):
    here = Path(__file__).resolve().parent
    name = Path(dataset_path).name.lower()
    if "nd" in name:
        return str(here / "mlp_n_operator_runs_Nd")
    if "jx1" in name:
        return str(here / "mlp_n_operator_runs_JX1")
    return str(here / "mlp_n_operator_runs")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception as exc:
        print("[load] weights_only=True failed; retrying weights_only=False for this local file.")
        print("[load] original error:", repr(exc))
        return torch.load(path, map_location="cpu", weights_only=False)


def json_safe(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def as_index_tensor(x):
    if torch.is_tensor(x):
        return x.detach().cpu().to(torch.long)
    return torch.tensor(x, dtype=torch.long)


class DensityDataset(Dataset):
    def __init__(self, payload, indices):
        if "input" not in payload or "target" not in payload:
            raise KeyError("Dataset must contain normalized payload['input'] and payload['target'].")
        self.input = payload["input"]
        self.target = payload["target"]
        self.indices = as_index_tensor(indices)
        self.case_id = payload.get("case_id", None)
        self.iter_id = payload.get("iter_id", None)

    def __len__(self):
        return int(self.indices.numel())

    def __getitem__(self, i):
        idx = self.indices[i]
        item = {
            "input": self.input[idx].to(torch.float32),
            "target_n": self.target[idx, 0:1].to(torch.float32),
            "sample_idx": idx,
        }
        if self.case_id is not None:
            item["case_id"] = self.case_id[idx]
        if self.iter_id is not None:
            item["iter_id"] = self.iter_id[idx]
        return item


class MLPDensityNet(nn.Module):
    def __init__(self, in_channels, n_points, hidden=512, layers=4, dropout=0.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_points = int(n_points)
        dims = [self.in_channels * self.n_points] + [int(hidden)] * max(int(layers), 1) + [self.n_points]
        modules = []
        for i in range(len(dims) - 2):
            modules.append(nn.Linear(dims[i], dims[i + 1]))
            modules.append(nn.GELU())
            if dropout > 0.0:
                modules.append(nn.Dropout(float(dropout)))
        modules.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        y = self.net(x.flatten(start_dim=1))
        return y.unsqueeze(1)


def inverse_n_norm(n_norm, stats):
    n_trans = n_norm * float(stats["n_std"]) + float(stats["n_mean"])
    if stats.get("n_transform", "zscore") == "log1p":
        n = torch.expm1(n_trans) * float(stats["n_scale"])
        return torch.clamp(n, min=0.0)
    return n_trans


def rel_l2(pred, target, eps=1e-12):
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    num = torch.linalg.vector_norm(pred_flat - target_flat, dim=-1)
    den = torch.linalg.vector_norm(target_flat, dim=-1).clamp_min(eps)
    return (num / den).mean()


def charge_error(pred_phys, target_phys, eps=1e-30):
    pred_q = torch.sum(pred_phys, dim=-1)
    target_q = torch.sum(target_phys, dim=-1)
    return (torch.abs(pred_q - target_q) / torch.abs(target_q).clamp_min(eps)).mean()


def grad_loss_1d(pred, target):
    if pred.shape[-1] < 2:
        return pred.new_zeros(())
    return F.mse_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])


def batch_loss(model, batch, device, stats, lambda_grad):
    x = batch["input"].to(device)
    y = batch["target_n"].to(device)
    pred = model(x)

    loss_mse = F.mse_loss(pred, y)
    loss_grad = grad_loss_1d(pred, y)
    total = loss_mse + float(lambda_grad) * loss_grad

    pred_phys = inverse_n_norm(pred, stats)
    y_phys = inverse_n_norm(y, stats)
    diag = {
        "total": float(total.item()),
        "mse_n": float(loss_mse.item()),
        "grad_n": float(loss_grad.item()),
        "rel_n_norm": float(rel_l2(pred, y).item()),
        "rel_n_phys": float(rel_l2(pred_phys, y_phys).item()),
        "charge_error": float(charge_error(pred_phys, y_phys).item()),
    }
    return total, diag


@torch.no_grad()
def evaluate(model, loader, device, stats, lambda_grad):
    model.eval()
    acc = {"total": 0.0, "mse_n": 0.0, "grad_n": 0.0, "rel_n_norm": 0.0, "rel_n_phys": 0.0, "charge_error": 0.0}
    nb = 0
    for batch in loader:
        _, diag = batch_loss(model, batch, device, stats, lambda_grad)
        for k in acc:
            acc[k] += diag[k]
        nb += 1
    return {k: v / max(nb, 1) for k, v in acc.items()}


def selected_metric(diag, metric):
    if metric == "val_total":
        return float(diag["total"])
    if metric == "val_rel_n_phys":
        return float(diag["rel_n_phys"])
    if metric == "val_charge_error":
        return float(diag["charge_error"])
    raise ValueError(f"Unknown selection metric: {metric}")


def train_one(model, train_loader, val_loader, device, stats, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = {"loss": float("inf"), "epoch": -1, "state": None, "diag": None}
    history = []

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        acc = {"total": 0.0, "mse_n": 0.0, "grad_n": 0.0, "rel_n_norm": 0.0, "rel_n_phys": 0.0, "charge_error": 0.0}
        nb = 0
        for batch in train_loader:
            loss, diag = batch_loss(model, batch, device, stats, args.lambda_grad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            for k in acc:
                acc[k] += diag[k]
            nb += 1

        train_diag = {k: v / max(nb, 1) for k, v in acc.items()}
        val_diag = evaluate(model, val_loader, device, stats, args.lambda_grad)
        score = selected_metric(val_diag, args.selection_metric)
        if score < best["loss"]:
            best["loss"] = score
            best["epoch"] = epoch
            best["state"] = copy.deepcopy(model.state_dict())
            best["diag"] = {"train": train_diag, "val": val_diag}

        epoch_time = time.time() - t0
        history.append({"epoch": epoch, "time": epoch_time, "train": train_diag, "val": val_diag})

        if epoch % args.print_every == 0 or epoch == args.epochs - 1:
            mem_peak = 0.0
            if torch.cuda.is_available():
                mem_peak = torch.cuda.max_memory_allocated() / 1024**3
                torch.cuda.reset_peak_memory_stats()
            print(
                f"epoch={epoch:5d} | time={epoch_time:.2f}s | gpu_peak={mem_peak:.2f}GB | "
                f"train={train_diag['total']:.4e} rel={train_diag['rel_n_phys']:.4e} "
                f"charge={train_diag['charge_error']:.4e} || "
                f"val={val_diag['total']:.4e} rel={val_diag['rel_n_phys']:.4e} "
                f"charge={val_diag['charge_error']:.4e} | "
                f"best_{args.selection_metric}={best['loss']:.4e} @ {best['epoch']}"
            )

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, best, history


def save_checkpoint(outdir, model, payload, stats, best, test_diag, args, history, in_channels, n_points):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state_path = outdir / "best_n_operator_mlp.pt"
    full_path = outdir / "best_n_operator_full.pt"
    history_path = outdir / "history.json"
    summary_path = outdir / "summary.json"

    model_meta = {
        "name": "MLPDensityNet",
        "model_type": "mlp",
        "in_channels": int(in_channels),
        "out_channels": 1,
        "n_points": int(n_points),
        "hidden": int(args.hidden),
        "layers": int(args.layers),
        "dropout": float(args.dropout),
    }
    full = {
        "model_state": model.state_dict(),
        "model": model_meta,
        "input_names": payload.get("input_names", None),
        "target_names": payload.get("target_names", None),
        "dataset": args.dataset,
        "stats": stats,
        "best": best,
        "test": test_diag,
        "args": vars(args),
    }
    torch.save(model.state_dict(), state_path)
    torch.save(full, full_path)
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(history), f, indent=2, ensure_ascii=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe({k: v for k, v in full.items() if k != "model_state"}), f, indent=2, ensure_ascii=False)
    return state_path, full_path, history_path, summary_path


def build_loaders(payload, args):
    splits = payload["splits"]
    train_idx = as_index_tensor(splits["train_idx"])
    val_idx = as_index_tensor(splits["val_idx"])
    test_idx = as_index_tensor(splits["test_idx"])

    train_set = DensityDataset(payload, train_idx)
    val_set = DensityDataset(payload, val_idx)
    test_set = DensityDataset(payload, test_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def main():
    default_dataset = auto_dataset_path()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=default_dataset)
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--lambda_grad", type=float, default=LAMBDA_GRAD)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--selection_metric", type=str, default="val_total",
                        choices=["val_total", "val_rel_n_phys", "val_charge_error"])
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = auto_outdir(args.dataset)

    set_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = safe_torch_load(args.dataset)
    stats = payload["stats"]
    train_set, val_set, test_set, train_loader, val_loader, test_loader = build_loaders(payload, args)
    sample = train_set[0]["input"]
    in_channels, n_points = int(sample.shape[0]), int(sample.shape[1])

    print("device =", device)
    print("dataset =", args.dataset)
    print("outdir =", args.outdir)
    print("input_names =", payload.get("input_names", None))
    print("target_names =", payload.get("target_names", None))
    print("input shape =", tuple(payload["input"].shape), "target shape =", tuple(payload["target"].shape))
    print("train/val/test =", len(train_set), len(val_set), len(test_set))
    print("target = target[:, 0:1, :] == n(x); du is not trained.")

    model = MLPDensityNet(
        in_channels=in_channels,
        n_points=n_points,
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print("model = MLPDensityNet")
    print("parameters =", params)

    model, best, history = train_one(model, train_loader, val_loader, device, stats, args)
    test_diag = evaluate(model, test_loader, device, stats, args.lambda_grad)
    print("[TEST]", test_diag)

    paths = save_checkpoint(
        outdir=args.outdir,
        model=model,
        payload=payload,
        stats=stats,
        best=best,
        test_diag=test_diag,
        args=args,
        history=history,
        in_channels=in_channels,
        n_points=n_points,
    )
    print("[SAVE]")
    for path in paths:
        print(" -", path)


if __name__ == "__main__":
    main()
