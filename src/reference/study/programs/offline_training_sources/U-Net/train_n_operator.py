from pathlib import Path
import argparse
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


DEFAULT_DATASET = str(Path(__file__).resolve().parents[3] / "data" / "training" / "density_dataset_Nd.pt")
DEFAULT_OUTDIR = str(Path(__file__).resolve().parent / "n_operator_runs_Nd")

SEED = 42
BATCH_SIZE = 128
EPOCHS = 1500
LR = 1e-4
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0
CHANNELS = 32
DEPTH = 3
LAMBDA_GRAD = 0.02


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception as exc:
        print("[load] weights_only=True failed; retrying weights_only=False for this local dataset.")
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


class DensityDataset(Dataset):
    def __init__(self, payload, indices):
        if "input" not in payload or "target" not in payload:
            raise KeyError("Dataset must contain normalized payload['input'] and payload['target'].")
        self.input = payload["input"]
        self.target = payload["target"]
        self.indices = indices.detach().cpu().to(torch.long)
        self.case_id = payload.get("case_id", None)
        self.iter_id = payload.get("iter_id", None)
        self.bias = payload.get("bias", None)

    def __len__(self):
        return int(self.indices.numel())

    def __getitem__(self, i):
        idx = self.indices[i]
        item = {
            "input": self.input[idx].to(torch.float32),          # [u_norm, x/L]
            "target_n": self.target[idx, 0:1].to(torch.float32), # normalized n
            "sample_idx": idx,
        }
        if self.case_id is not None:
            item["case_id"] = self.case_id[idx]
        if self.iter_id is not None:
            item["iter_id"] = self.iter_id[idx]
        if self.bias is not None:
            item["bias"] = self.bias[idx]
        return item


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_channels=32, depth=3):
        super().__init__()
        self.depth = depth

        enc = []
        skip_channels = []
        ch = in_channels
        for d in range(depth):
            out_ch = base_channels * (2 ** d)
            enc.append(ConvBlock(ch, out_ch))
            skip_channels.append(out_ch)
            ch = out_ch
        self.enc = nn.ModuleList(enc)
        self.pool = nn.AvgPool1d(2)

        self.bottleneck = ConvBlock(ch, ch * 2)
        ch = ch * 2

        up = []
        dec = []
        for d in reversed(range(depth)):
            skip_ch = skip_channels[d]
            up.append(nn.Conv1d(ch, skip_ch, kernel_size=1))
            dec.append(ConvBlock(skip_ch * 2, skip_ch))
            ch = skip_ch
        self.up = nn.ModuleList(up)
        self.dec = nn.ModuleList(dec)
        self.out = nn.Conv1d(ch, out_channels, kernel_size=1)

    def forward(self, x):
        original_len = x.shape[-1]
        pad_to = 2 ** self.depth
        pad = (pad_to - original_len % pad_to) % pad_to
        if pad:
            x = F.pad(x, (0, pad), mode="replicate")

        skips = []
        h = x
        for block in self.enc:
            h = block(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)

        for up, block, skip in zip(self.up, self.dec, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False)
            h = up(h)
            h = torch.cat([h, skip], dim=1)
            h = block(h)

        y = self.out(h)
        if pad:
            y = y[..., :original_len]
        return y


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
    dp = pred[..., 1:] - pred[..., :-1]
    dt = target[..., 1:] - target[..., :-1]
    return F.mse_loss(dp, dt)


def batch_loss(model, batch, device, stats, lambda_grad):
    x = batch["input"].to(device)
    y = batch["target_n"].to(device)
    pred = model(x)

    loss_mse = F.mse_loss(pred, y)
    loss_grad = grad_loss_1d(pred, y)
    total = loss_mse + lambda_grad * loss_grad

    pred_phys = inverse_n_norm(pred, stats)
    y_phys = inverse_n_norm(y, stats)

    return total, {
        "total": float(total.item()),
        "mse_n": float(loss_mse.item()),
        "grad_n": float(loss_grad.item()),
        "rel_n_norm": float(rel_l2(pred, y).item()),
        "rel_n_phys": float(rel_l2(pred_phys, y_phys).item()),
        "charge_error": float(charge_error(pred_phys, y_phys).item()),
    }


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


def train(model, train_loader, val_loader, device, stats, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = {"loss": float("inf"), "epoch": -1, "state": None, "diag": None}

    for epoch in range(args.epochs):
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

        if val_diag["total"] < best["loss"]:
            best["loss"] = val_diag["total"]
            best["epoch"] = epoch
            best["state"] = copy.deepcopy(model.state_dict())
            best["diag"] = {"train": train_diag, "val": val_diag}

        if epoch % args.print_every == 0:
            print(
                f"epoch={epoch:5d} | "
                f"train={train_diag['total']:.4e} mse={train_diag['mse_n']:.4e} grad={train_diag['grad_n']:.4e} "
                f"rel_norm={train_diag['rel_n_norm']:.4e} rel_phys={train_diag['rel_n_phys']:.4e} "
                f"charge={train_diag['charge_error']:.4e} || "
                f"val={val_diag['total']:.4e} mse={val_diag['mse_n']:.4e} grad={val_diag['grad_n']:.4e} "
                f"rel_norm={val_diag['rel_n_norm']:.4e} rel_phys={val_diag['rel_n_phys']:.4e} "
                f"charge={val_diag['charge_error']:.4e} | "
                f"best={best['loss']:.4e} @ {best['epoch']}"
            )

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, best


@torch.no_grad()
def save_prediction_plots(model, payload, indices, outdir, device, stats, n_cases=5):
    if n_cases <= 0:
        return []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    indices = indices.detach().cpu().to(torch.long)
    n_cases = min(n_cases, int(indices.numel()))
    chosen = indices[:n_cases]
    saved = []

    for j, idx in enumerate(chosen.tolist(), start=1):
        x_in = payload["input"][idx:idx + 1].to(torch.float32).to(device)
        pred_norm = model(x_in).cpu()
        true_norm = payload["target"][idx:idx + 1, 0:1].to(torch.float32)

        pred_n = inverse_n_norm(pred_norm, stats)[0, 0].numpy()
        true_n = inverse_n_norm(true_norm, stats)[0, 0].numpy()
        u = payload["u"][idx].detach().cpu().numpy() if "u" in payload else payload["input"][idx, 0].detach().cpu().numpy()
        x_grid = np.linspace(0.0, 1.0, pred_n.shape[0])

        rel_phys = np.linalg.norm(pred_n - true_n) / max(np.linalg.norm(true_n), 1e-30)

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        axes[0].plot(x_grid, u)
        axes[0].set_ylabel("u")
        axes[0].grid(True, linestyle=":")

        axes[1].plot(x_grid, true_n, label="n true")
        axes[1].plot(x_grid, pred_n, "--", label="n pred")
        axes[1].set_xlabel("x/L")
        axes[1].set_ylabel("n")
        axes[1].set_title(f"sample={idx}, rel_phys={rel_phys:.4e}")
        axes[1].grid(True, linestyle=":")
        axes[1].legend()

        fig.tight_layout()
        path = outdir / f"density_prediction_{j:03d}_sample_{idx}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        saved.append(str(path))

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--channels", type=int, default=CHANNELS)
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--lambda_grad", type=float, default=LAMBDA_GRAD)
    parser.add_argument("--overfit_samples", type=int, default=0)
    parser.add_argument("--num_plots", type=int, default=5)
    parser.add_argument("--print_every", type=int, default=25)
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)

    payload = safe_torch_load(args.dataset)
    if "stats" not in payload:
        raise KeyError("Dataset payload must contain stats from build_iter_history_dataset.py.")

    stats = payload["stats"]
    splits = payload["splits"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    if args.overfit_samples > 0:
        n_overfit = min(args.overfit_samples, int(train_idx.numel()))
        train_idx = train_idx[:n_overfit].clone()
        val_idx = train_idx.clone()
        test_idx = train_idx.clone()
        print(f"[overfit] using the same {n_overfit} training samples for train/val/test.")

    train_set = DensityDataset(payload, train_idx)
    val_set = DensityDataset(payload, val_idx)
    test_set = DensityDataset(payload, test_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    in_channels = int(train_set[0]["input"].shape[0])
    model = UNet1D(
        in_channels=in_channels,
        out_channels=1,
        base_channels=args.channels,
        depth=args.depth,
    ).to(device)

    print("dataset =", args.dataset)
    print("input_names =", payload.get("input_names", None))
    print("target_names =", payload.get("target_names", None))
    print("input shape =", tuple(payload["input"].shape), "target shape =", tuple(payload["target"].shape))
    print("train/val/test =", len(train_set), len(val_set), len(test_set))
    print("n_transform =", stats.get("n_transform", "zscore"))
    print("parameters =", sum(p.numel() for p in model.parameters()))

    model, best = train(model, train_loader, val_loader, device, stats, args)
    test_diag = evaluate(model, test_loader, device, stats, args.lambda_grad)
    print("[TEST]", test_diag)

    model_path = outdir / "best_n_operator_unet1d.pt"
    full_path = outdir / "best_n_operator_full.pt"
    torch.save(model.state_dict(), model_path)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": {
                "name": "UNet1D",
                "in_channels": in_channels,
                "out_channels": 1,
                "channels": args.channels,
                "depth": args.depth,
            },
            "input_names": payload.get("input_names", None),
            "target_names": payload.get("target_names", None),
            "dataset": args.dataset,
            "stats": stats,
            "best": best,
            "test": test_diag,
            "args": vars(args),
        },
        full_path,
    )
    print("Saved model:", model_path)
    print("Saved full checkpoint:", full_path)

    plot_paths = save_prediction_plots(
        model=model,
        payload=payload,
        indices=test_idx,
        outdir=outdir / "plots",
        device=device,
        stats=stats,
        n_cases=args.num_plots,
    )

    summary = {
        "dataset": args.dataset,
        "input_shape": tuple(payload["input"].shape),
        "target_shape": tuple(payload["target"].shape),
        "input_names": payload.get("input_names", None),
        "target_names": payload.get("target_names", None),
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "test_samples": len(test_set),
        "stats": stats,
        "split_cases": {
            "train_cases": splits.get("train_cases", None),
            "val_cases": splits.get("val_cases", None),
            "test_cases": splits.get("test_cases", None),
        },
        "best": {
            "loss": best["loss"],
            "epoch": best["epoch"],
            "diag": best["diag"],
        },
        "test": test_diag,
        "plots": plot_paths,
        "args": vars(args),
    }
    summary_path = outdir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, indent=2, ensure_ascii=False)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
