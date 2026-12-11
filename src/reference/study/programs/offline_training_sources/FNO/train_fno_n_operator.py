from __future__ import annotations

from pathlib import Path
import argparse
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


NEW_ROOT = Path(__file__).resolve().parents[2]
if str(NEW_ROOT) not in sys.path:
    sys.path.insert(0, str(NEW_ROOT))

from operator_training_common import (  # noqa: E402
    build_loaders,
    default_stage2_dataset,
    evaluate,
    safe_torch_load,
    save_checkpoint,
    set_seed,
    train_one,
)


SEED = 42
BATCH_SIZE = 128
EPOCHS = 1500
LR = 5e-5
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0
LAMBDA_GRAD = 0.01
WIDTH = 64
MODES = 32
BLOCKS = 4
DROPOUT = 0.0


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / max(1, self.in_channels * self.out_channels)
        weight = scale * torch.randn(self.in_channels, self.out_channels, self.modes, dtype=torch.cfloat)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, n_points = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        n_freq = x_ft.shape[-1]
        modes = min(self.modes, n_freq)
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            n_freq,
            device=x.device,
            dtype=torch.cfloat,
        )
        out_ft[:, :, :modes] = torch.einsum("bim,iom->bom", x_ft[:, :, :modes], self.weight[:, :, :modes])
        return torch.fft.irfft(out_ft, n=n_points, dim=-1)


class FNOBlock1d(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float = 0.0):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(min(8, width), width)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        y = F.gelu(y)
        return self.dropout(y)


class FNODensityNet(nn.Module):
    """1D Fourier Neural Operator for n(x) on the current dx=1 grid."""

    def __init__(
        self,
        in_channels: int,
        n_points: int,
        width: int = WIDTH,
        modes: int = MODES,
        blocks: int = BLOCKS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_points = int(n_points)
        self.width = int(width)
        self.modes = int(modes)
        self.blocks = int(blocks)
        self.lift = nn.Conv1d(self.in_channels, self.width, kernel_size=1)
        self.fno_blocks = nn.ModuleList([FNOBlock1d(self.width, self.modes, dropout) for _ in range(self.blocks)])
        self.proj = nn.Sequential(
            nn.Conv1d(self.width, self.width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(self.width, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for block in self.fno_blocks:
            h = h + block(h)
        return self.proj(h)


def auto_outdir(dataset_path: str) -> str:
    here = Path(__file__).resolve().parent
    name = Path(dataset_path).name.lower()
    if "nd" in name:
        return str(here / "fno_n_operator_runs_Nd")
    return str(here / "fno_n_operator_runs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=default_stage2_dataset(__file__))
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--lambda_grad", type=float, default=LAMBDA_GRAD)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--modes", type=int, default=MODES)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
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

    model = FNODensityNet(
        in_channels=in_channels,
        n_points=n_points,
        width=args.width,
        modes=args.modes,
        blocks=args.blocks,
        dropout=args.dropout,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print("model = FNODensityNet")
    print("parameters =", params)

    model, best, history = train_one(model, train_loader, val_loader, device, stats, args)
    test_diag = evaluate(model, test_loader, device, stats, args.lambda_grad)
    print("[TEST]", test_diag)

    model_meta = {
        "name": "FNODensityNet",
        "model_type": "fno1d",
        "in_channels": in_channels,
        "out_channels": 1,
        "n_points": n_points,
        "width": args.width,
        "modes": args.modes,
        "blocks": args.blocks,
        "dropout": args.dropout,
    }
    paths = save_checkpoint(args.outdir, model, payload, stats, best, test_diag, args, history, model_meta, "fno1d")
    print("[SAVE]")
    for path in paths:
        print(" -", path)


if __name__ == "__main__":
    main()
