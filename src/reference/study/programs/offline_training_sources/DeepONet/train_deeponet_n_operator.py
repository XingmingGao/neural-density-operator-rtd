from __future__ import annotations

from pathlib import Path
import argparse
import math
import sys

import torch
import torch.nn as nn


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
BRANCH_WIDTH = 512
BRANCH_LAYERS = 3
TRUNK_WIDTH = 256
TRUNK_LAYERS = 3
LATENT_DIM = 256
DROPOUT = 0.0


def make_mlp(in_dim: int, hidden: int, layers: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    dims = [int(in_dim)] + [int(hidden)] * max(int(layers), 1) + [int(out_dim)]
    modules: list[nn.Module] = []
    for i in range(len(dims) - 2):
        modules.append(nn.Linear(dims[i], dims[i + 1]))
        modules.append(nn.GELU())
        if dropout > 0.0:
            modules.append(nn.Dropout(float(dropout)))
    modules.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*modules)


class DeepONetDensityNet(nn.Module):
    """Fixed-sensor DeepONet for n(x).

    By default the branch net excludes the coordinate channel. This matches
    the usual DeepONet split:

        branch: sampled input function and device condition, e.g. U(x), Nd
        trunk: query coordinate, e.g. x/L
    """

    def __init__(
        self,
        in_channels: int,
        n_points: int,
        branch_width: int = BRANCH_WIDTH,
        branch_layers: int = BRANCH_LAYERS,
        trunk_width: int = TRUNK_WIDTH,
        trunk_layers: int = TRUNK_LAYERS,
        latent_dim: int = LATENT_DIM,
        dropout: float = DROPOUT,
        coord_channel: int = 1,
        branch_use_coord: bool = False,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_points = int(n_points)
        self.latent_dim = int(latent_dim)
        self.coord_channel = int(coord_channel)
        self.branch_use_coord = bool(branch_use_coord)
        self.branch_channels = [
            cc
            for cc in range(self.in_channels)
            if self.branch_use_coord or cc != self.coord_channel
        ]
        if not self.branch_channels:
            raise ValueError("DeepONet branch has no input channels. Check coord_channel/branch_use_coord.")
        self.branch = make_mlp(
            len(self.branch_channels) * self.n_points,
            branch_width,
            branch_layers,
            self.latent_dim,
            dropout,
        )
        self.trunk = make_mlp(1, trunk_width, trunk_layers, self.latent_dim, dropout)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_x = x[:, self.branch_channels, :]
        branch_code = self.branch(branch_x.flatten(start_dim=1))
        if self.coord_channel < x.shape[1]:
            coord = x[:, self.coord_channel : self.coord_channel + 1, :]
        else:
            coord = torch.linspace(0.0, 1.0, x.shape[-1], device=x.device, dtype=x.dtype)
            coord = coord.view(1, 1, -1).expand(x.shape[0], 1, -1)
        trunk_basis = self.trunk(coord.transpose(1, 2))
        y = torch.einsum("bl,bnl->bn", branch_code, trunk_basis) / math.sqrt(float(self.latent_dim))
        return (y + self.bias).unsqueeze(1)


def auto_outdir(dataset_path: str) -> str:
    here = Path(__file__).resolve().parent
    name = Path(dataset_path).name.lower()
    if "nd" in name:
        return str(here / "deeponet_n_operator_runs_Nd")
    return str(here / "deeponet_n_operator_runs")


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
    parser.add_argument("--branch_width", type=int, default=BRANCH_WIDTH)
    parser.add_argument("--branch_layers", type=int, default=BRANCH_LAYERS)
    parser.add_argument("--trunk_width", type=int, default=TRUNK_WIDTH)
    parser.add_argument("--trunk_layers", type=int, default=TRUNK_LAYERS)
    parser.add_argument("--latent_dim", type=int, default=LATENT_DIM)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--coord_channel", type=int, default=1)
    parser.add_argument("--branch_use_coord", action="store_true",
                        help="Include x/L in the branch input. Default excludes it and uses x/L only in trunk.")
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

    model = DeepONetDensityNet(
        in_channels=in_channels,
        n_points=n_points,
        branch_width=args.branch_width,
        branch_layers=args.branch_layers,
        trunk_width=args.trunk_width,
        trunk_layers=args.trunk_layers,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
        coord_channel=args.coord_channel,
        branch_use_coord=args.branch_use_coord,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    print("model = DeepONetDensityNet")
    print("parameters =", params)

    model, best, history = train_one(model, train_loader, val_loader, device, stats, args)
    test_diag = evaluate(model, test_loader, device, stats, args.lambda_grad)
    print("[TEST]", test_diag)

    model_meta = {
        "name": "DeepONetDensityNet",
        "model_type": "deeponet",
        "in_channels": in_channels,
        "out_channels": 1,
        "n_points": n_points,
        "branch_width": args.branch_width,
        "branch_layers": args.branch_layers,
        "trunk_width": args.trunk_width,
        "trunk_layers": args.trunk_layers,
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "coord_channel": args.coord_channel,
        "branch_use_coord": args.branch_use_coord,
        "branch_channels": model.branch_channels,
    }
    paths = save_checkpoint(args.outdir, model, payload, stats, best, test_diag, args, history, model_meta, "deeponet")
    print("[SAVE]")
    for path in paths:
        print(" -", path)


if __name__ == "__main__":
    main()
