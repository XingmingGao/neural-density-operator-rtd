from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import shutil
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

import train_deeponet_n_operator as base
from operator_training_common import json_safe


def default_configs() -> list[dict]:
    return [
        {
            "name": "A_lat128_bw256_tw128_lr1e-4_lg0p01",
            "latent_dim": 128,
            "branch_width": 256,
            "branch_layers": 3,
            "trunk_width": 128,
            "trunk_layers": 3,
            "lr": 1e-4,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "B_lat256_bw512_tw256_lr5e-5_lg0p01",
            "latent_dim": 256,
            "branch_width": 512,
            "branch_layers": 3,
            "trunk_width": 256,
            "trunk_layers": 3,
            "lr": 5e-5,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "C_lat256_bw512_tw256_lr1e-4_lg0p01",
            "latent_dim": 256,
            "branch_width": 512,
            "branch_layers": 3,
            "trunk_width": 256,
            "trunk_layers": 3,
            "lr": 1e-4,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "D_lat256_bw512_tw256_lr1e-4_lg0p01",
            "latent_dim": 256,
            "branch_width": 512,
            "branch_layers": 4,
            "trunk_width": 256,
            "trunk_layers": 4,
            "lr": 1e-4,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "E_lat256_bw512_tw256_lr5e-4_lg0p01",
            "latent_dim": 256,
            "branch_width": 512,
            "branch_layers": 4,
            "trunk_width": 256,
            "trunk_layers": 4,
            "lr": 5e-4,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "F_lat512_bw512_tw256_lr1e-4_lg0p01",
            "latent_dim": 512,
            "branch_width": 512,
            "branch_layers": 3,
            "trunk_width": 256,
            "trunk_layers": 3,
            "lr": 1e-4,
            "lambda_grad": 0.01,
            "dropout": 0.0,
        },
        {
            "name": "G_lat256_bw768_tw256_lr1e-4_lg0p005",
            "latent_dim": 256,
            "branch_width": 768,
            "branch_layers": 3,
            "trunk_width": 256,
            "trunk_layers": 3,
            "lr": 1e-4,
            "lambda_grad": 0.005,
            "dropout": 0.0,
        },   
    ]


def auto_sweep_outdir(dataset_path: str) -> str:
    here = Path(__file__).resolve().parent
    name = Path(dataset_path).name.lower()
    if "nd" in name:
        return str(here / "deeponet_n_operator_hparam_sweep_Nd")
    return str(here / "deeponet_n_operator_hparam_sweep")


def load_configs(path: str | None) -> list[dict]:
    if path is None:
        return default_configs()
    with open(path, "r", encoding="utf-8") as f:
        configs = json.load(f)
    if not isinstance(configs, list):
        raise ValueError("Config JSON must be a list of dictionaries.")
    return configs


def metric_value(metric: str, best: dict, test_diag: dict) -> float:
    val = best["diag"]["val"]
    if metric == "val_total":
        return float(val["total"])
    if metric == "val_rel_n_phys":
        return float(val["rel_n_phys"])
    if metric == "val_charge_error":
        return float(val["charge_error"])
    if metric == "test_rel_n_phys":
        return float(test_diag["rel_n_phys"])
    raise ValueError(f"Unknown metric: {metric}")


def run_one(args, cfg, run_index, payload, stats, train_set, val_set, test_set, device, outdir):
    cfg = dict(cfg)
    cfg.setdefault("name", f"run_{run_index:03d}")
    cfg.setdefault("seed", args.seed + run_index)
    cfg.setdefault("batch_size", args.batch_size)
    cfg.setdefault("epochs", args.epochs)
    cfg.setdefault("lr", args.lr)
    cfg.setdefault("weight_decay", args.weight_decay)
    cfg.setdefault("grad_clip", args.grad_clip)
    cfg.setdefault("lambda_grad", args.lambda_grad)
    cfg.setdefault("branch_width", args.branch_width)
    cfg.setdefault("branch_layers", args.branch_layers)
    cfg.setdefault("trunk_width", args.trunk_width)
    cfg.setdefault("trunk_layers", args.trunk_layers)
    cfg.setdefault("latent_dim", args.latent_dim)
    cfg.setdefault("dropout", args.dropout)
    cfg.setdefault("coord_channel", args.coord_channel)
    cfg.setdefault("branch_use_coord", args.branch_use_coord)
    cfg.setdefault("selection_metric", args.selection_metric)

    base.set_seed(int(cfg["seed"]))
    run_dir = Path(outdir) / f"{run_index:03d}_{cfg['name']}"
    train_loader = DataLoader(train_set, batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0)

    sample = train_set[0]["input"]
    in_channels, n_points = int(sample.shape[0]), int(sample.shape[1])
    model = base.DeepONetDensityNet(
        in_channels=in_channels,
        n_points=n_points,
        branch_width=int(cfg["branch_width"]),
        branch_layers=int(cfg["branch_layers"]),
        trunk_width=int(cfg["trunk_width"]),
        trunk_layers=int(cfg["trunk_layers"]),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
        coord_channel=int(cfg["coord_channel"]),
        branch_use_coord=bool(cfg["branch_use_coord"]),
    ).to(device)

    run_args = SimpleNamespace(
        dataset=args.dataset,
        outdir=str(run_dir),
        seed=int(cfg["seed"]),
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        grad_clip=float(cfg["grad_clip"]),
        lambda_grad=float(cfg["lambda_grad"]),
        branch_width=int(cfg["branch_width"]),
        branch_layers=int(cfg["branch_layers"]),
        trunk_width=int(cfg["trunk_width"]),
        trunk_layers=int(cfg["trunk_layers"]),
        latent_dim=int(cfg["latent_dim"]),
        dropout=float(cfg["dropout"]),
        coord_channel=int(cfg["coord_channel"]),
        branch_use_coord=bool(cfg["branch_use_coord"]),
        selection_metric=str(cfg["selection_metric"]),
        print_every=int(args.print_every),
        device=str(device),
    )

    print("\n" + "=" * 78)
    print(f"[DeepONet sweep] {run_index}: {cfg['name']}")
    print("config =", cfg)
    print("parameters =", sum(p.numel() for p in model.parameters()))
    print("=" * 78)

    model, best, history = base.train_one(model, train_loader, val_loader, device, stats, run_args)
    test_diag = base.evaluate(model, test_loader, device, stats, run_args.lambda_grad)
    model_meta = {
        "name": "DeepONetDensityNet",
        "model_type": "deeponet",
        "in_channels": in_channels,
        "out_channels": 1,
        "n_points": n_points,
        "branch_width": int(cfg["branch_width"]),
        "branch_layers": int(cfg["branch_layers"]),
        "trunk_width": int(cfg["trunk_width"]),
        "trunk_layers": int(cfg["trunk_layers"]),
        "latent_dim": int(cfg["latent_dim"]),
        "dropout": float(cfg["dropout"]),
        "coord_channel": int(cfg["coord_channel"]),
        "branch_use_coord": bool(cfg["branch_use_coord"]),
        "branch_channels": model.branch_channels,
    }
    paths = base.save_checkpoint(run_dir, model, payload, stats, best, test_diag, run_args, history, model_meta, "deeponet")

    value = metric_value(args.selection_metric, best, test_diag)
    result = {
        "run_index": run_index,
        "name": cfg["name"],
        "selection_metric": args.selection_metric,
        "selection_value": value,
        "config": cfg,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"],
        "train": best["diag"]["train"],
        "val": best["diag"]["val"],
        "test": test_diag,
        "state_path": str(paths[0]),
        "full_path": str(paths[1]),
        "history_path": str(paths[2]),
        "summary_path": str(paths[3]),
    }
    print("[DeepONet sweep result]", result["selection_value"], result["test"])
    return result


def write_results(outdir, results):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "sweep_results.json"
    csv_path = outdir / "sweep_results.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(results), f, indent=2, ensure_ascii=False)
    fields = [
        "run_index", "name", "parameters", "best_epoch", "selection_metric", "selection_value",
        "val_total", "val_rel_n_phys", "val_charge_error",
        "test_total", "test_rel_n_phys", "test_charge_error", "full_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "run_index": r["run_index"],
                "name": r["name"],
                "parameters": r["parameters"],
                "best_epoch": r["best_epoch"],
                "selection_metric": r["selection_metric"],
                "selection_value": r["selection_value"],
                "val_total": r["val"]["total"],
                "val_rel_n_phys": r["val"]["rel_n_phys"],
                "val_charge_error": r["val"]["charge_error"],
                "test_total": r["test"]["total"],
                "test_rel_n_phys": r["test"]["rel_n_phys"],
                "test_charge_error": r["test"]["charge_error"],
                "full_path": r["full_path"],
            })
    return json_path, csv_path


def copy_overall_best(outdir, best):
    outdir = Path(outdir)
    full_dst = outdir / "overall_best_n_operator_full.pt"
    state_dst = outdir / "overall_best_n_operator_deeponet.pt"
    shutil.copy2(best["full_path"], full_dst)
    shutil.copy2(best["state_path"], state_dst)
    with (outdir / "overall_best_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(best), f, indent=2, ensure_ascii=False)
    return full_dst, state_dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=base.default_stage2_dataset(__file__))
    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument("--configs_json", type=str, default=None)
    parser.add_argument("--selection_metric", type=str, default="val_total",
                        choices=["val_total", "val_rel_n_phys", "val_charge_error", "test_rel_n_phys"])
    parser.add_argument("--seed", type=int, default=base.SEED)
    parser.add_argument("--epochs", type=int, default=base.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=base.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=base.LR)
    parser.add_argument("--weight_decay", type=float, default=base.WEIGHT_DECAY)
    parser.add_argument("--grad_clip", type=float, default=base.GRAD_CLIP)
    parser.add_argument("--lambda_grad", type=float, default=base.LAMBDA_GRAD)
    parser.add_argument("--branch_width", type=int, default=base.BRANCH_WIDTH)
    parser.add_argument("--branch_layers", type=int, default=base.BRANCH_LAYERS)
    parser.add_argument("--trunk_width", type=int, default=base.TRUNK_WIDTH)
    parser.add_argument("--trunk_layers", type=int, default=base.TRUNK_LAYERS)
    parser.add_argument("--latent_dim", type=int, default=base.LATENT_DIM)
    parser.add_argument("--dropout", type=float, default=base.DROPOUT)
    parser.add_argument("--coord_channel", type=int, default=1)
    parser.add_argument("--branch_use_coord", action="store_true",
                        help="Include x/L in the branch input. Default excludes it and uses x/L only in trunk.")
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--max_runs", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = auto_sweep_outdir(args.dataset)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = base.safe_torch_load(args.dataset)
    stats = payload["stats"]
    train_set, val_set, test_set, _, _, _ = base.build_loaders(payload, args)
    configs = load_configs(args.configs_json)
    if args.max_runs > 0:
        configs = configs[:args.max_runs]

    print("device =", device)
    print("dataset =", args.dataset)
    print("outdir =", args.outdir)
    print("input_names =", payload.get("input_names", None))
    print("target_names =", payload.get("target_names", None))
    print("train/val/test =", len(train_set), len(val_set), len(test_set))
    print("target = target[:, 0:1, :] == n(x); du is not trained.")

    results = []
    best = None
    for i, cfg in enumerate(configs, start=1):
        result = run_one(args, cfg, i, payload, stats, train_set, val_set, test_set, device, args.outdir)
        results.append(result)
        if best is None or result["selection_value"] < best["selection_value"]:
            best = result
            print("[DeepONet sweep] new overall best:", best["name"], best["selection_value"])
        write_results(args.outdir, results)

    if best is None:
        raise RuntimeError("No sweep runs were executed.")
    full_dst, state_dst = copy_overall_best(args.outdir, best)
    json_path, csv_path = write_results(args.outdir, results)
    print("\n[DeepONet sweep done]")
    print("best =", best["name"], best["selection_value"], "by", args.selection_metric)
    print("overall full =", full_dst)
    print("overall state =", state_dst)
    print("results json =", json_path)
    print("results csv =", csv_path)


if __name__ == "__main__":
    main()
