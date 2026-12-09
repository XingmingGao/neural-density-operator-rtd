from pathlib import Path
import argparse
import csv
import json
import shutil
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

import train_n_operator as base


DEFAULT_DATASET = str(Path(__file__).resolve().parents[3] / "data" / "training" / "density_dataset_Nd.pt")
DEFAULT_OUTDIR = str(Path(__file__).resolve().parent / "n_operator_hparam_sweep_Nd")
DEFAULT_MATLAB_OUTDIR = str(Path(__file__).resolve().parent / "n_operator_runs_Nd")


def default_configs():
    return [
        {"name": "A_lr1e-4_c32_d3_lg0p02", "lr": 1e-4, "channels": 32, "depth": 3, "lambda_grad": 0.02, "batch_size": 128},
        {"name": "B_lr5e-5_c32_d3_lg0p02", "lr": 5e-5, "channels": 32, "depth": 3, "lambda_grad": 0.02, "batch_size": 128},
        {"name": "C_lr1e-4_c48_d3_lg0p02", "lr": 1e-4, "channels": 48, "depth": 3, "lambda_grad": 0.02, "batch_size": 128},
        {"name": "D_lr5e-5_c48_d3_lg0p02", "lr": 5e-5, "channels": 48, "depth": 3, "lambda_grad": 0.02, "batch_size": 128},
        {"name": "E_lr1e-4_c64_d3_lg0p01", "lr": 1e-4, "channels": 64, "depth": 3, "lambda_grad": 0.01, "batch_size": 128},
        {"name": "F_lr5e-5_c64_d4_lg0p01", "lr": 5e-5, "channels": 64, "depth": 4, "lambda_grad": 0.01, "batch_size": 128},
        {"name": "G_lr1e-5_c64_d4_lg0p01", "lr": 1e-5, "channels": 64, "depth": 4, "lambda_grad": 0.01, "batch_size": 128},
    ]


def load_configs(path):
    if path is None:
        return default_configs()
    with open(path, "r", encoding="utf-8") as f:
        configs = json.load(f)
    if not isinstance(configs, list):
        raise ValueError("Config JSON must be a list of dictionaries.")
    return configs


def make_run_args(args, cfg):
    return SimpleNamespace(
        epochs=int(cfg.get("epochs", args.epochs)),
        lr=float(cfg.get("lr", args.lr)),
        weight_decay=float(cfg.get("weight_decay", args.weight_decay)),
        grad_clip=float(cfg.get("grad_clip", args.grad_clip)),
        lambda_grad=float(cfg.get("lambda_grad", args.lambda_grad)),
        print_every=int(cfg.get("print_every", args.print_every)),
    )


def metric_from_result(selection_metric, best, test_diag):
    val_diag = best["diag"]["val"]
    if selection_metric == "val_total":
        return float(best["loss"])
    if selection_metric == "val_rel_phys":
        return float(val_diag["rel_n_phys"])
    if selection_metric == "val_rel_norm":
        return float(val_diag["rel_n_norm"])
    if selection_metric == "val_charge_error":
        return float(val_diag["charge_error"])
    if selection_metric == "test_total":
        return float(test_diag["total"])
    if selection_metric == "test_rel_phys":
        return float(test_diag["rel_n_phys"])
    if selection_metric == "test_charge_error":
        return float(test_diag["charge_error"])
    raise ValueError(f"Unknown selection metric: {selection_metric}")


def save_checkpoint(run_dir, model, payload, stats, cfg, run_args, best, test_diag, in_channels):
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "best_n_operator_unet1d.pt"
    full_path = run_dir / "best_n_operator_full.pt"

    torch.save(model.state_dict(), model_path)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": {
                "name": "UNet1D",
                "in_channels": in_channels,
                "out_channels": 1,
                "channels": int(cfg["channels"]),
                "depth": int(cfg["depth"]),
            },
            "input_names": payload.get("input_names", None),
            "target_names": payload.get("target_names", None),
            "dataset": cfg["dataset"],
            "stats": stats,
            "best": best,
            "test": test_diag,
            "args": vars(run_args),
            "sweep_config": cfg,
        },
        full_path,
    )
    return model_path, full_path


def run_one_config(args, cfg, payload, stats, train_idx, val_idx, test_idx, device, outdir, run_index):
    cfg = dict(cfg)
    cfg.setdefault("lr", args.lr)
    cfg.setdefault("weight_decay", args.weight_decay)
    cfg.setdefault("grad_clip", args.grad_clip)
    cfg.setdefault("channels", args.channels)
    cfg.setdefault("depth", args.depth)
    cfg.setdefault("lambda_grad", args.lambda_grad)
    cfg.setdefault("batch_size", args.batch_size)
    cfg.setdefault("dataset", args.dataset)
    cfg.setdefault("seed", args.seed + run_index)
    cfg.setdefault("name", f"run_{run_index:03d}")

    base.set_seed(int(cfg["seed"]))

    train_set = base.DensityDataset(payload, train_idx)
    val_set = base.DensityDataset(payload, val_idx)
    test_set = base.DensityDataset(payload, test_idx)

    batch_size = int(cfg["batch_size"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    in_channels = int(train_set[0]["input"].shape[0])
    model = base.UNet1D(
        in_channels=in_channels,
        out_channels=1,
        base_channels=int(cfg["channels"]),
        depth=int(cfg["depth"]),
    ).to(device)

    run_dir = outdir / f"{run_index:03d}_{cfg['name']}"
    run_args = make_run_args(args, cfg)

    print("\n" + "=" * 72)
    print(f"[Sweep] run {run_index}: {cfg['name']}")
    print("config =", cfg)
    print("parameters =", sum(p.numel() for p in model.parameters()))
    print("=" * 72)

    model, best = base.train(model, train_loader, val_loader, device, stats, run_args)
    test_diag = base.evaluate(model, test_loader, device, stats, run_args.lambda_grad)
    selected_metric = metric_from_result(args.selection_metric, best, test_diag)

    model_path, full_path = save_checkpoint(
        run_dir=run_dir,
        model=model,
        payload=payload,
        stats=stats,
        cfg=cfg,
        run_args=run_args,
        best=best,
        test_diag=test_diag,
        in_channels=in_channels,
    )

    summary = {
        "run_index": run_index,
        "name": cfg["name"],
        "config": cfg,
        "best_epoch": int(best["epoch"]),
        "selection_metric": args.selection_metric,
        "selection_value": selected_metric,
        "val": best["diag"]["val"],
        "train_at_best": best["diag"]["train"],
        "test": test_diag,
        "model_path": str(model_path),
        "full_path": str(full_path),
    }

    summary_path = run_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(base.json_safe(summary), f, indent=2, ensure_ascii=False)

    print("[Sweep] saved:", full_path)
    print("[Sweep] selected metric:", args.selection_metric, "=", f"{selected_metric:.6e}")
    return summary


def write_results(outdir, results):
    json_path = outdir / "sweep_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(base.json_safe(results), f, indent=2, ensure_ascii=False)

    csv_path = outdir / "sweep_results.csv"
    fields = [
        "run_index",
        "name",
        "lr",
        "channels",
        "depth",
        "lambda_grad",
        "batch_size",
        "best_epoch",
        "selection_metric",
        "selection_value",
        "val_total",
        "val_rel_phys",
        "val_charge_error",
        "test_total",
        "test_rel_phys",
        "test_charge_error",
        "full_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            cfg = r["config"]
            writer.writerow(
                {
                    "run_index": r["run_index"],
                    "name": r["name"],
                    "lr": cfg["lr"],
                    "channels": cfg["channels"],
                    "depth": cfg["depth"],
                    "lambda_grad": cfg["lambda_grad"],
                    "batch_size": cfg["batch_size"],
                    "best_epoch": r["best_epoch"],
                    "selection_metric": r["selection_metric"],
                    "selection_value": r["selection_value"],
                    "val_total": r["val"]["total"],
                    "val_rel_phys": r["val"]["rel_n_phys"],
                    "val_charge_error": r["val"]["charge_error"],
                    "test_total": r["test"]["total"],
                    "test_rel_phys": r["test"]["rel_n_phys"],
                    "test_charge_error": r["test"]["charge_error"],
                    "full_path": r["full_path"],
                }
            )
    return json_path, csv_path


def export_overall_best(outdir, best_result, matlab_outdir=None):
    src_full = Path(best_result["full_path"])
    src_state = src_full.with_name("best_n_operator_unet1d.pt")

    dst_full = outdir / "overall_best_n_operator_full.pt"
    dst_state = outdir / "overall_best_n_operator_unet1d.pt"
    shutil.copy2(src_full, dst_full)
    shutil.copy2(src_state, dst_state)

    exported = {"overall_full": str(dst_full), "overall_state": str(dst_state)}

    if matlab_outdir is not None:
        matlab_outdir = Path(matlab_outdir)
        matlab_outdir.mkdir(parents=True, exist_ok=True)
        matlab_full = matlab_outdir / "best_n_operator_full.pt"
        matlab_state = matlab_outdir / "best_n_operator_unet1d.pt"
        shutil.copy2(src_full, matlab_full)
        shutil.copy2(src_state, matlab_state)
        exported["matlab_full"] = str(matlab_full)
        exported["matlab_state"] = str(matlab_state)

    return exported


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    parser.add_argument("--configs_json", type=str, default=None)
    parser.add_argument("--selection_metric", type=str, default="val_total",
                        choices=[
                            "val_total",
                            "val_rel_phys",
                            "val_rel_norm",
                            "val_charge_error",
                            "test_total",
                            "test_rel_phys",
                            "test_charge_error",
                        ])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--lambda_grad", type=float, default=0.02)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--max_runs", type=int, default=0)
    parser.add_argument("--export_to_matlab_dir", action="store_true")
    parser.add_argument("--matlab_outdir", type=str, default=DEFAULT_MATLAB_OUTDIR)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device =", device)
    print("dataset =", args.dataset)
    print("outdir =", outdir)
    print("selection_metric =", args.selection_metric)

    payload = base.safe_torch_load(args.dataset)
    stats = payload["stats"]
    splits = payload["splits"]
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]

    print("input_names =", payload.get("input_names", None))
    print("target_names =", payload.get("target_names", None))
    print("input shape =", tuple(payload["input"].shape), "target shape =", tuple(payload["target"].shape))
    print("train/val/test samples =", int(train_idx.numel()), int(val_idx.numel()), int(test_idx.numel()))

    configs = load_configs(args.configs_json)
    if args.max_runs > 0:
        configs = configs[:args.max_runs]
    print("num configs =", len(configs))

    all_results = []
    best_result = None
    for i, cfg in enumerate(configs, start=1):
        result = run_one_config(args, cfg, payload, stats, train_idx, val_idx, test_idx, device, outdir, i)
        all_results.append(result)
        if best_result is None or result["selection_value"] < best_result["selection_value"]:
            best_result = result
            print("[Sweep] new overall best:", best_result["name"], best_result["selection_value"])
        write_results(outdir, all_results)

    if best_result is None:
        raise RuntimeError("No runs were executed.")

    exported = export_overall_best(
        outdir=outdir,
        best_result=best_result,
        matlab_outdir=args.matlab_outdir if args.export_to_matlab_dir else None,
    )

    final_summary = {
        "selection_metric": args.selection_metric,
        "best": best_result,
        "exported": exported,
        "num_runs": len(all_results),
    }
    with (outdir / "overall_best_summary.json").open("w", encoding="utf-8") as f:
        json.dump(base.json_safe(final_summary), f, indent=2, ensure_ascii=False)

    json_path, csv_path = write_results(outdir, all_results)
    print("\n" + "=" * 72)
    print("[Sweep] DONE")
    print("best run =", best_result["name"])
    print("best value =", f"{best_result['selection_value']:.6e}", "by", args.selection_metric)
    print("results json =", json_path)
    print("results csv =", csv_path)
    print("overall best full =", exported["overall_full"])
    if "matlab_full" in exported:
        print("exported MATLAB full =", exported["matlab_full"])
    print("=" * 72)


if __name__ == "__main__":
    main()
