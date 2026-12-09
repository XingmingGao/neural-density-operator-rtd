from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: str) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception as exc:
        print("[load] weights_only=True failed; retrying weights_only=False for this local file.")
        print("[load] original error:", repr(exc))
        return torch.load(path, map_location="cpu", weights_only=False)


def json_safe(obj: Any) -> Any:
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


def as_index_tensor(x: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.detach().cpu().to(torch.long)
    return torch.tensor(x, dtype=torch.long)


class DensityDataset(Dataset):
    def __init__(self, payload: dict[str, Any], indices: Any):
        if "input" not in payload or "target" not in payload:
            raise KeyError("Dataset must contain normalized payload['input'] and payload['target'].")
        self.input = payload["input"]
        self.target = payload["target"]
        self.indices = as_index_tensor(indices)
        self.case_id = payload.get("case_id", None)
        self.iter_id = payload.get("iter_id", None)
        self.bias = payload.get("bias", None)

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, i: int) -> dict[str, Any]:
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
        if self.bias is not None:
            item["bias"] = self.bias[idx]
        return item


def inverse_n_norm(n_norm: torch.Tensor, stats: dict[str, Any]) -> torch.Tensor:
    n_trans = n_norm * float(stats["n_std"]) + float(stats["n_mean"])
    if stats.get("n_transform", "zscore") == "log1p":
        n = torch.expm1(n_trans) * float(stats["n_scale"])
        return torch.clamp(n, min=0.0)
    return n_trans


def rel_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    num = torch.linalg.vector_norm(pred_flat - target_flat, dim=-1)
    den = torch.linalg.vector_norm(target_flat, dim=-1).clamp_min(eps)
    return (num / den).mean()


def charge_error(pred_phys: torch.Tensor, target_phys: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    pred_q = torch.sum(pred_phys, dim=-1)
    target_q = torch.sum(target_phys, dim=-1)
    return (torch.abs(pred_q - target_q) / torch.abs(target_q).clamp_min(eps)).mean()


def grad_loss_1d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-1] < 2:
        return pred.new_zeros(())
    return F.mse_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])


def batch_loss(model: torch.nn.Module, batch: dict[str, Any], device: torch.device, stats: dict[str, Any], lambda_grad: float):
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
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, stats: dict[str, Any], lambda_grad: float):
    model.eval()
    acc = {"total": 0.0, "mse_n": 0.0, "grad_n": 0.0, "rel_n_norm": 0.0, "rel_n_phys": 0.0, "charge_error": 0.0}
    nb = 0
    for batch in loader:
        _, diag = batch_loss(model, batch, device, stats, lambda_grad)
        for k in acc:
            acc[k] += diag[k]
        nb += 1
    return {k: v / max(nb, 1) for k, v in acc.items()}


def selected_metric(diag: dict[str, float], metric: str) -> float:
    if metric == "val_total":
        return float(diag["total"])
    if metric == "val_rel_n_phys":
        return float(diag["rel_n_phys"])
    if metric == "val_charge_error":
        return float(diag["charge_error"])
    raise ValueError(f"Unknown selection metric: {metric}")


def build_loaders(payload: dict[str, Any], args: Any):
    splits = payload["splits"]
    train_set = DensityDataset(payload, splits["train_idx"])
    val_set = DensityDataset(payload, splits["val_idx"])
    test_set = DensityDataset(payload, splits["test_idx"])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    return train_set, val_set, test_set, train_loader, val_loader, test_loader


def train_one(model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, stats: dict[str, Any], args: Any):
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


def save_checkpoint(outdir: str, model: torch.nn.Module, payload: dict[str, Any], stats: dict[str, Any], best: dict[str, Any], test_diag: dict[str, float], args: Any, history: list[dict[str, Any]], model_meta: dict[str, Any], model_tag: str):
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)
    state_path = outdir_path / f"best_n_operator_{model_tag}.pt"
    full_path = outdir_path / "best_n_operator_full.pt"
    history_path = outdir_path / "history.json"
    summary_path = outdir_path / "summary.json"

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
    best_summary = {k: v for k, v in best.items() if k != "state"}
    summary = {k: v for k, v in full.items() if k not in {"model_state", "best"}}
    summary["best"] = best_summary
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, indent=2, ensure_ascii=False)
    return state_path, full_path, history_path, summary_path


def default_stage2_dataset(script_file: str) -> str:
    here = Path(script_file).resolve().parent
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / "training" / "density_dataset_Nd.pt",
        here / "density_dataset_Nd.pt",
        here.parent.parent / "stage2_dx1_refined_one_run" / "density_dataset_Nd.pt",
        here.parent.parent / "stage2_dx1_refined_one_run" / "dataset_source" / "density_dataset_Nd_merged_bcxs1_dx1nm.pt",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])
