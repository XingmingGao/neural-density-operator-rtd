from pathlib import Path
import argparse
import json
import random
import re

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = str(SCRIPT_DIR)
DEFAULT_OUTPUT = str(SCRIPT_DIR / "density_dataset_Nd.pt")
DEFAULT_FILE_GLOB = "*.mat"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_mat(path: Path):
    try:
        import scipy.io as sio
        return sio.loadmat(str(path), squeeze_me=False, struct_as_record=False)
    except NotImplementedError:
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            for key in f.keys():
                out[key] = np.array(f[key])
        return out


def first_existing(mat, names):
    for name in names:
        if name in mat:
            return mat[name]
    return None


def get_scalar(mat, names, default=np.nan):
    arr = first_existing(mat, names)
    if arr is None:
        return float(default)
    arr = np.asarray(arr)
    if arr.size == 0:
        return float(default)
    return float(arr.reshape(-1)[0])


def as_vector(arr, name: str):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a vector after squeeze, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def history_to_iter_first(arr, name: str, n_points: int, layout: str):
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze, got shape={arr.shape}")

    if layout == "point_first":
        if arr.shape[0] != n_points:
            raise ValueError(f"{name}: expected first dimension n_points={n_points}, got {arr.shape}")
        return arr.T.astype(np.float32, copy=False)

    if layout == "iter_first":
        if arr.shape[1] != n_points:
            raise ValueError(f"{name}: expected second dimension n_points={n_points}, got {arr.shape}")
        return arr.astype(np.float32, copy=False)

    if layout != "auto":
        raise ValueError("layout must be auto, point_first, or iter_first.")

    # Your current MATLAB files look like [n_points, n_iterations], e.g. 136 x 33.
    if arr.shape[0] == n_points:
        return arr.T.astype(np.float32, copy=False)
    if arr.shape[1] == n_points:
        return arr.astype(np.float32, copy=False)

    # Fallback heuristic: iteration count is usually smaller than grid count.
    if arr.shape[0] > arr.shape[1]:
        return arr.T.astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def scan_files(input_path: str, file_glob: str):
    path = Path(input_path)
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob(file_glob), key=natural_key)
    else:
        raise FileNotFoundError(path)
    if not files:
        raise FileNotFoundError(f"No files matching {file_glob!r} found in {path}")
    return files


def natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def split_by_case(num_cases: int, train_frac: float, val_frac: float, seed: int):
    if num_cases < 3:
        raise ValueError("Need at least 3 usable .mat files/cases for case-level train/val/test split.")
    if train_frac <= 0.0 or val_frac < 0.0 or train_frac + val_frac >= 1.0:
        raise ValueError("Require 0 < train_frac and train_frac + val_frac < 1.")

    rng = np.random.default_rng(seed)
    case_perm = np.arange(num_cases)
    rng.shuffle(case_perm)

    n_train = max(1, int(round(num_cases * train_frac)))
    n_val = max(1, int(round(num_cases * val_frac)))
    n_train = min(n_train, num_cases - 2)
    n_val = min(n_val, num_cases - n_train - 1)

    train_cases = case_perm[:n_train]
    val_cases = case_perm[n_train:n_train + n_val]
    test_cases = case_perm[n_train + n_val:]
    return train_cases, val_cases, test_cases


def make_sample_indices(case_id, train_cases, val_cases, test_cases):
    train_set = set(int(x) for x in train_cases)
    val_set = set(int(x) for x in val_cases)
    test_set = set(int(x) for x in test_cases)

    train_idx, val_idx, test_idx = [], [], []
    for i, cid in enumerate(case_id.tolist()):
        cid = int(cid)
        if cid in train_set:
            train_idx.append(i)
        elif cid in val_set:
            val_idx.append(i)
        elif cid in test_set:
            test_idx.append(i)
        else:
            raise RuntimeError(f"Case id {cid} not found in any split.")

    return (
        torch.tensor(train_idx, dtype=torch.long),
        torch.tensor(val_idx, dtype=torch.long),
        torch.tensor(test_idx, dtype=torch.long),
    )


def transform_n(n, stats):
    if stats["n_transform"] == "log1p":
        return torch.log1p(torch.clamp(n, min=0.0) / stats["n_scale"])
    return n


def transform_nx(nx, stats):
    nx_floor = float(stats["nx_floor"])
    return torch.log10(torch.clamp(nx, min=nx_floor))


def compute_stats(u, n, du, nx, ef, f0, nd_heavy, train_idx, n_transform: str):
    u_train = u[train_idx]
    n_train_raw = n[train_idx]
    du_train = du[train_idx]
    nx_train_raw = nx[train_idx]
    ef_train = ef[train_idx]
    f0_train = f0[train_idx]
    nd_heavy_train = nd_heavy[train_idx]

    if n_transform == "log1p":
        if float(n_train_raw.min()) < -1e-20:
            raise ValueError("n contains negative values. Use --n_transform zscore.")
        positive = n_train_raw[n_train_raw > 0]
        n_scale = float(torch.median(positive)) if positive.numel() else 1.0
        n_scale = max(n_scale, 1e-30)
        n_trans = torch.log1p(torch.clamp(n_train_raw, min=0.0) / n_scale)
    elif n_transform == "zscore":
        n_scale = None
        n_trans = n_train_raw
    else:
        raise ValueError("n_transform must be log1p or zscore.")

    nx_positive = nx_train_raw[nx_train_raw > 0]
    nx_floor = float(torch.min(nx_positive)) * 1e-6 if nx_positive.numel() else 1e-30
    nx_floor = max(nx_floor, 1e-30)
    nx_log = torch.log10(torch.clamp(nx_train_raw, min=nx_floor))
    nd_heavy_positive = nd_heavy_train[nd_heavy_train > 0]
    nd_heavy_floor = float(torch.min(nd_heavy_positive)) * 1e-6 if nd_heavy_positive.numel() else 1e-30
    nd_heavy_floor = max(nd_heavy_floor, 1e-30)
    nd_heavy_log = torch.log10(torch.clamp(nd_heavy_train, min=nd_heavy_floor))

    stats = {
        "u_mean": float(u_train.mean()),
        "u_std": float(u_train.std().clamp_min(1e-30)),
        "du_mean": float(du_train.mean()),
        "du_std": float(du_train.std().clamp_min(1e-30)),
        "n_mean": float(n_trans.mean()),
        "n_std": float(n_trans.std().clamp_min(1e-30)),
        "n_transform": n_transform,
        "n_scale": n_scale,
        "nx_log_mean": float(nx_log.mean()),
        "nx_log_std": float(nx_log.std().clamp_min(1e-30)),
        "nx_floor": nx_floor,
        "nd_heavy_log_mean": float(nd_heavy_log.mean()),
        "nd_heavy_log_std": float(nd_heavy_log.std().clamp_min(1e-30)),
        "nd_heavy_floor": nd_heavy_floor,
        "ef_mean": float(torch.nanmean(ef_train)),
        "ef_std": float(torch.std(ef_train[~torch.isnan(ef_train)]).clamp_min(1e-30)) if torch.any(~torch.isnan(ef_train)) else 1.0,
        "f0_mean": float(torch.nanmean(f0_train)),
        "f0_std": float(torch.std(f0_train[~torch.isnan(f0_train)]).clamp_min(1e-30)) if torch.any(~torch.isnan(f0_train)) else 1.0,
    }

    if np.isnan(stats["ef_mean"]):
        stats["ef_mean"] = 0.0
        stats["ef_std"] = 1.0
    if np.isnan(stats["f0_mean"]):
        stats["f0_mean"] = 0.0
        stats["f0_std"] = 1.0
    return stats


def build_normalized_tensors(u, n, du, nx, ef, f0, nd_heavy, stats, input_mode: str):
    n_samples, n_points = u.shape
    x = torch.linspace(0.0, 1.0, n_points, dtype=torch.float32).view(1, n_points).expand(n_samples, n_points)

    u_norm = (u - stats["u_mean"]) / stats["u_std"]
    n_trans = transform_n(n, stats)
    n_norm = (n_trans - stats["n_mean"]) / stats["n_std"]
    du_norm = (du - stats["du_mean"]) / stats["du_std"]

    ef_clean = torch.nan_to_num(ef, nan=float(stats["ef_mean"]))
    f0_clean = torch.nan_to_num(f0, nan=float(stats["f0_mean"]))
    ef_norm = ((ef_clean - stats["ef_mean"]) / stats["ef_std"]).view(-1, 1).expand(n_samples, n_points)
    f0_norm = ((f0_clean - stats["f0_mean"]) / stats["f0_std"]).view(-1, 1).expand(n_samples, n_points)

    nx_log = transform_nx(nx, stats)
    nx_norm = (nx_log - stats["nx_log_mean"]) / stats["nx_log_std"]
    nd_heavy_log = torch.log10(torch.clamp(nd_heavy, min=float(stats["nd_heavy_floor"])))
    nd_heavy_norm = ((nd_heavy_log - stats["nd_heavy_log_mean"]) / stats["nd_heavy_log_std"]).view(-1, 1).expand(n_samples, n_points)

    channels = [u_norm, x]
    input_names = ["u", "x_over_L"]

    if input_mode in ("u_x_logNd", "u_x_logNd_nx", "u_x_logNd_nx_f0"):
        channels.append(nd_heavy_norm)
        input_names.append("log10_Nd_heavy")
    if input_mode in ("u_x_logNd_nx", "u_x_logNd_nx_f0"):
        channels.append(nx_norm)
        input_names.append("log10_NX")
    if input_mode == "u_x_logNd_nx_f0":
        channels.append(f0_norm)
        input_names.append("F0")
    if input_mode not in ("u_x", "u_x_logNd", "u_x_logNd_nx", "u_x_logNd_nx_f0"):
        raise ValueError("Unknown input_mode.")

    inputs = torch.stack(channels, dim=1).contiguous()
    targets = torch.stack([n_norm, du_norm], dim=1).contiguous()
    return inputs, targets, input_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Folder containing .mat files.")
    parser.add_argument("--file_glob", type=str, default=DEFAULT_FILE_GLOB)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--layout", type=str, default="auto", choices=["auto", "point_first", "iter_first"])
    parser.add_argument("--input_mode", type=str, default="u_x_logNd", choices=["u_x", "u_x_logNd", "u_x_logNd_nx", "u_x_logNd_nx_f0"])
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop_last_step", action="store_true")
    parser.add_argument("--min_iter", type=int, default=0)
    parser.add_argument("--max_iter", type=int, default=-1)
    parser.add_argument("--n_transform", type=str, default="log1p", choices=["log1p", "zscore"])
    args = parser.parse_args()

    set_seed(args.seed)
    files = scan_files(args.input, args.file_glob)

    u_parts, n_parts, du_parts, nx_parts = [], [], [], []
    ef_parts, f0_parts, nd_heavy_parts = [], [], []
    case_id_parts, iter_id_parts = [], []
    case_meta = []
    n_points_ref = None

    for path in files:
        mat = load_mat(path)
        missing = [name for name in ["u_history", "n_history", "du_history"] if name not in mat]
        if missing:
            print(f"[skip] {path.name}: missing {missing}")
            continue

        nx_arr = first_existing(mat, ["NX", "Nd", "N_D", "doping", "doping_profile"])
        if nx_arr is None:
            print(f"[skip] {path.name}: missing NX/Nd doping profile")
            continue
        nx_vec = as_vector(nx_arr, "NX")

        n_points = int(nx_vec.shape[0])
        if n_points_ref is None:
            n_points_ref = n_points
        elif n_points != n_points_ref:
            raise ValueError(f"{path.name}: n_points={n_points} differs from previous n_points={n_points_ref}. Keep one grid first.")

        u = history_to_iter_first(mat["u_history"], "u_history", n_points=n_points, layout=args.layout)
        n = history_to_iter_first(mat["n_history"], "n_history", n_points=n_points, layout=args.layout)
        du = history_to_iter_first(mat["du_history"], "du_history", n_points=n_points, layout=args.layout)

        if u.shape != n.shape or u.shape != du.shape:
            raise ValueError(f"{path.name}: shape mismatch u={u.shape}, n={n.shape}, du={du.shape}")

        K = u.shape[0]
        keep_start = max(0, args.min_iter)
        keep_end = K - 1 if args.drop_last_step else K
        if args.max_iter >= 0:
            keep_end = min(keep_end, args.max_iter + 1)
        if keep_start >= keep_end:
            print(f"[skip] {path.name}: no iterations left after filtering")
            continue

        sl = slice(keep_start, keep_end)
        u = u[sl]
        n = n[sl]
        du = du[sl]
        kept_iters = np.arange(K, dtype=np.int64)[sl]

        ef_value = get_scalar(mat, ["E_f", "Ef", "EF", "E_F"])
        f0_value = get_scalar(mat, ["F0", "f0", "eta", "F_0"])
        nd_heavy_value = float(nx_vec[0])

        n_keep = u.shape[0]
        u_parts.append(torch.from_numpy(u))
        n_parts.append(torch.from_numpy(n))
        du_parts.append(torch.from_numpy(du))
        nx_parts.append(torch.from_numpy(np.repeat(nx_vec[None, :], n_keep, axis=0)))
        ef_parts.append(torch.full((n_keep,), ef_value, dtype=torch.float32))
        f0_parts.append(torch.full((n_keep,), f0_value, dtype=torch.float32))
        nd_heavy_parts.append(torch.full((n_keep,), nd_heavy_value, dtype=torch.float32))
        case_id_parts.append(torch.full((n_keep,), len(case_meta), dtype=torch.long))
        iter_id_parts.append(torch.from_numpy(kept_iters).to(torch.long))

        case_meta.append(
            {
                "case_id": len(case_meta),
                "file": str(path),
                "name": path.stem,
                "num_original_iter": int(K),
                "num_kept_iter": int(n_keep),
                "n_points": int(n_points),
                "E_f": float(ef_value),
                "F0": float(f0_value),
                "Nd_heavy": float(nd_heavy_value),
                "NX_min": float(np.min(nx_vec)),
                "NX_max": float(np.max(nx_vec)),
            }
        )
        print(
            f"[load] case={len(case_meta)-1:03d} {path.name}: "
            f"kept={u.shape}, E_f={ef_value}, F0={f0_value}, Nd_heavy=NX(1)={nd_heavy_value:.3e}, "
            f"NX=[{np.min(nx_vec):.3e},{np.max(nx_vec):.3e}]"
        )

    if not u_parts:
        raise RuntimeError("No usable .mat histories were loaded.")

    u = torch.cat(u_parts, dim=0).to(torch.float32).contiguous()
    n = torch.cat(n_parts, dim=0).to(torch.float32).contiguous()
    du = torch.cat(du_parts, dim=0).to(torch.float32).contiguous()
    nx = torch.cat(nx_parts, dim=0).to(torch.float32).contiguous()
    ef = torch.cat(ef_parts, dim=0).to(torch.float32).contiguous()
    f0 = torch.cat(f0_parts, dim=0).to(torch.float32).contiguous()
    nd_heavy = torch.cat(nd_heavy_parts, dim=0).to(torch.float32).contiguous()
    case_id = torch.cat(case_id_parts, dim=0)
    iter_id = torch.cat(iter_id_parts, dim=0)

    train_cases, val_cases, test_cases = split_by_case(len(case_meta), args.train_frac, args.val_frac, args.seed)
    train_idx, val_idx, test_idx = make_sample_indices(case_id, train_cases, val_cases, test_cases)
    stats = compute_stats(u, n, du, nx, ef, f0, nd_heavy, train_idx, args.n_transform)
    inputs, targets, input_names = build_normalized_tensors(u, n, du, nx, ef, f0, nd_heavy, stats, args.input_mode)

    payload = {
        "u": u,
        "n": n,
        "du": du,
        "NX": nx,
        "Nd_heavy": nd_heavy,
        "E_f": ef,
        "F0": f0,
        "case_id": case_id,
        "iter_id": iter_id,
        "input": inputs,
        "target": targets,
        "input_names": input_names,
        "target_names": ["n", "du"],
        "splits": {
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "train_cases": torch.tensor(train_cases, dtype=torch.long),
            "val_cases": torch.tensor(val_cases, dtype=torch.long),
            "test_cases": torch.tensor(test_cases, dtype=torch.long),
        },
        "stats": stats,
        "case_meta": case_meta,
        "n_points": int(u.shape[1]),
        "args": vars(args),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)

    summary = {
        "output": str(output_path),
        "num_cases": len(case_meta),
        "num_samples": int(u.shape[0]),
        "n_points": int(u.shape[1]),
        "input_shape": list(inputs.shape),
        "target_shape": list(targets.shape),
        "input_names": input_names,
        "target_names": ["n", "du"],
        "train_samples": int(train_idx.numel()),
        "val_samples": int(val_idx.numel()),
        "test_samples": int(test_idx.numel()),
        "train_cases": [case_meta[int(i)]["name"] for i in train_cases],
        "val_cases": [case_meta[int(i)]["name"] for i in val_cases],
        "test_cases": [case_meta[int(i)]["name"] for i in test_cases],
        "stats": stats,
        "args": vars(args),
    }

    meta_path = output_path.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nSaved dataset:", output_path)
    print("Saved summary:", meta_path)
    print("input names:", input_names)
    print("input shape:", tuple(inputs.shape), "target shape:", tuple(targets.shape))
    print("train/val/test samples:", train_idx.numel(), val_idx.numel(), test_idx.numel())


if __name__ == "__main__":
    main()
