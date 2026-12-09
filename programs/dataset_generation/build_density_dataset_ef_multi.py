from pathlib import Path
import argparse
import json
import random
import re

import torch

from build_density_dataset_ef import (
    as_vector,
    build_normalized_tensors,
    compute_stats,
    first_existing,
    get_scalar,
    history_to_iter_first,
    load_mat,
    make_sample_indices,
    scan_files,
    set_seed,
    split_by_case,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = str(SCRIPT_DIR / "density_dataset_Nd_merged.pt")
DEFAULT_FILE_GLOB = "**/NT1_Ef*_outputuv*.mat"


def natural_path_key(path: Path):
    text = str(path)
    parts = re.split(r"(\d+)", text)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def scan_multi_inputs(input_paths, file_glob: str):
    files = []
    seen = set()
    for input_path in input_paths:
        root = Path(input_path)
        root_files = scan_files(str(root), file_glob)
        for path in root_files:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            files.append(path)
    files = sorted(files, key=natural_path_key)
    if not files:
        raise FileNotFoundError("No usable .mat files found across input folders.")
    return files


def infer_source_root(path: Path, input_roots):
    resolved_path = path.resolve()
    best_root = None
    for root in input_roots:
        root_path = Path(root).resolve()
        try:
            resolved_path.relative_to(root_path)
            if best_root is None or len(str(root_path)) > len(str(best_root)):
                best_root = root_path
        except ValueError:
            continue
    return best_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, nargs="+", required=True, help="One or more folders containing generated .mat histories.")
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
    files = scan_multi_inputs(args.input, args.file_glob)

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
            raise ValueError(
                f"{path.name}: n_points={n_points} differs from previous "
                f"n_points={n_points_ref}. Merge one spatial grid at a time."
            )

        u = history_to_iter_first(mat["u_history"], "u_history", n_points=n_points, layout=args.layout)
        n = history_to_iter_first(mat["n_history"], "n_history", n_points=n_points, layout=args.layout)
        du = history_to_iter_first(mat["du_history"], "du_history", n_points=n_points, layout=args.layout)

        if u.shape != n.shape or u.shape != du.shape:
            raise ValueError(f"{path.name}: shape mismatch u={u.shape}, n={n.shape}, du={du.shape}")

        k_total = u.shape[0]
        keep_start = max(0, args.min_iter)
        keep_end = k_total - 1 if args.drop_last_step else k_total
        if args.max_iter >= 0:
            keep_end = min(keep_end, args.max_iter + 1)
        if keep_start >= keep_end:
            print(f"[skip] {path.name}: no iterations left after filtering")
            continue

        sl = slice(keep_start, keep_end)
        u = u[sl]
        n = n[sl]
        du = du[sl]
        kept_iters = torch.arange(k_total, dtype=torch.long)[sl]

        ef_value = get_scalar(mat, ["E_f", "Ef", "EF", "E_F"])
        f0_value = get_scalar(mat, ["F0", "f0", "eta", "F_0"])
        nd_heavy_value = float(nx_vec[0])

        n_keep = u.shape[0]
        u_parts.append(torch.from_numpy(u))
        n_parts.append(torch.from_numpy(n))
        du_parts.append(torch.from_numpy(du))
        nx_parts.append(torch.from_numpy(nx_vec).view(1, -1).repeat(n_keep, 1))
        ef_parts.append(torch.full((n_keep,), ef_value, dtype=torch.float32))
        f0_parts.append(torch.full((n_keep,), f0_value, dtype=torch.float32))
        nd_heavy_parts.append(torch.full((n_keep,), nd_heavy_value, dtype=torch.float32))
        case_id_parts.append(torch.full((n_keep,), len(case_meta), dtype=torch.long))
        iter_id_parts.append(kept_iters)

        source_root = infer_source_root(path, args.input)
        if source_root is not None:
            relative_file = str(path.resolve().relative_to(source_root))
            source_root_text = str(source_root)
        else:
            relative_file = path.name
            source_root_text = ""

        case_meta.append(
            {
                "case_id": len(case_meta),
                "file": str(path),
                "source_root": source_root_text,
                "relative_file": relative_file,
                "name": path.stem,
                "num_original_iter": int(k_total),
                "num_kept_iter": int(n_keep),
                "n_points": int(n_points),
                "E_f": float(ef_value),
                "F0": float(f0_value),
                "Nd_heavy": float(nd_heavy_value),
                "NX_min": float(torch.min(torch.from_numpy(nx_vec))),
                "NX_max": float(torch.max(torch.from_numpy(nx_vec))),
            }
        )
        print(
            f"[load] case={len(case_meta)-1:04d} {relative_file}: "
            f"kept={u.shape}, E_f={ef_value}, F0={f0_value}, Nd_heavy=NX(1)={nd_heavy_value:.3e}"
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
        "merged_input_roots": [str(Path(p).resolve()) for p in args.input],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)

    summary = {
        "output": str(output_path),
        "input_roots": [str(Path(p).resolve()) for p in args.input],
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
        "train_cases": [case_meta[int(i)]["relative_file"] for i in train_cases],
        "val_cases": [case_meta[int(i)]["relative_file"] for i in val_cases],
        "test_cases": [case_meta[int(i)]["relative_file"] for i in test_cases],
        "stats": stats,
        "args": vars(args),
    }

    meta_path = output_path.with_suffix(".json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nSaved merged dataset:", output_path)
    print("Saved summary:", meta_path)
    print("input roots:", len(args.input))
    print("input names:", input_names)
    print("input shape:", tuple(inputs.shape), "target shape:", tuple(targets.shape))
    print("train/val/test samples:", train_idx.numel(), val_idx.numel(), test_idx.numel())


if __name__ == "__main__":
    main()
