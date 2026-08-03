from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import scipy.io as sio


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
DATASET_JSON = (
    PACKAGE_ROOT / "data" / "offline_summaries" / "density_dataset_Nd.json"
)
OUT_DIR = PACKAGE_ROOT / "data" / "derived"
RAW_ROOT = (
    PACKAGE_ROOT.parent / "spatial_refinement_training_data" / "mat_runs"
)
RUN_DIRS = [
    RAW_ROOT / "dx1_train_20260616_223756" / "bcxs1_dx1nm",
    RAW_ROOT / "dx1_dense_ef_20260616_222752" / "bcxs1_dx1nm",
]


def scalar(mat: dict, key: str) -> float:
    return float(np.asarray(mat[key]).reshape(-1)[0])


def history_length(history: np.ndarray, n_points: int) -> int:
    if history.ndim != 2:
        raise ValueError(f"Expected a two-dimensional history, found {history.shape}")
    if history.shape[0] == n_points:
        return int(history.shape[1])
    if history.shape[1] == n_points:
        return int(history.shape[0])
    raise ValueError(
        f"Neither history dimension matches n_points={n_points}: {history.shape}"
    )


def locate_case(relative_case: str) -> tuple[Path, str]:
    relative_path = Path(relative_case.replace("\\", "/"))
    matches = [root / relative_path for root in RUN_DIRS if (root / relative_path).is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one MAT file for {relative_case}, found {len(matches)}"
        )
    path = matches[0]
    return path, path.parents[2].name


def quantile(values: list[int], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def main() -> None:
    metadata = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    n_points = int(metadata["n_points"])
    drop_last = bool(metadata["args"]["drop_last_step"])
    rows: list[dict[str, object]] = []

    for split, key in [
        ("train", "train_cases"),
        ("validation", "val_cases"),
        ("test", "test_cases"),
    ]:
        for relative_case in metadata[key]:
            path, source_run = locate_case(relative_case)
            mat = sio.loadmat(
                path,
                variable_names=[
                    "u_history",
                    "E_f",
                    "bias_voltage",
                    "bias_index",
                ],
            )
            original_iterations = history_length(mat["u_history"], n_points)
            kept_iterations = original_iterations - 1 if drop_last else original_iterations
            rows.append(
                {
                    "split": split,
                    "case": relative_case.replace("\\", "/"),
                    "source_run": source_run,
                    "ef_eV": scalar(mat, "E_f"),
                    "bias_index": int(round(scalar(mat, "bias_index"))),
                    "bias_voltage_V": scalar(mat, "bias_voltage"),
                    "original_iterations": original_iterations,
                    "kept_iterations": kept_iterations,
                }
            )

    expected_cases = int(metadata["num_cases"])
    expected_samples = int(metadata["num_samples"])
    if len(rows) != expected_cases:
        raise RuntimeError(f"Expected {expected_cases} cases, found {len(rows)}")
    if sum(int(row["kept_iterations"]) for row in rows) != expected_samples:
        raise RuntimeError(
            "Kept-iteration total does not match the archived dataset sample count"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    case_path = OUT_DIR / "offline_dataset_case_audit.csv"
    with case_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows: list[dict[str, object]] = []
    for split in ["train", "validation", "test", "all"]:
        group = rows if split == "all" else [row for row in rows if row["split"] == split]
        lengths = [int(row["kept_iterations"]) for row in group]
        summary_rows.append(
            {
                "split": split,
                "cases": len(group),
                "kept_states": sum(lengths),
                "ef_min_eV": min(float(row["ef_eV"]) for row in group),
                "ef_max_eV": max(float(row["ef_eV"]) for row in group),
                "bias_min_V": min(float(row["bias_voltage_V"]) for row in group),
                "bias_max_V": max(float(row["bias_voltage_V"]) for row in group),
                "trajectory_min": min(lengths),
                "trajectory_q1": quantile(lengths, 0.25),
                "trajectory_median": quantile(lengths, 0.50),
                "trajectory_q3": quantile(lengths, 0.75),
                "trajectory_max": max(lengths),
            }
        )
    summary_path = OUT_DIR / "offline_dataset_distribution_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    protocol = {
        "source_runs": [root.parents[0].name for root in RUN_DIRS],
        "spatial_points": n_points,
        "spatial_step_nm": 1.0,
        "error_tolerance": 1e-6,
        "maximum_updates": 201,
        "first_update_damping": 1.0,
        "subsequent_damping": "independent uniform draws on [0.3, 0.8)",
        "random_seed": 42,
        "initial_potential": "linear bias potential at the first bias of each Ef scan",
        "continuation": "each later bias starts from the preceding converged endpoint plus the incremental linear bias potential",
        "current_evaluation_during_generation": False,
        "case_split": "case-level seeded shuffle; 70%/15%/15%, seed 42",
        "valid_iteration_filter": {
            "required_arrays": ["u_history", "n_history", "du_history", "NX"],
            "minimum_iteration_index": 0,
            "maximum_iteration_index": None,
            "drop_last_saved_iteration": drop_last,
            "reason": "the last saved state has no subsequent update target",
        },
        "verified_cases": len(rows),
        "verified_kept_states": sum(int(row["kept_iterations"]) for row in rows),
    }
    protocol_path = OUT_DIR / "offline_dataset_generation_protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print(f"Wrote {case_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {protocol_path}")
    print(
        f"Verified {len(rows)} cases and "
        f"{sum(int(row['kept_iterations']) for row in rows)} kept states"
    )


if __name__ == "__main__":
    main()
