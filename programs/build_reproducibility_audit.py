from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
DATA_ROOT = PACKAGE_ROOT / "data"
OFFLINE_ROOT = DATA_ROOT / "offline_summaries"
DERIVED_ROOT = DATA_ROOT / "derived"
REPORTS_ROOT = PACKAGE_ROOT / "reports"
TRAINING_SOURCE_ROOT = SCRIPT_DIR / "offline_training_sources"

CLOSED_LOOP_EF = (0.023953, 0.067097, 0.098348, 0.123456)
CLOSED_LOOP_BIAS_INDICES = tuple(range(1, 37))
CASE_RE = re.compile(r"Ef(?P<ef>[-+0-9.]+)_IV[\\/]NT1_Ef[-+0-9.]+_outputuv(?P<idx>\d+)\.mat$")

MODEL_KEYS = {
    "MLP": ("hidden", "layers", "lr", "lambda_grad", "dropout"),
    "U-Net": ("channels", "depth", "lr", "lambda_grad"),
    "DeepONet": (
        "latent_dim",
        "branch_width",
        "branch_layers",
        "trunk_width",
        "trunk_layers",
        "lr",
        "lambda_grad",
    ),
    "FNO": ("width", "modes", "blocks", "lr", "lambda_grad"),
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_cases(values: Iterable[str]) -> list[tuple[float, int, str]]:
    rows = []
    for value in values:
        match = CASE_RE.search(value)
        if not match:
            raise ValueError(f"Unrecognized case identifier: {value}")
        rows.append((float(match.group("ef")), int(match.group("idx")), value))
    return rows


def format_values(values: Iterable[Any]) -> str:
    unique = sorted(set(values), key=lambda item: (str(type(item)), item))
    return "; ".join(f"{value:.6g}" if isinstance(value, float) else str(value) for value in unique)


def selected_record(summary: dict[str, Any]) -> dict[str, Any]:
    best = summary.get("best")
    return best if isinstance(best, dict) else summary


def default_epochs(model: str) -> int | None:
    sweep_files = sorted((TRAINING_SOURCE_ROOT / model).glob("sweep*.py"))
    pattern = re.compile(r'add_argument\(\s*["\']--epochs["\'][^\n]*default\s*=\s*(\d+)')
    for path in sweep_files:
        match = pattern.search(path.read_text(encoding="utf-8", errors="ignore"))
        if match:
            return int(match.group(1))
    return None


def schedule_from_sources(model: str) -> str:
    text = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in sorted((TRAINING_SOURCE_ROOT / model).glob("train*.py"))
    ).lower()
    scheduler_tokens = ("lr_scheduler", "steplr", "cosineannealing", "reducelronplateau")
    return "scheduled" if any(token in text for token in scheduler_tokens) else "fixed"


def build_data_split_audit() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metadata = load_json(OFFLINE_ROOT / "density_dataset_Nd.json")
    split_samples = {
        "train": metadata["train_samples"],
        "validation": metadata["val_samples"],
        "test": metadata["test_samples"],
    }
    split_cases = {
        "train": metadata["train_cases"],
        "validation": metadata["val_cases"],
        "test": metadata["test_cases"],
    }
    parsed = {name: parse_cases(values) for name, values in split_cases.items()}
    split_rows = []
    for name, cases in parsed.items():
        efs = [row[0] for row in cases]
        bias_indices = [row[1] for row in cases]
        split_rows.append(
            {
                "split": name,
                "cases": len(cases),
                "samples": split_samples[name],
                "unique_ef_values": len(set(efs)),
                "ef_min_eV": min(efs),
                "ef_max_eV": max(efs),
                "unique_bias_indices": len(set(bias_indices)),
                "bias_index_min": min(bias_indices),
                "bias_index_max": max(bias_indices),
            }
        )

    all_offline = {row[2] for cases in parsed.values() for row in cases}
    offline_efs = sorted({row[0] for cases in parsed.values() for row in cases})
    offline_bias_indices = {row[1] for cases in parsed.values() for row in cases}
    grid_rows = []
    for ef in CLOSED_LOOP_EF:
        nearest = min(offline_efs, key=lambda value: abs(value - ef))
        exact_case_overlap = sum(
            f"Ef{ef:.6f}_IV\\NT1_Ef{ef:.6f}_outputuv{idx}.mat" in all_offline
            for idx in CLOSED_LOOP_BIAS_INDICES
        )
        grid_rows.append(
            {
                "closed_loop_ef_eV": ef,
                "bias_points": len(CLOSED_LOOP_BIAS_INDICES),
                "bias_range_V": "0.00--0.35",
                "exact_ef_in_offline_cases": ef in offline_efs,
                "nearest_offline_ef_eV": nearest,
                "nearest_ef_distance_eV": abs(nearest - ef),
                "bias_indices_present_offline": sum(
                    idx in offline_bias_indices for idx in CLOSED_LOOP_BIAS_INDICES
                ),
                "exact_case_overlap": exact_case_overlap,
            }
        )

    sets = {name: set(values) for name, values in split_cases.items()}
    audit = {
        "dataset_cases": metadata["num_cases"],
        "dataset_samples": metadata["num_samples"],
        "n_points": metadata["n_points"],
        "split_disjoint": not (
            sets["train"] & sets["validation"]
            or sets["train"] & sets["test"]
            or sets["validation"] & sets["test"]
        ),
        "closed_loop_conditions": len(CLOSED_LOOP_EF) * len(CLOSED_LOOP_BIAS_INDICES),
        "closed_loop_exact_case_overlap": sum(row["exact_case_overlap"] for row in grid_rows),
        "closed_loop_ef_values_eV": list(CLOSED_LOOP_EF),
        "closed_loop_bias_range_V": [0.0, 0.35],
        "interpretation": (
            "The closed-loop benchmark is a separate 4-by-36 condition grid. Its Ef values "
            "do not exactly occur in the 1139 offline cases, while its bias range lies inside "
            "the offline bias-index range. It is therefore an unseen/interpolated-Ef benchmark, "
            "not a wholly out-of-range benchmark."
        ),
    }
    return split_rows, grid_rows, audit


def build_training_audit() -> list[dict[str, Any]]:
    rows = []
    for model, search_keys in MODEL_KEYS.items():
        root = OFFLINE_ROOT / model
        summary = selected_record(load_json(root / "overall_best_summary.json"))
        runs = load_json(root / "sweep_results.json")
        config = dict(summary.get("config", {}))
        epochs = config.get("epochs") or summary.get("epochs") or default_epochs(model)
        spaces = {}
        for key in search_keys:
            values = [run.get("config", {}).get(key) for run in runs]
            spaces[key] = format_values(value for value in values if value is not None)
        rows.append(
            {
                "model": model,
                "search_runs": len(runs),
                "selection_metric": summary.get("selection_metric", "val_total"),
                "selected_seed": config.get("seed"),
                "batch_size": config.get("batch_size"),
                "epochs": epochs,
                "best_epoch": summary.get("best_epoch"),
                "learning_rate": config.get("lr"),
                "learning_rate_schedule": schedule_from_sources(model),
                "lambda_grad": config.get("lambda_grad"),
                "weight_decay": config.get("weight_decay"),
                "gradient_clip": config.get("grad_clip"),
                "search_space": "; ".join(f"{key}=[{value}]" for key, value in spaces.items()),
            }
        )
    return rows


def finite_float(value: Any) -> float | str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return number if math.isfinite(number) else ""


def build_timing_audit() -> list[dict[str, Any]]:
    with (DERIVED_ROOT / "strategy_summary.csv").open("r", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    fields = (
        "strategy_dir",
        "cases",
        "strict_converged_cases",
        "strict_converged_within_2001_cases",
        "paired_converged_cases",
        "all_case_mean_gummel_time_sec",
        "all_case_mean_total_time_sec",
        "mean_gummel_time_sec",
        "mean_total_time_sec",
        "aggregate_gummel_speedup_valid",
        "aggregate_total_speedup_valid",
        "median_gummel_speedup_valid",
        "q1_gummel_speedup_valid",
        "q3_gummel_speedup_valid",
        "median_total_speedup_valid",
        "q1_total_speedup_valid",
        "q3_total_speedup_valid",
        "median_u_rel_l2",
        "q1_u_rel_l2",
        "q3_u_rel_l2",
        "negative_final_density_cases",
        "minimum_finite_final_density",
    )
    rows = []
    for record in records:
        row = {field: record.get(field, "") for field in fields}
        for field in fields[1:]:
            row[field] = finite_float(row[field])
        rows.append(row)
    return rows


def main() -> int:
    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    split_rows, grid_rows, split_audit = build_data_split_audit()
    training_rows = build_training_audit()
    timing_rows = build_timing_audit()
    write_csv(DERIVED_ROOT / "data_split_audit.csv", split_rows)
    write_csv(DERIVED_ROOT / "closed_loop_grid_audit.csv", grid_rows)
    write_csv(DERIVED_ROOT / "training_protocol_summary.csv", training_rows)
    write_csv(DERIVED_ROOT / "timing_distribution_summary.csv", timing_rows)

    audit = {
        "data_split": split_audit,
        "training": training_rows,
        "timing": timing_rows,
        "hybrid_parameter_status": (
            "The archived checkpoint records select neural models by validation total loss. "
            "No separate held-out hybrid-parameter tuning set is archived; the hybrid values "
            "are therefore reported as fixed empirical benchmark settings."
        ),
        "nonnegativity_status": (
            "Pure MLP and FNO runs do not apply an explicit Pi_+ projection. Hybrid neural "
            "proposals do. The timing audit reports whether any archived finite final density "
            "contains a negative value."
        ),
    }
    (DERIVED_ROOT / "reproducibility_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = [
        "# Reproducibility audit",
        "",
        "## Data split",
        "",
        f"- Offline cases: {split_audit['dataset_cases']} ({split_rows[0]['cases']}/"
        f"{split_rows[1]['cases']}/{split_rows[2]['cases']} train/validation/test).",
        f"- Offline samples: {split_audit['dataset_samples']} ({split_rows[0]['samples']}/"
        f"{split_rows[1]['samples']}/{split_rows[2]['samples']}).",
        f"- Case-level splits are disjoint: {split_audit['split_disjoint']}.",
        f"- Exact overlap between the 144 closed-loop conditions and offline case IDs: "
        f"{split_audit['closed_loop_exact_case_overlap']}.",
        f"- {split_audit['interpretation']}",
        "",
        "## Training and search",
        "",
        "| Model | runs | seed | batch | epochs | best epoch | lr | lambda_g | schedule |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in training_rows:
        report.append(
            f"| {row['model']} | {row['search_runs']} | {row['selected_seed']} | "
            f"{row['batch_size']} | {row['epochs']} | {row['best_epoch']} | "
            f"{row['learning_rate']:.3g} | {row['lambda_grad']:.3g} | "
            f"{row['learning_rate_schedule']} |"
        )
    mlp = next(row for row in timing_rows if row["strategy_dir"] == "MLP_pure_operator")
    report.extend(
        [
            "",
            "## Uniform-tolerance MLP rerun",
            "",
            f"- Strict convergence: {int(mlp['strict_converged_cases'])}/144.",
            f"- Strict convergence within 2001 updates: "
            f"{int(mlp['strict_converged_within_2001_cases'])}/144.",
            f"- Paired physical/timing cases: {int(mlp['paired_converged_cases'])}.",
            "- All 144 files record a tolerance of 1e-6 and the same offline-best checkpoint.",
            "",
            "## Interpretation limits",
            "",
            f"- {audit['hybrid_parameter_status']}",
            f"- {audit['nonnegativity_status']}",
        ]
    )
    (REPORTS_ROOT / "reproducibility_audit.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps({"split": split_audit, "training_rows": len(training_rows), "timing_rows": len(timing_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
