from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_strategy_results_summit as core


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PROJECT_NEW = PACKAGE_ROOT.parent
OUT = PACKAGE_ROOT / "data" / "derived"
FULL_GRID_ROOT = PACKAGE_ROOT / "experiments" / "full_grid_r2025b_20260804"
REFERENCE_ROOT = FULL_GRID_ROOT / "traditional"
TIMING_ROOT = PACKAGE_ROOT / "experiments" / "timing_repeats_r2025b_20260804"
SIMPLE_BASELINE_ROOT = FULL_GRID_ROOT
REJECTED_PERIODIC_ROOT = PACKAGE_ROOT / "experiments" / "rejected_periodic_smoke_20260804"

BASELINES = {
    "FNO_fixed_1nn_then_traditional": "FNO fixed 1-step warm start",
    "FNO_fixed_10nn_then_traditional": "FNO fixed 10-step warm start",
}

TIMING_STRATEGIES = {
    "traditional": "traditional",
    "FNO_pure_operator": "FNO pure operator",
    "FNO_nn_guided_damping": "FNO NN-guided damping",
    "FNO_defect_corrected_nn_burst": "FNO defect-corrected NN burst",
    "FNO_continuation_short_nn_correction": "FNO continuation short NN correction",
    **BASELINES,
}


def packaged_or_legacy_root(packaged_parent: Path, strategy_dir: str) -> Path:
    packaged = packaged_parent / strategy_dir
    if packaged.is_dir():
        return packaged
    raise FileNotFoundError(f"Missing packaged strategy records: {packaged}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_records(root: Path, nested_only: bool = False) -> list[dict]:
    pattern = "Ef*_IV/NT1_Ef*_outputuv*.mat" if nested_only else "**/NT1_Ef*_outputuv*.mat"
    records = []
    for path in sorted(root.glob(pattern)):
        record = core.parse_file(path)
        if record is None:
            continue
        record["case_key"] = f"{record['ef']:.6f}_{record['bias_index']:04d}"
        records.append(record)
    return records


def add_reference_metrics(records: list[dict], references: dict[str, dict]) -> None:
    for record in records:
        ref = references.get(record["case_key"])
        record["has_reference"] = ref is not None
        record["paired"] = bool(ref is not None and record["strict_converged"])
        if ref is None:
            for field in ["u_rel_l2", "n_rel_l2", "charge_rel_error", "current_rel_error"]:
                record[field] = np.nan
            continue
        record["u_rel_l2"] = core.vector_rel_l2(record["_u_final"], ref["_u_final"])
        record["n_rel_l2"] = core.vector_rel_l2(record["_n_final"], ref["_n_final"])
        record["charge_rel_error"] = core.charge_rel_error(record["_n_final"], ref["_n_final"])
        record["current_rel_error"] = (
            core.rel_error(record["current_real"], ref["current_real"])
            if abs(record["bias_voltage"]) > 1e-12
            else np.nan
        )


def summarize_full_baselines() -> None:
    ref_records = load_records(REFERENCE_ROOT)
    references = {record["case_key"]: record for record in ref_records if record["strict_converged"]}
    detail_rows = []
    summary_rows = []

    for strategy_dir, label in BASELINES.items():
        records = load_records(
            packaged_or_legacy_root(SIMPLE_BASELINE_ROOT, strategy_dir),
            nested_only=True,
        )
        if len(records) != 144:
            raise RuntimeError(f"Expected 144 records for {strategy_dir}, found {len(records)}")
        add_reference_metrics(records, references)
        paired = [record for record in records if record["paired"]]
        paired_nonzero = [record for record in paired if abs(record["bias_voltage"]) > 1e-12]
        summary_rows.append(
            {
                "strategy_dir": strategy_dir,
                "strategy": label,
                "cases": len(records),
                "strict_converged_cases": sum(record["strict_converged"] for record in records),
                "paired_cases": len(paired),
                "paired_mean_iterations": core.mean(record["iterations"] for record in paired),
                "paired_mean_traditional_calls": core.mean(record["traditional_calls"] for record in paired),
                "paired_mean_nn_calls": core.mean(record["nn_calls"] for record in paired),
                "paired_mean_u_rel_l2": core.mean(record["u_rel_l2"] for record in paired),
                "paired_mean_n_rel_l2": core.mean(record["n_rel_l2"] for record in paired),
                "paired_mean_charge_rel_error": core.mean(record["charge_rel_error"] for record in paired),
                "paired_mean_current_rel_error": core.mean(
                    record["current_rel_error"] for record in paired_nonzero
                ),
            }
        )
        for record in records:
            detail_rows.append(
                {
                    "strategy_dir": strategy_dir,
                    "strategy": label,
                    "ef": record["ef"],
                    "bias_index": record["bias_index"],
                    "bias_voltage": record["bias_voltage"],
                    "strict_converged": record["strict_converged"],
                    "paired": record["paired"],
                    "break_reason": record["break_reason"],
                    "iterations": record["iterations"],
                    "traditional_calls": record["traditional_calls"],
                    "nn_calls": record["nn_calls"],
                    "final_residual": record["final_residual"],
                    "u_rel_l2": record["u_rel_l2"],
                    "n_rel_l2": record["n_rel_l2"],
                    "charge_rel_error": record["charge_rel_error"],
                    "current_rel_error": record["current_rel_error"],
                    "file": record["file"],
                }
            )

    write_csv(OUT / "simple_hybrid_baseline_summary.csv", summary_rows)
    write_csv(OUT / "simple_hybrid_baseline_detail.csv", detail_rows)

    rejected_rows = []
    for strategy_dir in ["FNO_periodic_4nn_1traditional", "FNO_periodic_1nn_4traditional"]:
        records = load_records(
            packaged_or_legacy_root(REJECTED_PERIODIC_ROOT, strategy_dir),
            nested_only=True,
        )
        for record in records:
            rejected_rows.append(
                {
                    "strategy_dir": strategy_dir,
                    "ef": record["ef"],
                    "bias_voltage": record["bias_voltage"],
                    "strict_converged": record["strict_converged"],
                    "break_reason": record["break_reason"],
                    "traditional_calls": record["traditional_calls"],
                    "nn_calls": record["nn_calls"],
                    "final_residual": record["final_residual"],
                    "gummel_time_sec": record["gummel_time_sec"],
                }
            )
    write_csv(OUT / "rejected_periodic_baseline_smoke.csv", rejected_rows)


def summarize_repeated_timing() -> None:
    by_strategy_repeat: dict[tuple[str, int], list[dict]] = {}
    for strategy_dir in TIMING_STRATEGIES:
        for repeat in range(1, 4):
            root = TIMING_ROOT / strategy_dir / f"repeat_{repeat:02d}"
            records = load_records(root)
            if len(records) != 24:
                raise RuntimeError(
                    f"Expected 24 timing records for {strategy_dir} repeat {repeat}, found {len(records)}"
                )
            by_strategy_repeat[(strategy_dir, repeat)] = records

    by_run_rows = []
    for strategy_dir, label in TIMING_STRATEGIES.items():
        for repeat in range(1, 4):
            records = by_strategy_repeat[(strategy_dir, repeat)]
            refs = {
                record["case_key"]: record
                for record in by_strategy_repeat[("traditional", repeat)]
                if record["strict_converged"]
            }
            paired = [
                record
                for record in records
                if record["strict_converged"] and record["case_key"] in refs
            ]
            if len(paired) != 24:
                raise RuntimeError(
                    f"Expected 24 paired timing records for {strategy_dir} repeat {repeat}, found {len(paired)}"
                )
            ref_loop = sum(refs[record["case_key"]]["gummel_time_sec"] for record in paired)
            strategy_loop = sum(record["gummel_time_sec"] for record in paired)
            ref_total = sum(refs[record["case_key"]]["total_time_sec"] for record in paired)
            strategy_total = sum(record["total_time_sec"] for record in paired)
            by_run_rows.append(
                {
                    "strategy_dir": strategy_dir,
                    "strategy": label,
                    "repeat": repeat,
                    "paired_cases": len(paired),
                    "mean_iterations": core.mean(record["iterations"] for record in paired),
                    "mean_traditional_calls": core.mean(
                        record["traditional_calls"] for record in paired
                    ),
                    "mean_nn_calls": core.mean(record["nn_calls"] for record in paired),
                    "mean_loop_time_sec": strategy_loop / len(paired),
                    "mean_total_time_sec": strategy_total / len(paired),
                    "aggregate_loop_speedup": ref_loop / strategy_loop,
                    "aggregate_total_speedup": ref_total / strategy_total,
                }
            )
    write_csv(OUT / "repeated_timing_by_run.csv", by_run_rows)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in by_run_rows:
        grouped[row["strategy_dir"]].append(row)
    summary_rows = []
    for strategy_dir, rows in grouped.items():
        loop_speedups = np.array([row["aggregate_loop_speedup"] for row in rows])
        total_speedups = np.array([row["aggregate_total_speedup"] for row in rows])
        loop_times = np.array([row["mean_loop_time_sec"] for row in rows])
        total_times = np.array([row["mean_total_time_sec"] for row in rows])
        summary_rows.append(
            {
                "strategy_dir": strategy_dir,
                "strategy": rows[0]["strategy"],
                "repeats": len(rows),
                "conditions_per_repeat": rows[0]["paired_cases"],
                "median_mean_traditional_calls": float(
                    np.median([row["mean_traditional_calls"] for row in rows])
                ),
                "median_mean_nn_calls": float(np.median([row["mean_nn_calls"] for row in rows])),
                "median_loop_time_sec": float(np.median(loop_times)),
                "loop_time_min_sec": float(np.min(loop_times)),
                "loop_time_max_sec": float(np.max(loop_times)),
                "median_total_time_sec": float(np.median(total_times)),
                "total_time_min_sec": float(np.min(total_times)),
                "total_time_max_sec": float(np.max(total_times)),
                "median_loop_speedup": float(np.median(loop_speedups)),
                "loop_speedup_min": float(np.min(loop_speedups)),
                "loop_speedup_max": float(np.max(loop_speedups)),
                "median_total_speedup": float(np.median(total_speedups)),
                "total_speedup_min": float(np.min(total_speedups)),
                "total_speedup_max": float(np.max(total_speedups)),
            }
        )
    write_csv(OUT / "repeated_timing_summary.csv", summary_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summarize_full_baselines()
    summarize_repeated_timing()
    print(f"Wrote simple-baseline and repeated-timing statistics to {OUT}")


if __name__ == "__main__":
    main()
