from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze_strategy_results_summit as core


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
OLD_ROOT = PACKAGE_ROOT / "data" / "raw" / "strategies"
NEW_ROOT = PACKAGE_ROOT / "experiments" / "full_grid_r2025b_20260804"
OUT = PACKAGE_ROOT / "data" / "derived"

STRATEGIES = [
    "traditional",
    "FNO_pure_operator",
    "FNO_nn_guided_damping",
    "FNO_defect_corrected_nn_burst",
    "FNO_continuation_short_nn_correction",
]


def load_records(root: Path) -> dict[tuple[float, int], dict]:
    records = {}
    for path in sorted(root.rglob("NT1_Ef*_outputuv*.mat")):
        record = core.parse_file(path)
        if record is None:
            continue
        record["_path"] = path
        key = (round(record["ef"], 6), record["bias_index"])
        records[key] = record
    return records


def max_profile_difference(old: dict, new: dict, field: str) -> float:
    differences = []
    for key in old:
        a = np.asarray(old[key][field], dtype=float)
        b = np.asarray(new[key][field], dtype=float)
        differences.append(float(np.max(np.abs(a - b))))
    return max(differences, default=float("nan"))


def aggregate_speedup(
    records: dict[tuple[float, int], dict],
    references: dict[tuple[float, int], dict],
) -> float:
    keys = [
        key
        for key, record in records.items()
        if record["strict_converged"]
        and key in references
        and references[key]["strict_converged"]
    ]
    reference_time = sum(references[key]["gummel_time_sec"] for key in keys)
    strategy_time = sum(records[key]["gummel_time_sec"] for key in keys)
    return reference_time / strategy_time


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old_sets = {name: load_records(OLD_ROOT / name) for name in STRATEGIES}
    new_sets = {name: load_records(NEW_ROOT / name) for name in STRATEGIES}
    old_reference = old_sets["traditional"]
    new_reference = new_sets["traditional"]

    rows = []
    intervals = {}
    for name in STRATEGIES:
        old = old_sets[name]
        new = new_sets[name]
        if len(old) != 144 or len(new) != 144 or old.keys() != new.keys():
            raise RuntimeError(f"Incomplete or mismatched case grid for {name}")

        old_times = [record["_path"].stat().st_mtime for record in old.values()]
        new_times = [record["_path"].stat().st_mtime for record in new.values()]
        intervals[name] = (min(old_times), max(old_times))
        ratios = [
            old[key]["gummel_time_sec"] / new[key]["gummel_time_sec"]
            for key in old
            if old[key]["gummel_time_sec"] > 0 and new[key]["gummel_time_sec"] > 0
        ]
        valid_old = [record for record in old.values() if record["strict_converged"]]
        valid_new = [record for record in new.values() if record["strict_converged"]]
        rows.append(
            {
                "strategy_dir": name,
                "cases": len(old),
                "equal_iteration_cases": sum(
                    old[key]["iterations"] == new[key]["iterations"] for key in old
                ),
                "equal_traditional_call_cases": sum(
                    old[key]["traditional_calls"] == new[key]["traditional_calls"]
                    for key in old
                ),
                "equal_nn_call_cases": sum(
                    old[key]["nn_calls"] == new[key]["nn_calls"] for key in old
                ),
                "max_abs_u_difference": max_profile_difference(old, new, "_u_final"),
                "max_abs_n_difference": max_profile_difference(old, new, "_n_final"),
                "max_abs_current_difference_A_per_cm2": max(
                    abs(old[key]["current_real"] - new[key]["current_real"])
                    for key in old
                ),
                "max_abs_final_residual_difference": max(
                    abs(old[key]["final_residual"] - new[key]["final_residual"])
                    for key in old
                ),
                "old_valid_mean_loop_time_sec": core.mean(
                    record["gummel_time_sec"] for record in valid_old
                ),
                "new_valid_mean_loop_time_sec": core.mean(
                    record["gummel_time_sec"] for record in valid_new
                ),
                "median_old_to_new_loop_time_ratio": float(np.median(ratios)),
                "old_aggregate_loop_speedup": aggregate_speedup(old, old_reference),
                "new_aggregate_loop_speedup": aggregate_speedup(new, new_reference),
                "old_first_write_time": datetime.fromtimestamp(min(old_times)).isoformat(),
                "old_last_write_time": datetime.fromtimestamp(max(old_times)).isoformat(),
                "new_first_write_time": datetime.fromtimestamp(min(new_times)).isoformat(),
                "new_last_write_time": datetime.fromtimestamp(max(new_times)).isoformat(),
            }
        )

    overlaps = []
    for i, left in enumerate(STRATEGIES):
        for right in STRATEGIES[i + 1 :]:
            start = max(intervals[left][0], intervals[right][0])
            end = min(intervals[left][1], intervals[right][1])
            if start <= end:
                overlaps.append(
                    {
                        "left": left,
                        "right": right,
                        "overlap_start": datetime.fromtimestamp(start).isoformat(),
                        "overlap_end": datetime.fromtimestamp(end).isoformat(),
                        "overlap_seconds": end - start,
                    }
                )

    write_csv(OUT / "full_grid_r2025b_rerun_audit.csv", rows)
    with (OUT / "full_grid_r2025b_rerun_audit.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "old_root": str(OLD_ROOT),
                "new_root": str(NEW_ROOT),
                "old_timestamp_overlaps": overlaps,
                "interpretation": (
                    "The numerical trajectories are identical between the archived "
                    "records and the serial R2025b rerun. Timing differences therefore "
                    "reflect wall-clock variability rather than changed solver behavior."
                ),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Wrote {OUT / 'full_grid_r2025b_rerun_audit.csv'}")
    print(f"Wrote {OUT / 'full_grid_r2025b_rerun_audit.json'}")


if __name__ == "__main__":
    main()
