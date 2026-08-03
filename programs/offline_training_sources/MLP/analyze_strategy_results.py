from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio


ROOT = Path(__file__).resolve().parent
STRATEGY_ROOT = ROOT / "strategies"
OUT_DIR = ROOT / "analysis_results"

STRATEGIES = [
    ("01_traditional", "traditional"),
    ("02_pure_operator", "pure operator"),
    ("03_hybrid_warm_start", "warm start"),
    ("05_hybrid adaptive warm start", "adaptive warm start"),
    ("10_nn_proposal_traditional_acceptance", "NN proposal + acceptance"),
    ("11_defect_corrected_nn_burst", "defect-corrected NN burst"),
    ("12_nn_guided_damping", "NN-guided damping"),
    ("13_continuation_short_nn_correction", "continuation short NN correction"),
]


def scalar(x: Any, default: float = math.nan) -> float:
    if x is None:
        return default
    try:
        arr = np.asarray(x).squeeze()
        if arr.size == 0:
            return default
        return float(np.real(arr.flat[0]))
    except Exception:
        return default


def text_value(x: Any, default: str = "") -> str:
    if x is None:
        return default
    if isinstance(x, str):
        return x
    try:
        arr = np.asarray(x).squeeze()
        if arr.size == 0:
            return default
        return str(arr.flat[0])
    except Exception:
        return str(x)


def diag_field(diag: Any, name: str, default: Any = None) -> Any:
    if diag is None:
        return default
    return getattr(diag, name, default)


def final_vector(mat: dict[str, Any], name: str) -> np.ndarray | None:
    if name not in mat:
        return None
    arr = np.asarray(mat[name]).squeeze()
    if arr.size == 0:
        return None
    return np.real(arr).reshape(-1)


def final_density(mat: dict[str, Any]) -> np.ndarray | None:
    if "n" in mat:
        return final_vector(mat, "n")
    if "n_history" not in mat:
        return None
    arr = np.real(np.asarray(mat["n_history"]))
    if arr.size == 0:
        return None
    arr = np.squeeze(arr)
    if arr.ndim == 1:
        return arr.reshape(-1)
    return arr[:, -1].reshape(-1)


def rel_l2(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return math.nan
    denom = np.linalg.norm(b)
    if not np.isfinite(denom) or denom <= 0:
        return math.nan
    val = np.linalg.norm(a - b) / denom
    return float(val) if np.isfinite(val) else math.nan


def charge_error(n: np.ndarray | None, n_ref: np.ndarray | None) -> float:
    if n is None or n_ref is None or n.shape != n_ref.shape:
        return math.nan
    denom = abs(float(np.sum(n_ref)))
    if not np.isfinite(denom) or denom <= 0:
        return math.nan
    val = abs(float(np.sum(n) - np.sum(n_ref))) / denom
    return float(val) if np.isfinite(val) else math.nan


def current_value(mat: dict[str, Any], diag: Any) -> complex:
    if "J_b" in mat:
        return complex(np.asarray(mat["J_b"]).squeeze())
    value = diag_field(diag, "current_density", math.nan)
    try:
        return complex(np.asarray(value).squeeze())
    except Exception:
        return complex(math.nan, math.nan)


def current_error(j: complex, j_ref: complex) -> float:
    denom = abs(j_ref) + 1e-30
    val = abs(j - j_ref) / denom
    return float(val) if np.isfinite(val) else math.nan


def is_finite_vector(x: np.ndarray | None) -> bool:
    return x is not None and x.size > 0 and bool(np.all(np.isfinite(x)))


def latest_result_files(strategy_dir: Path) -> dict[tuple[float, int], Path]:
    latest: dict[tuple[float, int], Path] = {}
    for path in strategy_dir.rglob("NT1_Ef*_outputuv*.mat"):
        try:
            mat = sio.loadmat(
                str(path),
                squeeze_me=True,
                struct_as_record=False,
                variable_names=["E_f", "bias_index"],
            )
            ef = round(scalar(mat.get("E_f")), 6)
            bias_index = int(round(scalar(mat.get("bias_index"))))
            if not np.isfinite(ef) or bias_index <= 0:
                continue
            key = (ef, bias_index)
            if key not in latest or path.stat().st_mtime > latest[key].stat().st_mtime:
                latest[key] = path
        except Exception:
            continue
    return latest


def load_case(path: Path, strategy_dir: str, strategy: str) -> dict[str, Any]:
    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    diag = mat.get("strategy_diagnostics")
    u = final_vector(mat, "u")
    n = final_density(mat)

    ef = round(scalar(mat.get("E_f", diag_field(diag, "E_f"))), 6)
    bias_index = int(round(scalar(mat.get("bias_index", diag_field(diag, "bias_index")))))
    bias = scalar(mat.get("bias_voltage", diag_field(diag, "bias_voltage")))
    iterations = scalar(diag_field(diag, "iterations"))
    traditional_calls = scalar(diag_field(diag, "traditional_calls"), 0.0)
    nn_calls = scalar(diag_field(diag, "nn_calls"), 0.0)
    final_residual = scalar(diag_field(diag, "final_residual"))
    tolerance = scalar(diag_field(diag, "tolerance"), 1e-6)
    max_updates = scalar(diag_field(diag, "max_updates"))
    break_reason = text_value(diag_field(diag, "break_reason"))
    total_time_sec = scalar(mat.get("total_time_sec", diag_field(diag, "total_time_sec")))
    gummel_time_sec = scalar(diag_field(diag, "gummel_time_sec"))
    reported_converged = bool(scalar(diag_field(diag, "converged"), 0.0) > 0.5)
    finite_u = is_finite_vector(u)
    finite_n = is_finite_vector(n)
    residual_ok = np.isfinite(final_residual) and np.isfinite(tolerance) and final_residual <= tolerance * (1.0 + 1e-9)
    max_update_reached = "max" in break_reason.lower()
    valid_converged = bool(reported_converged and residual_ok and finite_u and finite_n and not max_update_reached)

    accepted_nn = scalar(diag_field(diag, "accepted_nn"))
    accepted_alpha = scalar(diag_field(diag, "accepted_alpha"))
    anchor_count = scalar(diag_field(diag, "anchor_count"))
    traditional_base_calls = scalar(diag_field(diag, "traditional_base_calls"))
    traditional_anchor_calls = scalar(diag_field(diag, "traditional_anchor_calls"))
    traditional_validation_calls = scalar(diag_field(diag, "traditional_validation_calls"))
    nn_anchor_calls = scalar(diag_field(diag, "nn_anchor_calls"))
    nn_burst_calls = scalar(diag_field(diag, "nn_burst_calls"))
    accepted_bursts = scalar(diag_field(diag, "accepted_bursts"))
    rejected_bursts = scalar(diag_field(diag, "rejected_bursts"))
    accepted_burst_steps = scalar(diag_field(diag, "accepted_burst_steps"))
    rejected_burst_steps = scalar(diag_field(diag, "rejected_burst_steps"))
    invalid_burst_trials = scalar(diag_field(diag, "invalid_burst_trials"))
    traditional_only_steps = scalar(diag_field(diag, "traditional_only_steps"))
    guidance_used_count = scalar(diag_field(diag, "guidance_used_count"))
    guidance_accept_count = scalar(diag_field(diag, "guidance_accept_count"))
    guidance_fallback_count = scalar(diag_field(diag, "guidance_fallback_count"))
    larger_damping_accept_count = scalar(diag_field(diag, "larger_damping_accept_count"))
    smaller_damping_accept_count = scalar(diag_field(diag, "smaller_damping_accept_count"))
    base_probe_residual = scalar(diag_field(diag, "base_probe_residual"))
    validation_residual = scalar(diag_field(diag, "validation_residual"))
    accepted_correction = scalar(diag_field(diag, "accepted_correction"))
    correction_steps_used = scalar(diag_field(diag, "correction_steps_used"))
    accepted_correction_steps = scalar(diag_field(diag, "accepted_correction_steps"))
    rejected_correction_steps = scalar(diag_field(diag, "rejected_correction_steps"))
    proposal_norm = scalar(diag_field(diag, "proposal_norm"))
    converged_after_initial_phase = scalar(diag_field(diag, "converged_after_initial_phase"))

    return {
        "strategy_dir": strategy_dir,
        "strategy": strategy,
        "ef": ef,
        "bias_index": bias_index,
        "bias": bias,
        "iterations": iterations,
        "traditional_calls": traditional_calls,
        "nn_calls": nn_calls,
        "final_residual": final_residual,
        "reported_converged": reported_converged,
        "valid_converged": valid_converged,
        "break_reason": break_reason,
        "max_update_reached": max_update_reached,
        "tolerance": tolerance,
        "max_updates": max_updates,
        "total_time_sec": total_time_sec,
        "gummel_time_sec": gummel_time_sec,
        "finite_u": finite_u,
        "finite_n": finite_n,
        "u": u,
        "n": n,
        "current": current_value(mat, diag),
        "accepted_nn": accepted_nn,
        "accepted_alpha": accepted_alpha,
        "anchor_count": anchor_count,
        "traditional_base_calls": traditional_base_calls,
        "traditional_anchor_calls": traditional_anchor_calls,
        "traditional_validation_calls": traditional_validation_calls,
        "nn_anchor_calls": nn_anchor_calls,
        "nn_burst_calls": nn_burst_calls,
        "accepted_bursts": accepted_bursts,
        "rejected_bursts": rejected_bursts,
        "accepted_burst_steps": accepted_burst_steps,
        "rejected_burst_steps": rejected_burst_steps,
        "invalid_burst_trials": invalid_burst_trials,
        "traditional_only_steps": traditional_only_steps,
        "guidance_used_count": guidance_used_count,
        "guidance_accept_count": guidance_accept_count,
        "guidance_fallback_count": guidance_fallback_count,
        "larger_damping_accept_count": larger_damping_accept_count,
        "smaller_damping_accept_count": smaller_damping_accept_count,
        "base_probe_residual": base_probe_residual,
        "validation_residual": validation_residual,
        "accepted_correction": accepted_correction,
        "correction_steps_used": correction_steps_used,
        "accepted_correction_steps": accepted_correction_steps,
        "rejected_correction_steps": rejected_correction_steps,
        "proposal_norm": proposal_norm,
        "converged_after_initial_phase": converged_after_initial_phase,
        "file": str(path),
        "error": "",
    }


def nanmean(values: list[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def nansum(values: list[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    return float(np.sum(vals)) if vals else math.nan


def timing_value(row: dict[str, Any]) -> float:
    """Timing used for self-consistent strategy comparison, excluding final current integration."""
    gummel_time = float(row.get("gummel_time_sec", math.nan))
    if np.isfinite(gummel_time) and gummel_time >= 0:
        return gummel_time
    return float(row.get("total_time_sec", math.nan))


def make_detail(all_cases: list[dict[str, Any]], references: dict[tuple[float, int], dict[str, Any]]) -> list[dict[str, Any]]:
    detail: list[dict[str, Any]] = []
    for row in all_cases:
        key = (row["ef"], row["bias_index"])
        ref = references.get(key)
        ref_valid = bool(ref and ref["valid_converged"])
        paired = bool(ref_valid and row["valid_converged"])

        out = {k: v for k, v in row.items() if k not in {"u", "n", "current"}}
        out["ref_valid_converged"] = ref_valid
        out["paired_converged"] = paired
        if paired and ref is not None:
            out["u_rel_l2"] = rel_l2(row["u"], ref["u"])
            out["n_rel_l2"] = rel_l2(row["n"], ref["n"])
            out["charge_error"] = charge_error(row["n"], ref["n"])
            out["current_error"] = current_error(row["current"], ref["current"])
        else:
            out["u_rel_l2"] = math.nan
            out["n_rel_l2"] = math.nan
            out["charge_error"] = math.nan
            out["current_error"] = math.nan
        detail.append(out)
    return detail


def summarize(rows: list[dict[str, Any]], references: dict[tuple[float, int], dict[str, Any]], strategy_dir: str = "", strategy: str = "") -> dict[str, Any]:
    cases = len(rows)
    valid_rows = [r for r in rows if r["valid_converged"]]
    paired_rows = [r for r in rows if r["paired_converged"]]
    ref_paired_times = []
    for r in paired_rows:
        ref = references[(r["ef"], r["bias_index"])]
        ref_paired_times.append(timing_value(ref))
    strategy_paired_times = [timing_value(r) for r in paired_rows]

    gummel_time = nansum([timing_value(r) for r in rows])
    total_time = nansum([r["total_time_sec"] for r in rows])
    paired_gummel_time = nansum(strategy_paired_times)
    paired_total_time = nansum([r["total_time_sec"] for r in paired_rows])
    ref_paired_time = nansum(ref_paired_times)
    paired_ref_total_time = nansum([references[(r["ef"], r["bias_index"])]["total_time_sec"] for r in paired_rows])
    return {
        "strategy_dir": rows[0]["strategy_dir"] if rows else strategy_dir,
        "strategy": rows[0]["strategy"] if rows else strategy,
        "cases": cases,
        "valid_converged": sum(bool(r["valid_converged"]) for r in rows),
        "reported_converged": sum(bool(r["reported_converged"]) for r in rows),
        "max_update_cases": sum(bool(r["max_update_reached"]) for r in rows),
        "valid_rate": sum(bool(r["valid_converged"]) for r in rows) / cases if cases else math.nan,
        "paired_converged_cases": len(paired_rows),
        "iterations_mean_all": nanmean([r["iterations"] for r in rows]),
        "traditional_calls_mean_all": nanmean([r["traditional_calls"] for r in rows]),
        "nn_calls_mean_all": nanmean([r["nn_calls"] for r in rows]),
        "gummel_time_sec_sum_all": gummel_time,
        "gummel_time_sec_mean_all": nanmean([timing_value(r) for r in rows]),
        "valid_gummel_time_sec_mean": nanmean([timing_value(r) for r in valid_rows]),
        "total_time_sec_sum_all": total_time,
        "total_time_sec_mean_all": nanmean([r["total_time_sec"] for r in rows]),
        "valid_time_sec_mean": nanmean([r["total_time_sec"] for r in valid_rows]),
        "paired_gummel_time_sec_sum": paired_gummel_time,
        "paired_ref_gummel_time_sec_sum": ref_paired_time,
        "paired_gummel_time_sec_mean": nanmean(strategy_paired_times),
        "paired_gummel_time_speedup": ref_paired_time / paired_gummel_time if np.isfinite(ref_paired_time) and np.isfinite(paired_gummel_time) and paired_gummel_time > 0 else math.nan,
        "paired_time_sec_sum": paired_total_time,
        "paired_ref_time_sec_sum": paired_ref_total_time,
        "paired_time_sec_mean": nanmean([r["total_time_sec"] for r in paired_rows]),
        "paired_time_speedup": paired_ref_total_time / paired_total_time if np.isfinite(paired_ref_total_time) and np.isfinite(paired_total_time) and paired_total_time > 0 else math.nan,
        "final_residual_mean_valid": nanmean([r["final_residual"] for r in valid_rows]),
        "u_rel_l2_mean": nanmean([r["u_rel_l2"] for r in paired_rows]),
        "n_rel_l2_mean": nanmean([r["n_rel_l2"] for r in paired_rows]),
        "charge_error_mean": nanmean([r["charge_error"] for r in paired_rows]),
        "current_error_mean": nanmean([r["current_error"] for r in paired_rows]),
        "current_error_max": max([r["current_error"] for r in paired_rows if np.isfinite(r["current_error"])], default=math.nan),
        "accepted_nn_sum": nansum([r["accepted_nn"] for r in rows]),
        "anchor_count_mean": nanmean([r["anchor_count"] for r in rows]),
        "traditional_base_calls_mean": nanmean([r["traditional_base_calls"] for r in rows]),
        "traditional_anchor_calls_mean": nanmean([r["traditional_anchor_calls"] for r in rows]),
        "traditional_validation_calls_mean": nanmean([r["traditional_validation_calls"] for r in rows]),
        "nn_anchor_calls_mean": nanmean([r["nn_anchor_calls"] for r in rows]),
        "nn_burst_calls_mean": nanmean([r["nn_burst_calls"] for r in rows]),
        "accepted_bursts_sum": nansum([r["accepted_bursts"] for r in rows]),
        "rejected_bursts_sum": nansum([r["rejected_bursts"] for r in rows]),
        "accepted_burst_steps_sum": nansum([r["accepted_burst_steps"] for r in rows]),
        "rejected_burst_steps_sum": nansum([r["rejected_burst_steps"] for r in rows]),
        "invalid_burst_trials_sum": nansum([r["invalid_burst_trials"] for r in rows]),
        "traditional_only_steps_sum": nansum([r["traditional_only_steps"] for r in rows]),
        "guidance_used_sum": nansum([r["guidance_used_count"] for r in rows]),
        "guidance_accept_sum": nansum([r["guidance_accept_count"] for r in rows]),
        "guidance_fallback_sum": nansum([r["guidance_fallback_count"] for r in rows]),
        "larger_damping_accept_sum": nansum([r["larger_damping_accept_count"] for r in rows]),
        "smaller_damping_accept_sum": nansum([r["smaller_damping_accept_count"] for r in rows]),
        "accepted_correction_sum": nansum([r["accepted_correction"] for r in rows]),
        "correction_steps_used_mean": nanmean([r["correction_steps_used"] for r in rows]),
        "accepted_correction_steps_sum": nansum([r["accepted_correction_steps"] for r in rows]),
        "rejected_correction_steps_sum": nansum([r["rejected_correction_steps"] for r in rows]),
        "base_probe_residual_mean": nanmean([r["base_probe_residual"] for r in rows]),
        "validation_residual_mean": nanmean([r["validation_residual"] for r in rows]),
        "proposal_norm_mean": nanmean([r["proposal_norm"] for r in rows]),
        "converged_after_initial_phase_sum": nansum([r["converged_after_initial_phase"] for r in rows]),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_cases: list[dict[str, Any]] = []
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for strategy_dir, strategy_name in STRATEGIES:
        paths = latest_result_files(STRATEGY_ROOT / strategy_dir)
        rows = [load_case(path, strategy_dir, strategy_name) for path in paths.values()]
        rows.sort(key=lambda r: (r["ef"], r["bias_index"]))
        by_strategy[strategy_dir] = rows
        all_cases.extend(rows)

    references = {
        (row["ef"], row["bias_index"]): row
        for row in by_strategy.get("01_traditional", [])
    }
    detail = make_detail(all_cases, references)

    by_strategy_detail: dict[str, list[dict[str, Any]]] = {}
    for row in detail:
        by_strategy_detail.setdefault(row["strategy_dir"], []).append(row)

    traditional_total_time = nansum([timing_value(r) for r in by_strategy_detail["01_traditional"]])
    summary = []
    for strategy_dir, strategy_name in STRATEGIES:
        rows = by_strategy_detail.get(strategy_dir, [])
        if not rows:
            continue
        item = summarize(rows, references, strategy_dir, strategy_name)
        total_time = item["gummel_time_sec_sum_all"]
        item["gummel_speedup_all"] = traditional_total_time / total_time if np.isfinite(total_time) and total_time > 0 else math.nan
        item["total_speedup_all"] = item["gummel_speedup_all"]
        summary.append(item)

    by_ef = []
    for ef in sorted({r["ef"] for r in detail}):
        ref_rows_ef = [r for r in by_strategy_detail["01_traditional"] if r["ef"] == ef]
        ref_total_ef = nansum([timing_value(r) for r in ref_rows_ef])
        for strategy_dir, strategy_name in STRATEGIES:
            rows = [r for r in by_strategy_detail.get(strategy_dir, []) if r["ef"] == ef]
            if not rows:
                continue
            item = summarize(rows, references, strategy_dir, strategy_name)
            item["ef"] = ef
            total_time = item["gummel_time_sec_sum_all"]
            item["gummel_speedup_all"] = ref_total_ef / total_time if np.isfinite(total_time) and total_time > 0 else math.nan
            item["total_speedup_all"] = item["gummel_speedup_all"]
            by_ef.append(item)

    selected = [
        r for r in detail
        if r["bias_index"] == 16 or (np.isfinite(r["bias"]) and abs(r["bias"] - 0.15) < 1e-12)
    ]
    selected.sort(key=lambda r: (r["ef"], [s[0] for s in STRATEGIES].index(r["strategy_dir"])))

    detail_fields = [
        "strategy_dir", "strategy", "ef", "bias_index", "bias", "iterations",
        "traditional_calls", "nn_calls", "final_residual", "reported_converged",
        "valid_converged", "ref_valid_converged", "paired_converged",
        "break_reason", "max_update_reached", "tolerance", "max_updates",
        "total_time_sec", "gummel_time_sec", "finite_u", "finite_n",
        "u_rel_l2", "n_rel_l2", "charge_error", "current_error",
        "accepted_nn", "accepted_alpha", "file", "error",
        "anchor_count", "traditional_base_calls", "traditional_anchor_calls",
        "traditional_validation_calls",
        "nn_anchor_calls", "nn_burst_calls", "accepted_bursts",
        "rejected_bursts", "accepted_burst_steps", "rejected_burst_steps",
        "invalid_burst_trials", "traditional_only_steps",
        "guidance_used_count", "guidance_accept_count", "guidance_fallback_count",
        "larger_damping_accept_count", "smaller_damping_accept_count",
        "base_probe_residual", "validation_residual", "accepted_correction",
        "correction_steps_used", "accepted_correction_steps",
        "rejected_correction_steps", "proposal_norm",
        "converged_after_initial_phase",
    ]
    summary_fields = [
        "strategy_dir", "strategy", "cases", "valid_converged", "reported_converged",
        "max_update_cases", "valid_rate", "paired_converged_cases",
        "iterations_mean_all", "traditional_calls_mean_all", "nn_calls_mean_all",
        "gummel_time_sec_sum_all", "gummel_time_sec_mean_all",
        "valid_gummel_time_sec_mean",
        "total_time_sec_sum_all", "total_time_sec_mean_all", "valid_time_sec_mean",
        "gummel_speedup_all", "total_speedup_all", "paired_gummel_time_sec_sum",
        "paired_ref_gummel_time_sec_sum", "paired_gummel_time_sec_mean",
        "paired_gummel_time_speedup", "paired_time_sec_sum",
        "paired_ref_time_sec_sum", "paired_time_sec_mean",
        "paired_time_speedup", "final_residual_mean_valid",
        "u_rel_l2_mean", "n_rel_l2_mean", "charge_error_mean",
        "current_error_mean", "current_error_max", "accepted_nn_sum",
        "anchor_count_mean", "traditional_base_calls_mean",
        "traditional_anchor_calls_mean",
        "traditional_validation_calls_mean", "nn_anchor_calls_mean",
        "nn_burst_calls_mean", "accepted_bursts_sum", "rejected_bursts_sum",
        "accepted_burst_steps_sum", "rejected_burst_steps_sum",
        "invalid_burst_trials_sum", "traditional_only_steps_sum",
        "guidance_used_sum", "guidance_accept_sum", "guidance_fallback_sum",
        "larger_damping_accept_sum", "smaller_damping_accept_sum",
        "accepted_correction_sum", "correction_steps_used_mean",
        "accepted_correction_steps_sum", "rejected_correction_steps_sum",
        "base_probe_residual_mean", "validation_residual_mean",
        "proposal_norm_mean", "converged_after_initial_phase_sum",
    ]
    by_ef_fields = ["ef"] + summary_fields

    write_csv(OUT_DIR / "mlp_strategy_detail.csv", detail, detail_fields)
    write_csv(OUT_DIR / "mlp_strategy_summary.csv", summary, summary_fields)
    write_csv(OUT_DIR / "mlp_strategy_by_ef.csv", by_ef, by_ef_fields)
    write_csv(OUT_DIR / "mlp_strategy_selected_bias015.csv", selected, detail_fields)

    print(f"Wrote {len(detail)} detail rows to {OUT_DIR}")
    for row in summary:
        print(
            f"{row['strategy']:<28} "
            f"valid={row['valid_converged']}/{row['cases']} "
            f"paired={row['paired_converged_cases']} "
            f"max={row['max_update_cases']} "
            f"gummel_time_all={row['gummel_time_sec_sum_all']:.2f}s "
            f"speed_all={row['total_speedup_all']:.3f} "
            f"speed_paired={row['paired_gummel_time_speedup']:.3f} "
            f"U={row['u_rel_l2_mean']:.3e} "
            f"I={row['current_error_mean']:.3e}"
        )


if __name__ == "__main__":
    main()
