import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = SCRIPT_DIR.parent
DATA_ROOT = PACKAGE_ROOT / "data"
OUT = DATA_ROOT / "derived"
FULL_GRID_ROOT = (
    PACKAGE_ROOT / "experiments" / "full_grid_r2025b_20260804"
)
EXPECTED_MLP_CHECKPOINT_SHA256 = (
    "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
)

# The MAT records store the dimensionless part of the Tsu--Esaki quadrature in
# the solver's scaled energy unit. This common factor restores A/cm^2 using the
# constants in the archived MATLAB implementation.
M_EFF_SCALED = 0.067 * 9.10938
Q_E_SCALED = 1.60218
K_B_SCALED = 1.380650524e-4
TEMPERATURE_K = 300.0
HBAR_SCALED = 1.05467
CURRENT_DENSITY_SCALE_A_PER_CM2 = (
    1.0e10
    * Q_E_SCALED
    * M_EFF_SCALED
    * K_B_SCALED
    * TEMPERATURE_K
    / (2.0 * math.pi**2 * HBAR_SCALED**3)
)

STRATEGY_LABELS = {
    "traditional": "traditional",
    "MLP_pure_operator": "MLP pure operator",
    "FNO_pure_operator": "FNO pure operator",
    "FNO_nn_guided_damping": "FNO NN-guided damping",
    "FNO_defect_corrected_nn_burst": "FNO defect-corrected NN burst",
    "FNO_continuation_short_nn_correction": "FNO continuation short NN correction",
}

STRATEGY_SOURCES = {
    "traditional": FULL_GRID_ROOT / "traditional",
    "MLP_pure_operator": PACKAGE_ROOT
    / "experiments"
    / "mlp_pure_operator_uniform_1e6_20260803"
    / "raw_results",
    "FNO_pure_operator": FULL_GRID_ROOT / "FNO_pure_operator",
    "FNO_nn_guided_damping": FULL_GRID_ROOT / "FNO_nn_guided_damping",
    "FNO_defect_corrected_nn_burst": FULL_GRID_ROOT
    / "FNO_defect_corrected_nn_burst",
    "FNO_continuation_short_nn_correction": FULL_GRID_ROOT
    / "FNO_continuation_short_nn_correction",
}


def scalar(x, default=np.nan):
    if x is None:
        return default
    try:
        arr = np.asarray(x)
        if arr.size == 0:
            return default
        return arr.reshape(-1)[0].item()
    except Exception:
        return x


def mat_struct_get(obj, name, default=None):
    return getattr(obj, name, default) if obj is not None else default


def finite_float(x, default=np.nan):
    try:
        y = float(np.real(scalar(x)))
    except Exception:
        return default
    return y if math.isfinite(y) else default


def finite_complex(x):
    try:
        y = complex(scalar(x))
    except Exception:
        return complex(np.nan, np.nan)
    return y


def parse_file(path):
    m = re.match(r"NT1_Ef(?P<ef>[-+0-9.]+)_outputuv(?P<idx>\d+)\.mat$", path.name)
    if not m:
        return None

    data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    sd = data.get("strategy_diagnostics", None)

    ef = finite_float(mat_struct_get(sd, "E_f", m.group("ef")))
    bias_index = int(finite_float(data.get("bias_index", mat_struct_get(sd, "bias_index", m.group("idx")))))
    bias_voltage = finite_float(data.get("bias_voltage", mat_struct_get(sd, "bias_voltage", np.nan)))
    strategy_name = str(scalar(mat_struct_get(sd, "strategy", "")))
    final_residual = finite_float(mat_struct_get(sd, "final_residual", np.nan))
    tolerance = finite_float(mat_struct_get(sd, "tolerance", np.nan))
    iterations = int(finite_float(mat_struct_get(sd, "iterations", np.nan), np.nan))
    traditional_calls = int(finite_float(mat_struct_get(sd, "traditional_calls", np.nan), np.nan))
    nn_calls = int(finite_float(mat_struct_get(sd, "nn_calls", np.nan), np.nan))
    converged_flag = bool(finite_float(mat_struct_get(sd, "converged", 0), 0))
    break_reason = str(scalar(mat_struct_get(sd, "break_reason", "")))
    gummel_time_sec = finite_float(mat_struct_get(sd, "gummel_time_sec", np.nan))
    total_time_sec = finite_float(data.get("total_time_sec", mat_struct_get(sd, "total_time_sec", np.nan)))
    current_integral = finite_complex(
        data.get("J_b", mat_struct_get(sd, "current_density", np.nan))
    )
    current_density = CURRENT_DENSITY_SCALE_A_PER_CM2 * current_integral
    checkpoint_sha256 = str(
        scalar(data.get("checkpoint_sha256", mat_struct_get(sd, "checkpoint_sha256", "")))
    )
    max_updates = int(finite_float(mat_struct_get(sd, "max_updates", np.nan), np.nan))
    u_final = np.asarray(data.get("u", []), dtype=float).reshape(-1)
    n_history = np.asarray(data.get("n_history", []), dtype=float)
    if n_history.ndim == 1:
        n_final = n_history.reshape(-1)
    elif n_history.ndim == 2 and u_final.size and n_history.shape[0] == u_final.size:
        n_final = n_history[:, -1].reshape(-1)
    elif n_history.ndim == 2 and u_final.size and n_history.shape[1] == u_final.size:
        n_final = n_history[-1, :].reshape(-1)
    elif n_history.size:
        n_final = n_history.reshape(-1)
    else:
        n_final = np.asarray([], dtype=float)
    finite_profile = (
        u_final.size > 0
        and n_final.size > 0
        and u_final.size == n_final.size
        and bool(np.all(np.isfinite(u_final)))
        and bool(np.all(np.isfinite(n_final)))
    )
    finite_n = n_final[np.isfinite(n_final)]
    min_n_final = float(np.min(finite_n)) if finite_n.size else np.nan
    negative_n_final_count = int(np.sum(finite_n < 0)) if finite_n.size else 0

    strict_converged = converged_flag
    if math.isfinite(final_residual) and math.isfinite(tolerance):
        strict_converged = strict_converged and (final_residual <= 1.01 * tolerance)
    normalized_reason = break_reason.lower()
    tolerance_like = "tolerance" in normalized_reason
    if break_reason and not tolerance_like and normalized_reason not in ("converged", ""):
        strict_converged = False
    strict_converged = strict_converged and finite_profile

    return {
        "file": str(path),
        "ef": ef,
        "bias_index": bias_index,
        "bias_voltage": bias_voltage,
        "strategy_internal": strategy_name,
        "iterations": iterations,
        "traditional_calls": traditional_calls,
        "nn_calls": nn_calls,
        "final_residual": final_residual,
        "tolerance": tolerance,
        "converged_flag": converged_flag,
        "strict_converged": strict_converged,
        "break_reason": break_reason,
        "gummel_time_sec": gummel_time_sec,
        "total_time_sec": total_time_sec,
        "current_real": float(np.real(current_density)),
        "current_imag": float(np.imag(current_density)),
        "current_abs": float(abs(current_density)),
        "max_updates": max_updates,
        "finite_profile": finite_profile,
        "min_n_final": min_n_final,
        "negative_n_final_count": negative_n_final_count,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_matches_expected": (
            checkpoint_sha256 == EXPECTED_MLP_CHECKPOINT_SHA256
            if checkpoint_sha256
            else ""
        ),
        "_u_final": u_final,
        "_n_final": n_final,
    }


def mean(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def median(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else np.nan


def quantile(values, q):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.quantile(vals, q)) if vals else np.nan


def pct(values):
    vals = list(values)
    return float(100.0 * sum(vals) / len(vals)) if vals else np.nan


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rel_error(x, ref, eps=1e-300):
    if not (np.isfinite(x) and np.isfinite(ref)):
        return np.nan
    return abs(x - ref) / max(abs(ref), eps)


def vector_rel_l2(x, ref):
    x = np.asarray(x, dtype=float).reshape(-1)
    ref = np.asarray(ref, dtype=float).reshape(-1)
    if x.size == 0 or ref.size == 0 or x.size != ref.size:
        return np.nan
    denom = np.linalg.norm(ref)
    if denom <= 0 or not np.isfinite(denom):
        return np.nan
    return float(np.linalg.norm(x - ref) / denom)


def charge_rel_error(x, ref):
    x = np.asarray(x, dtype=float).reshape(-1)
    ref = np.asarray(ref, dtype=float).reshape(-1)
    if x.size == 0 or ref.size == 0 or x.size != ref.size:
        return np.nan
    denom = abs(float(np.sum(ref)))
    if denom <= 0 or not np.isfinite(denom):
        return np.nan
    return float(abs(float(np.sum(x)) - float(np.sum(ref))) / denom)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for dirname, label in STRATEGY_LABELS.items():
        strategy_root = STRATEGY_SOURCES[dirname]
        if not strategy_root.is_dir():
            raise FileNotFoundError(f"Missing strategy source: {strategy_root}")
        for path in sorted(strategy_root.rglob("NT1_Ef*_outputuv*.mat")):
            item = parse_file(path)
            if item is None:
                continue
            item["strategy_dir"] = dirname
            item["strategy"] = label
            item["case_key"] = f"{item['ef']:.6f}_{item['bias_index']:04d}"
            rows.append(item)

    ref_by_key = {
        r["case_key"]: r
        for r in rows
        if r["strategy_dir"] == "traditional" and r["strict_converged"]
    }

    for r in rows:
        ref = ref_by_key.get(r["case_key"])
        r["has_traditional_reference"] = ref is not None
        r["paired_strict_converged"] = bool(ref is not None and r["strict_converged"])
        if ref is None:
            r["gummel_speedup_vs_traditional"] = np.nan
            r["total_speedup_vs_traditional"] = np.nan
            r["current_rel_error_real"] = np.nan
            r["current_abs_error_real"] = np.nan
            r["u_rel_l2"] = np.nan
            r["n_rel_l2"] = np.nan
            r["charge_rel_error"] = np.nan
            continue
        r["ref_gummel_time_sec"] = ref["gummel_time_sec"]
        r["ref_total_time_sec"] = ref["total_time_sec"]
        r["ref_current_real"] = ref["current_real"]
        r["gummel_speedup_vs_traditional"] = (
            ref["gummel_time_sec"] / r["gummel_time_sec"]
            if r["gummel_time_sec"] and np.isfinite(r["gummel_time_sec"]) and r["gummel_time_sec"] > 0
            else np.nan
        )
        r["total_speedup_vs_traditional"] = (
            ref["total_time_sec"] / r["total_time_sec"]
            if r["total_time_sec"] and np.isfinite(r["total_time_sec"]) and r["total_time_sec"] > 0
            else np.nan
        )
        r["current_rel_error_real"] = rel_error(r["current_real"], ref["current_real"])
        r["current_abs_error_real"] = abs(r["current_real"] - ref["current_real"])
        r["u_rel_l2"] = vector_rel_l2(r.get("_u_final"), ref.get("_u_final"))
        r["n_rel_l2"] = vector_rel_l2(r.get("_n_final"), ref.get("_n_final"))
        r["charge_rel_error"] = charge_rel_error(r.get("_n_final"), ref.get("_n_final"))

    detail_fields = [
        "strategy_dir",
        "strategy",
        "ef",
        "bias_index",
        "bias_voltage",
        "strict_converged",
        "finite_profile",
        "min_n_final",
        "negative_n_final_count",
        "converged_flag",
        "paired_strict_converged",
        "break_reason",
        "iterations",
        "traditional_calls",
        "nn_calls",
        "final_residual",
        "tolerance",
        "gummel_time_sec",
        "total_time_sec",
        "ref_gummel_time_sec",
        "ref_total_time_sec",
        "gummel_speedup_vs_traditional",
        "total_speedup_vs_traditional",
        "current_real",
        "ref_current_real",
        "current_rel_error_real",
        "current_abs_error_real",
        "u_rel_l2",
        "n_rel_l2",
        "charge_rel_error",
        "checkpoint_sha256",
        "checkpoint_matches_expected",
        "file",
    ]
    for r in rows:
        r.pop("_u_final", None)
        r.pop("_n_final", None)
    write_csv(OUT / "strategy_detail.csv", rows, detail_fields)

    summary = []
    for dirname, label in STRATEGY_LABELS.items():
        group = [r for r in rows if r["strategy_dir"] == dirname]
        nonzero = [r for r in group if abs(r["bias_voltage"]) > 1e-12]
        paired = [r for r in group if r["paired_strict_converged"]]
        paired_nonzero = [r for r in paired if abs(r["bias_voltage"]) > 1e-12]
        paired_with_ref_time = [
            r for r in group
            if r.get("has_traditional_reference")
            and np.isfinite(r.get("ref_gummel_time_sec", np.nan))
            and np.isfinite(r.get("gummel_time_sec", np.nan))
            and r["gummel_time_sec"] > 0
        ]
        valid_paired_with_ref_time = [
            r for r in paired_with_ref_time
            if r["paired_strict_converged"]
        ]
        paired_with_ref_total_time = [
            r for r in group
            if r.get("has_traditional_reference")
            and np.isfinite(r.get("ref_total_time_sec", np.nan))
            and np.isfinite(r.get("total_time_sec", np.nan))
            and r["total_time_sec"] > 0
        ]
        valid_paired_with_ref_total_time = [
            r for r in paired_with_ref_total_time
            if r["paired_strict_converged"]
        ]
        sum_ref_gummel = sum(r["ref_gummel_time_sec"] for r in paired_with_ref_time)
        sum_strategy_gummel = sum(r["gummel_time_sec"] for r in paired_with_ref_time)
        sum_valid_ref_gummel = sum(r["ref_gummel_time_sec"] for r in valid_paired_with_ref_time)
        sum_valid_strategy_gummel = sum(r["gummel_time_sec"] for r in valid_paired_with_ref_time)
        sum_ref_total = sum(r["ref_total_time_sec"] for r in paired_with_ref_total_time)
        sum_strategy_total = sum(r["total_time_sec"] for r in paired_with_ref_total_time)
        sum_valid_ref_total = sum(r["ref_total_time_sec"] for r in valid_paired_with_ref_total_time)
        sum_valid_strategy_total = sum(r["total_time_sec"] for r in valid_paired_with_ref_total_time)
        summary.append({
            "strategy_dir": dirname,
            "strategy": label,
            "cases": len(group),
            "converged_flag_cases": sum(r["converged_flag"] for r in group),
            "converged_flag_rate_pct": pct(r["converged_flag"] for r in group),
            "finite_profile_cases": sum(r["finite_profile"] for r in group),
            "finite_profile_rate_pct": pct(r["finite_profile"] for r in group),
            "negative_final_density_cases": sum(
                r["negative_n_final_count"] > 0 for r in group
            ),
            "minimum_finite_final_density": min(
                (r["min_n_final"] for r in group if np.isfinite(r["min_n_final"])),
                default=np.nan,
            ),
            "strict_converged_cases": sum(r["strict_converged"] for r in group),
            "strict_converged_rate_pct": pct(r["strict_converged"] for r in group),
            "paired_converged_cases": len(paired),
            "strict_converged_within_2001_cases": sum(
                r["strict_converged"] and r["iterations"] <= 2001 for r in group
            ),
            "mean_iterations": mean(r["iterations"] for r in group),
            "median_iterations": median(r["iterations"] for r in group),
            "max_iterations": max(r["iterations"] for r in group),
            "mean_traditional_calls": mean(r["traditional_calls"] for r in group),
            "mean_nn_calls": mean(r["nn_calls"] for r in group),
            "paired_mean_iterations": mean(r["iterations"] for r in paired),
            "paired_mean_traditional_calls": mean(
                r["traditional_calls"] for r in paired
            ),
            "paired_mean_nn_calls": mean(r["nn_calls"] for r in paired),
            "mean_final_residual": mean(r["final_residual"] for r in group),
            "all_case_mean_gummel_time_sec": mean(r["gummel_time_sec"] for r in group),
            "all_case_mean_total_time_sec": mean(r["total_time_sec"] for r in group),
            "paired_time_cases": len(valid_paired_with_ref_time),
            "paired_mean_ref_gummel_time_sec": mean(
                r["ref_gummel_time_sec"] for r in valid_paired_with_ref_time
            ),
            "mean_gummel_time_sec": mean(
                r["gummel_time_sec"] for r in valid_paired_with_ref_time
            ),
            "paired_mean_ref_total_time_sec": mean(
                r["ref_total_time_sec"] for r in valid_paired_with_ref_total_time
            ),
            "mean_total_time_sec": mean(
                r["total_time_sec"] for r in valid_paired_with_ref_total_time
            ),
            "aggregate_gummel_speedup": (
                sum_ref_gummel / sum_strategy_gummel
                if paired_with_ref_time and sum_strategy_gummel > 0
                else np.nan
            ),
            "aggregate_gummel_speedup_valid": (
                sum_valid_ref_gummel / sum_valid_strategy_gummel
                if valid_paired_with_ref_time and sum_valid_strategy_gummel > 0
                else np.nan
            ),
            "aggregate_total_speedup": (
                sum_ref_total / sum_strategy_total
                if paired_with_ref_total_time and sum_strategy_total > 0
                else np.nan
            ),
            "aggregate_total_speedup_valid": (
                sum_valid_ref_total / sum_valid_strategy_total
                if valid_paired_with_ref_total_time and sum_valid_strategy_total > 0
                else np.nan
            ),
            "mean_gummel_speedup_all": mean(r["gummel_speedup_vs_traditional"] for r in group),
            "median_gummel_speedup_all": median(r["gummel_speedup_vs_traditional"] for r in group),
            "mean_total_speedup_all": mean(r["total_speedup_vs_traditional"] for r in group),
            "median_gummel_speedup_valid": median(
                r["gummel_speedup_vs_traditional"] for r in valid_paired_with_ref_time
            ),
            "q1_gummel_speedup_valid": quantile(
                (r["gummel_speedup_vs_traditional"] for r in valid_paired_with_ref_time), 0.25
            ),
            "q3_gummel_speedup_valid": quantile(
                (r["gummel_speedup_vs_traditional"] for r in valid_paired_with_ref_time), 0.75
            ),
            "median_total_speedup_valid": median(
                r["total_speedup_vs_traditional"] for r in valid_paired_with_ref_total_time
            ),
            "q1_total_speedup_valid": quantile(
                (r["total_speedup_vs_traditional"] for r in valid_paired_with_ref_total_time), 0.25
            ),
            "q3_total_speedup_valid": quantile(
                (r["total_speedup_vs_traditional"] for r in valid_paired_with_ref_total_time), 0.75
            ),
            "mean_current_rel_error_nonzero": mean(r["current_rel_error_real"] for r in nonzero),
            "median_current_rel_error_nonzero": median(r["current_rel_error_real"] for r in nonzero),
            "mean_current_rel_error_paired_nonzero": mean(r["current_rel_error_real"] for r in paired_nonzero),
            "median_current_rel_error_paired_nonzero": median(r["current_rel_error_real"] for r in paired_nonzero),
            "mean_u_rel_l2": mean(r["u_rel_l2"] for r in paired),
            "median_u_rel_l2": median(r["u_rel_l2"] for r in paired),
            "q1_u_rel_l2": quantile((r["u_rel_l2"] for r in paired), 0.25),
            "q3_u_rel_l2": quantile((r["u_rel_l2"] for r in paired), 0.75),
            "mean_n_rel_l2": mean(r["n_rel_l2"] for r in paired),
            "median_n_rel_l2": median(r["n_rel_l2"] for r in paired),
            "mean_charge_rel_error": mean(r["charge_rel_error"] for r in paired),
            "median_charge_rel_error": median(r["charge_rel_error"] for r in paired),
            "checkpoint_sha256": next(
                (r["checkpoint_sha256"] for r in group if r["checkpoint_sha256"]),
                "",
            ),
            "checkpoint_match_cases": sum(
                r["checkpoint_matches_expected"] is True for r in group
            ),
        })

    summary_fields = list(summary[0].keys())
    write_csv(OUT / "strategy_summary.csv", summary, summary_fields)

    attempt_costs = []
    for dirname, label in STRATEGY_LABELS.items():
        group = [r for r in rows if r["strategy_dir"] == dirname]
        status_groups = defaultdict(list)
        for r in group:
            if (
                dirname == "MLP_pure_operator"
                and np.isclose(r["ef"], 0.123456)
            ):
                if r["bias_index"] == 1:
                    status = "initial_nonfinite_failure"
                else:
                    status = "not_independently_evaluated_after_continuation_failure"
            elif r["paired_strict_converged"]:
                status = "paired_valid"
            elif r["strict_converged"]:
                status = "reference_unavailable"
            else:
                status = "failed_attempt"
            status_groups[status].append(r)

        for status, status_rows in sorted(status_groups.items()):
            attempt_costs.append({
                "strategy_dir": dirname,
                "strategy": label,
                "status": status,
                "cases": len(status_rows),
                "mean_iterations": mean(r["iterations"] for r in status_rows),
                "total_iterations": sum(r["iterations"] for r in status_rows),
                "mean_traditional_calls": mean(
                    r["traditional_calls"] for r in status_rows
                ),
                "total_traditional_calls": sum(
                    r["traditional_calls"] for r in status_rows
                ),
                "mean_nn_calls": mean(r["nn_calls"] for r in status_rows),
                "total_nn_calls": sum(r["nn_calls"] for r in status_rows),
                "mean_gummel_time_sec": mean(
                    r["gummel_time_sec"] for r in status_rows
                ),
                "total_gummel_time_sec": sum(
                    r["gummel_time_sec"] for r in status_rows
                ),
                "mean_total_time_sec": mean(
                    r["total_time_sec"] for r in status_rows
                ),
                "total_time_sec": sum(r["total_time_sec"] for r in status_rows),
            })
    write_csv(
        OUT / "strategy_attempt_costs.csv",
        attempt_costs,
        list(attempt_costs[0].keys()),
    )

    by_ef = []
    for (dirname, ef), group in sorted(defaultdict(list, {
    }).items()):
        pass
    groups = defaultdict(list)
    for r in rows:
        groups[(r["strategy_dir"], r["strategy"], r["ef"])].append(r)
    for (dirname, label, ef), group in sorted(groups.items(), key=lambda x: (x[0][0], x[0][2])):
        nonzero = [r for r in group if abs(r["bias_voltage"]) > 1e-12]
        by_ef.append({
            "strategy_dir": dirname,
            "strategy": label,
            "ef": ef,
            "cases": len(group),
            "strict_converged_cases": sum(r["strict_converged"] for r in group),
            "strict_converged_rate_pct": pct(r["strict_converged"] for r in group),
            "strict_converged_within_2001_cases": sum(
                r["strict_converged"] and r["iterations"] <= 2001 for r in group
            ),
            "mean_iterations": mean(r["iterations"] for r in group),
            "max_iterations": max(r["iterations"] for r in group),
            "mean_traditional_calls": mean(r["traditional_calls"] for r in group),
            "mean_nn_calls": mean(r["nn_calls"] for r in group),
            "mean_gummel_time_sec": mean(
                r["gummel_time_sec"] for r in group if r["paired_strict_converged"]
            ),
            "mean_gummel_speedup_all": mean(r["gummel_speedup_vs_traditional"] for r in group),
            "mean_current_rel_error_nonzero": mean(r["current_rel_error_real"] for r in nonzero),
            "mean_u_rel_l2": mean(r["u_rel_l2"] for r in group if r["paired_strict_converged"]),
            "mean_n_rel_l2": mean(r["n_rel_l2"] for r in group if r["paired_strict_converged"]),
            "mean_charge_rel_error": mean(r["charge_rel_error"] for r in group if r["paired_strict_converged"]),
        })
    by_ef_fields = list(by_ef[0].keys())
    write_csv(OUT / "strategy_by_ef.csv", by_ef, by_ef_fields)

    mlp_rows = [r for r in rows if r["strategy_dir"] == "MLP_pure_operator"]
    if len(mlp_rows) != 144:
        raise RuntimeError(f"Expected 144 uniform-1e-6 MLP cases, found {len(mlp_rows)}")
    if sum(r["checkpoint_matches_expected"] is True for r in mlp_rows) != 144:
        raise RuntimeError("Uniform-1e-6 MLP checkpoint hash did not match in all 144 cases")
    if sum(np.isclose(r["tolerance"], 1e-6) for r in mlp_rows) != 144:
        raise RuntimeError("Not all MLP cases record the uniform 1e-6 tolerance")
    if sum(r["strict_converged"] for r in mlp_rows) != 108:
        raise RuntimeError("Expected 108 strict MLP convergences in the verified 1e-6 rerun")
    if sum(r["finite_profile"] for r in mlp_rows) != 108:
        raise RuntimeError("Expected 108 finite MLP profiles in the verified 1e-6 rerun")

    meta = {
        "package_root": str(PACKAGE_ROOT),
        "output": str(OUT),
        "strategy_sources": {
            key: str(value) for key, value in STRATEGY_SOURCES.items()
        },
        "mlp_checkpoint_sha256": EXPECTED_MLP_CHECKPOINT_SHA256,
        "current_density_scale_A_per_cm2": CURRENT_DENSITY_SCALE_A_PER_CM2,
        "note": (
            "MLP_pure_operator is recomputed from the offline-best checkpoint with "
            "a uniform 1e-6 stopping tolerance for all 144 conditions. The verified "
            "result contains 108 strict finite convergences, including 100 within "
            "2001 updates. Traditional and FNO strategies use the 144-condition "
            "MATLAB R2025b full-grid rerun in full_grid_r2025b_20260804. "
            "Only NT1_Ef*_outputuv*.mat files enter the statistics. The stored "
            "Tsu--Esaki quadrature is converted to A/cm^2 with the common "
            "dimensional factor recorded in current_density_scale_A_per_cm2."
        ),
    }
    with (OUT / "analysis_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote {OUT / 'strategy_detail.csv'}")
    print(f"Wrote {OUT / 'strategy_summary.csv'}")
    print(f"Wrote {OUT / 'strategy_by_ef.csv'}")
    for s in summary:
        print(
            f"{s['strategy']}: cases={s['cases']}, conv={s['strict_converged_rate_pct']:.1f}%, "
            f"finite={s['finite_profile_rate_pct']:.1f}%, "
            f"time={s['mean_gummel_time_sec']:.4g}s, valid_speedup={s['aggregate_gummel_speedup_valid']:.3g}, "
            f"Ierr={s['mean_current_rel_error_nonzero']:.3g}"
        )


if __name__ == "__main__":
    main()
