from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch
from scipy.io import loadmat


P0_ROOT = Path(__file__).resolve().parents[1]
RAW = P0_ROOT / "raw_results"
TABLES = P0_ROOT / "tables"
FIGURES = P0_ROOT / "figures"
REPORTS = P0_ROOT / "reports"
ENVIRONMENT = P0_ROOT / "environment"
MIXED_TOLERANCE = (
    P0_ROOT.parent / "p0_mlp_checkpoint_consistency_20260730" / "raw_results"
)
TRADITIONAL = (
    P0_ROOT.parent / "summit" / "data" / "raw" / "strategies" / "traditional"
)
EXPECTED_SHA = (
    "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
)
CASE_RE = re.compile(r"NT1_Ef([0-9.]+)_outputuv(\d+)\.mat$", re.I)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def scalar(value: Any, default: float = float("nan")) -> float:
    array = np.asarray(value)
    if array.size != 1:
        return default
    try:
        return float(np.real(array.reshape(-1)[0]))
    except Exception:
        return default


def vector_history(value: Any, n_points: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        return array.reshape(n_points, 1)
    if array.shape[0] == n_points:
        return array
    if array.shape[1] == n_points:
        return array.T
    raise ValueError(f"Unexpected history shape: {array.shape}")


def relative_l2(value: np.ndarray, reference: np.ndarray) -> float:
    value = np.asarray(value, dtype=float).reshape(-1)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(reference)):
        return float("nan")
    return float(
        np.linalg.norm(value - reference)
        / max(np.linalg.norm(reference), 1e-30)
    )


def discover(root: Path) -> dict[tuple[float, int], Path]:
    result: dict[tuple[float, int], Path] = {}
    for path in root.rglob("NT1_Ef*_outputuv*.mat"):
        match = CASE_RE.match(path.name)
        if not match:
            continue
        key = (round(float(match.group(1)), 6), int(match.group(2)))
        if key in result:
            raise RuntimeError(f"Duplicate case key {key}: {path}")
        result[key] = path
    return result


def load_reference(path: Path) -> dict[str, Any]:
    data = loadmat(path, simplify_cells=True)
    u = np.asarray(data["u"], dtype=float).reshape(-1)
    n_history = vector_history(data["n_history"], u.size)
    return {
        "u": u,
        "n": n_history[:, -1],
        "current": complex(data.get("J_b", complex(np.nan, np.nan))).real,
    }


def load_case(
    path: Path,
    reference: dict[str, Any],
    expected_checkpoint: str | None,
) -> dict[str, Any]:
    data = loadmat(path, simplify_cells=True)
    diagnostics = data["strategy_diagnostics"]
    u = np.asarray(data["u"], dtype=float).reshape(-1)
    u_history = vector_history(data["u_history"], u.size)
    n_history = vector_history(data["n_history"], u.size)
    du_history = vector_history(data["du_history"], u.size)
    n_final = n_history[:, -1]
    checkpoint = str(
        data.get("checkpoint_sha256", diagnostics.get("checkpoint_sha256", ""))
    )
    finite = bool(np.all(np.isfinite(u)) and np.all(np.isfinite(n_final)))
    final_residual = scalar(diagnostics.get("final_residual"))
    tolerance = scalar(diagnostics.get("tolerance"))
    strict = bool(
        bool(diagnostics.get("converged", False))
        and finite
        and np.isfinite(final_residual)
        and np.isfinite(tolerance)
        and final_residual <= 1.01 * tolerance
    )
    current = complex(data.get("J_b", complex(np.nan, np.nan))).real
    current_error = (
        abs(current - reference["current"])
        / max(abs(reference["current"]), 1e-30)
        if np.isfinite(current) and np.isfinite(reference["current"])
        else float("nan")
    )
    return {
        "file": str(path),
        "file_sha256": sha256(path),
        "ef": scalar(data.get("E_f")),
        "bias_index": int(scalar(data.get("bias_index"), -1)),
        "bias_voltage": scalar(data.get("bias_voltage")),
        "checkpoint_sha256": checkpoint,
        "checkpoint_matches_expected": (
            checkpoint == expected_checkpoint if expected_checkpoint else ""
        ),
        "iterations": int(scalar(diagnostics.get("iterations"), -1)),
        "final_residual": final_residual,
        "tolerance": tolerance,
        "converged_flag": bool(diagnostics.get("converged", False)),
        "strict_converged": strict,
        "finite_final_state": finite,
        "nonfinite_trajectory": not (
            np.all(np.isfinite(u_history))
            and np.all(np.isfinite(n_history))
            and np.all(np.isfinite(du_history))
        ),
        "break_reason": str(diagnostics.get("break_reason", "")),
        "nn_calls": int(scalar(diagnostics.get("nn_calls"), -1)),
        "traditional_calls": int(
            scalar(diagnostics.get("traditional_calls"), -1)
        ),
        "gummel_time_sec": scalar(diagnostics.get("gummel_time_sec")),
        "total_time_sec": scalar(data.get("total_time_sec")),
        "endpoint_u_rel_l2": relative_l2(u, reference["u"]),
        "endpoint_n_rel_l2": relative_l2(n_final, reference["n"]),
        "endpoint_current_rel_error": current_error,
    }


def nanmedian(values: pd.Series) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else float("nan")


def finite_quantile(values: pd.Series, quantile: float) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.quantile(finite, quantile)) if finite.size else float("nan")


def summarize(frame: pd.DataFrame, ef: float | str = "") -> dict[str, Any]:
    return {
        "ef": ef,
        "cases": int(len(frame)),
        "strict_converged_cases": int(frame["strict_converged"].sum()),
        "finite_final_cases": int(frame["finite_final_state"].sum()),
        "nonfinite_trajectory_cases": int(frame["nonfinite_trajectory"].sum()),
        "checkpoint_match_cases": int(
            frame["checkpoint_matches_expected"].sum()
        ),
        "uniform_1e6_tolerance_cases": int(
            np.isclose(frame["tolerance"].astype(float), 1e-6).sum()
        ),
        "converged_within_2001_cases": int(
            (frame["strict_converged"] & (frame["iterations"] <= 2001)).sum()
        ),
        "median_iterations": nanmedian(frame["iterations"]),
        "max_iterations": int(frame["iterations"].max()),
        "median_final_residual": nanmedian(frame["final_residual"]),
        "median_gummel_time_sec": nanmedian(frame["gummel_time_sec"]),
        "median_total_time_sec": nanmedian(frame["total_time_sec"]),
        "median_endpoint_u_rel_l2": nanmedian(frame["endpoint_u_rel_l2"]),
        "median_endpoint_n_rel_l2": nanmedian(frame["endpoint_n_rel_l2"]),
        "median_endpoint_current_rel_error": nanmedian(
            frame["endpoint_current_rel_error"]
        ),
        "q1_endpoint_u_rel_l2": finite_quantile(frame["endpoint_u_rel_l2"], 0.25),
        "q3_endpoint_u_rel_l2": finite_quantile(frame["endpoint_u_rel_l2"], 0.75),
    }


def save_figures(
    new_frame: pd.DataFrame,
    old_frame: pd.DataFrame,
) -> None:
    ef_values = sorted(new_frame["ef"].unique())
    new_finite = [
        new_frame[new_frame["ef"] == ef]["finite_final_state"].mean()
        for ef in ef_values
    ]
    old_finite = [
        old_frame[old_frame["ef"] == ef]["finite_final_state"].mean()
        for ef in ef_values
    ]
    x = np.arange(len(ef_values))
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    width = 0.36
    ax.bar(
        x - width / 2,
        old_finite,
        width,
        label="Mixed tolerance (1e-5 at zero bias)",
        color="#CC6677",
    )
    ax.bar(
        x + width / 2,
        new_finite,
        width,
        label="Uniform 1e-6 tolerance",
        color="#4477AA",
    )
    ax.set_xticks(x, [f"{value:.3f}" for value in ef_values])
    ax.set_xlabel("$E_f$")
    ax.set_ylabel("Finite final-state fraction")
    ax.set_ylim(0, 1.08)
    ax.set_title("MLP pure-operator tolerance comparison")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    fig.savefig(FIGURES / "mlp_uniform_1e6_finite_rate_by_ef.png", dpi=220)
    fig.savefig(FIGURES / "mlp_uniform_1e6_finite_rate_by_ef.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)
    for axis, column, ylabel in (
        (axes[0], "endpoint_u_rel_l2", "Endpoint potential RelL2"),
        (axes[1], "endpoint_n_rel_l2", "Endpoint density RelL2"),
    ):
        data = [
            new_frame.loc[
                (new_frame["ef"] == ef)
                & np.isfinite(new_frame[column].astype(float)),
                column,
            ].to_numpy(dtype=float)
            for ef in ef_values
        ]
        axis.boxplot(data, tick_labels=[f"{ef:.3f}" for ef in ef_values])
        axis.set_yscale("log")
        axis.set_xlabel("$E_f$")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.22)
    fig.suptitle("Uniform-1e-6 MLP endpoint error against traditional reference")
    fig.savefig(FIGURES / "mlp_uniform_1e6_endpoint_error_by_ef.png", dpi=220)
    fig.savefig(FIGURES / "mlp_uniform_1e6_endpoint_error_by_ef.pdf")
    plt.close(fig)


def main() -> int:
    for path in (TABLES, FIGURES, REPORTS, ENVIRONMENT):
        path.mkdir(parents=True, exist_ok=True)
    new_paths = discover(RAW)
    old_paths = discover(MIXED_TOLERANCE)
    traditional_paths = discover(TRADITIONAL)
    expected_keys = {
        (round(ef, 6), bias)
        for ef in (0.023953, 0.067097, 0.098348, 0.123456)
        for bias in range(1, 37)
    }
    if set(new_paths) != expected_keys:
        raise RuntimeError(
            f"Uniform-1e-6 key mismatch: missing={sorted(expected_keys-set(new_paths))}, "
            f"extra={sorted(set(new_paths)-expected_keys)}"
        )
    if not expected_keys.issubset(old_paths) or not expected_keys.issubset(
        traditional_paths
    ):
        raise RuntimeError("Mixed-tolerance or traditional reference grid incomplete")

    references = {
        key: load_reference(traditional_paths[key]) for key in sorted(expected_keys)
    }
    new_rows = [
        load_case(new_paths[key], references[key], EXPECTED_SHA)
        for key in sorted(expected_keys)
    ]
    old_rows = [
        load_case(old_paths[key], references[key], None)
        for key in sorted(expected_keys)
    ]
    new_frame = pd.DataFrame(new_rows).sort_values(["ef", "bias_index"])
    old_frame = pd.DataFrame(old_rows).sort_values(["ef", "bias_index"])
    new_frame.to_csv(TABLES / "mlp_uniform_1e6_case_detail.csv", index=False, encoding="utf-8-sig")

    overall = pd.DataFrame([summarize(new_frame)])
    by_ef = pd.DataFrame(
        [
            summarize(new_frame[new_frame["ef"] == ef], ef)
            for ef in sorted(new_frame["ef"].unique())
        ]
    )
    overall.to_csv(TABLES / "mlp_uniform_1e6_summary.csv", index=False, encoding="utf-8-sig")
    by_ef.to_csv(TABLES / "mlp_uniform_1e6_by_ef.csv", index=False, encoding="utf-8-sig")

    comparison = new_frame[
        [
            "ef",
            "bias_index",
            "bias_voltage",
            "strict_converged",
            "finite_final_state",
            "iterations",
            "final_residual",
            "endpoint_u_rel_l2",
            "endpoint_n_rel_l2",
            "endpoint_current_rel_error",
        ]
    ].merge(
        old_frame[
            [
                "ef",
                "bias_index",
                "strict_converged",
                "finite_final_state",
                "iterations",
                "final_residual",
                "endpoint_u_rel_l2",
                "endpoint_n_rel_l2",
                "endpoint_current_rel_error",
            ]
        ],
        on=["ef", "bias_index"],
        suffixes=("_uniform_1e6", "_mixed_tolerance"),
        validate="one_to_one",
    )
    comparison["finite_state_changed"] = (
        comparison["finite_final_state_uniform_1e6"]
        != comparison["finite_final_state_mixed_tolerance"]
    )
    comparison["strict_convergence_changed"] = (
        comparison["strict_converged_uniform_1e6"]
        != comparison["strict_converged_mixed_tolerance"]
    )
    comparison.to_csv(
        TABLES / "mlp_uniform_1e6_comparison_to_mixed_tolerance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_figures(new_frame, old_frame)

    environment = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    (ENVIRONMENT / "environment.json").write_text(
        json.dumps(environment, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "run_id": "MLP_PURE_UNIFORM_1E6_20260803",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_sha256": EXPECTED_SHA,
        "formal_cases": len(new_frame),
        "matlab_batches": 1,
        "training_runs": 0,
        "smoke_predictions": 0,
        "solver_tolerance": 1e-6,
        "max_updates": 20001,
    }
    (REPORTS / "mlp_uniform_1e6_run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# MLP pure-operator uniform-1e-6 report",
        "",
        "## Status",
        "",
        f"- Formal cases: {len(new_frame)}/144.",
        f"- Checkpoint hash matches: {int(new_frame['checkpoint_matches_expected'].sum())}/144.",
        f"- Finite final states: {int(new_frame['finite_final_state'].sum())}/144.",
        f"- Strict convergence: {int(new_frame['strict_converged'].sum())}/144.",
        f"- Files recording tolerance 1e-6: {int(np.isclose(new_frame['tolerance'].astype(float), 1e-6).sum())}/144.",
        f"- Strict convergence within 2001 updates: {int((new_frame['strict_converged'] & (new_frame['iterations'] <= 2001)).sum())}/144.",
        f"- Maximum actual updates: {int(new_frame['iterations'].max())}.",
        f"- Non-finite trajectories: {int(new_frame['nonfinite_trajectory'].sum())}/144.",
        "- Training runs: 0.",
        "- MATLAB batches: 1.",
        "",
        "## Results by Ef",
        "",
        "| Ef | finite | strict | non-finite trajectory | median iterations | median U RelL2 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in by_ef.to_dict("records"):
        lines.append(
            f"| {row['ef']:.6f} | {row['finite_final_cases']}/36 | "
            f"{row['strict_converged_cases']}/36 | "
            f"{row['nonfinite_trajectory_cases']}/36 | "
            f"{row['median_iterations']:.3g} | "
            f"{row['median_endpoint_u_rel_l2']:.4g} |"
        )
    changed_finite = int(comparison["finite_state_changed"].sum())
    changed_strict = int(comparison["strict_convergence_changed"].sum())
    lines.extend(
        [
            "",
            "## Comparison with the previous mixed-tolerance run",
            "",
            f"- Cases with changed finite-state outcome: {changed_finite}/144.",
            f"- Cases with changed strict-convergence outcome: {changed_strict}/144.",
            "- Both runs use the same offline-best MLP checkpoint and continuation path. "
            "Only the four zero-bias stopping tolerances differ.",
            "",
            "## Interpretation limit",
            "",
            "This rerun standardizes the numerical stopping rule. It does not by itself "
            "prove a convergence theorem or explain density-to-potential error transfer.",
        ]
    )
    (REPORTS / "mlp_uniform_1e6_report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(
        {
            "cases": len(new_frame),
            "finite": int(new_frame["finite_final_state"].sum()),
            "strict": int(new_frame["strict_converged"].sum()),
            "checkpoint_matches": int(
                new_frame["checkpoint_matches_expected"].sum()
            ),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
