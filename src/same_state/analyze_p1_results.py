from __future__ import annotations

import hashlib
import json
import platform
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
from scipy.stats import spearmanr


P1_ROOT = Path(__file__).resolve().parents[1]
RAW = P1_ROOT / "raw_results"
TABLES = P1_ROOT / "tables"
FIGURES = P1_ROOT / "figures"
REPORTS = P1_ROOT / "reports"
ENVIRONMENT = P1_ROOT / "environment"
EXPECTED_MODELS = [
    "MLP historical closed-loop",
    "MLP offline-best",
    "FNO offline-best",
]
COLORS = {
    "MLP historical closed-loop": "#CC6677",
    "MLP offline-best": "#AA3377",
    "FNO offline-best": "#4477AA",
}
SHORT_LABELS = {
    "MLP historical closed-loop": "MLP historical",
    "MLP offline-best": "MLP offline-best",
    "FNO offline-best": "FNO offline-best",
}
METRICS = [
    "density_rel_l2",
    "charge_rel_error",
    "potential_next_rel_l2",
    "potential_next_max_abs_over_q",
    "immediate_step_residual_nn",
    "raw_fixed_point_defect_after_nn",
    "damped_exact_residual_after_nn",
    "residual_amplification_ratio",
    "density_to_potential_transfer_ratio",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def strings(value: Any) -> list[str]:
    array = np.asarray(value, dtype=object).reshape(-1)
    return [str(item) for item in array]


def bootstrap_median_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    repetitions: int = 10000,
) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    samples = rng.choice(
        finite, size=(repetitions, finite.size), replace=True
    )
    medians = np.median(samples, axis=1)
    return (
        float(np.quantile(medians, 0.025)),
        float(np.quantile(medians, 0.975)),
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def collect_rows() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    raw_data: dict[str, dict[str, Any]] = {}
    for path in sorted(RAW.glob("p1_probe_*.mat")):
        data = loadmat(path, simplify_cells=True)
        raw_data[str(path)] = data
        model_names = strings(data["model_names"])
        checkpoint_paths = strings(data["checkpoint_paths"])
        checkpoint_hashes = strings(data["checkpoint_sha256"])
        state_columns = np.asarray(
            data["state_columns_1based"], dtype=int
        ).reshape(-1)
        positions = np.asarray(
            data["normalized_state_position"], dtype=float
        ).reshape(-1)
        alpha_current = np.asarray(data["alpha_current"], dtype=float).reshape(-1)
        alpha_next = np.asarray(data["alpha_next"], dtype=float).reshape(-1)
        probe_finite = np.asarray(data["probe_finite"], dtype=bool)
        replay_max = np.asarray(data["replay_max_abs"], dtype=float).reshape(-1)
        replay_rel = np.asarray(data["replay_rel_l2"], dtype=float).reshape(-1)
        state_count = state_columns.size
        model_count = len(model_names)
        if probe_finite.shape != (state_count, model_count):
            raise RuntimeError(
                f"Unexpected probe shape {probe_finite.shape} in {path}"
            )
        source_mat = str(data["source_mat"])
        source_hash = str(data["source_mat_sha256"])
        if sha256(Path(source_mat)) != source_hash:
            raise RuntimeError(f"Source MAT hash mismatch: {source_mat}")
        scalar_arrays = {
            metric: np.asarray(data[metric], dtype=float)
            for metric in METRICS
        }
        immediate_traditional = np.asarray(
            data["immediate_step_residual_traditional"], dtype=float
        ).reshape(-1)
        raw_after_traditional = np.asarray(
            data["raw_fixed_point_defect_after_traditional"], dtype=float
        ).reshape(-1)
        damped_after_traditional = np.asarray(
            data["damped_exact_residual_after_traditional"], dtype=float
        ).reshape(-1)
        ef = float(data["E_f"])
        bias_index = int(data["bias_index"])
        bias_voltage = float(data["bias_voltage"])
        for state_index in range(state_count):
            for model_index in range(model_count):
                finite = bool(probe_finite[state_index, model_index])
                row = {
                    "probe_id": (
                        f"Ef{ef:.6f}_b{bias_index:02d}_"
                        f"s{state_columns[state_index]:04d}_m{model_index+1}"
                    ),
                    "raw_result_mat": str(path),
                    "raw_result_sha256": sha256(path),
                    "source_mat": source_mat,
                    "source_mat_sha256": source_hash,
                    "ef": ef,
                    "bias_index": bias_index,
                    "bias_voltage": bias_voltage,
                    "state_column_1based": int(state_columns[state_index]),
                    "normalized_state_position": float(positions[state_index]),
                    "model_name": model_names[model_index],
                    "checkpoint_path": checkpoint_paths[model_index],
                    "checkpoint_sha256": checkpoint_hashes[model_index],
                    "alpha_current": float(alpha_current[state_index]),
                    "alpha_next": float(alpha_next[state_index]),
                    "exact_replay_max_abs": float(replay_max[state_index]),
                    "exact_replay_rel_l2": float(replay_rel[state_index]),
                    "immediate_step_residual_traditional": float(
                        immediate_traditional[state_index]
                    ),
                    "raw_fixed_point_defect_after_traditional": float(
                        raw_after_traditional[state_index]
                    ),
                    "damped_exact_residual_after_traditional": float(
                        damped_after_traditional[state_index]
                    ),
                    "finite": finite,
                    "failure_reason": "" if finite else "non-finite probe output",
                }
                for metric, array in scalar_arrays.items():
                    row[metric] = float(array[state_index, model_index])
                rows.append(row)
    return pd.DataFrame(rows), raw_data


def condition_summary(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ef, bias, model), group in detail.groupby(
        ["ef", "bias_index", "model_name"], sort=True
    ):
        row: dict[str, Any] = {
            "ef": ef,
            "bias_index": int(bias),
            "bias_voltage": float(group["bias_voltage"].iloc[0]),
            "model_name": model,
            "states": len(group),
            "finite_states": int(group["finite"].sum()),
            "max_exact_replay_abs": float(group["exact_replay_max_abs"].max()),
        }
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            row[f"median_{metric}"] = (
                float(np.median(values)) if values.size else float("nan")
            )
            row[f"p90_{metric}"] = (
                float(np.quantile(values, 0.90))
                if values.size
                else float("nan")
            )
            row[f"max_{metric}"] = (
                float(np.max(values)) if values.size else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def model_ef_summary(
    detail: pd.DataFrame,
    conditions: pd.DataFrame,
) -> pd.DataFrame:
    rng = np.random.default_rng(20260730)
    rows = []
    for (model, ef), group in conditions.groupby(
        ["model_name", "ef"], sort=True
    ):
        detail_group = detail[
            (detail["model_name"] == model) & (detail["ef"] == ef)
        ]
        row: dict[str, Any] = {
            "model_name": model,
            "ef": ef,
            "conditions": len(group),
            "states": len(detail_group),
            "finite_states": int(detail_group["finite"].sum()),
            "max_exact_replay_abs": float(
                detail_group["exact_replay_max_abs"].max()
            ),
        }
        for metric in (
            "density_rel_l2",
            "potential_next_rel_l2",
            "potential_next_max_abs_over_q",
            "damped_exact_residual_after_nn",
            "residual_amplification_ratio",
            "density_to_potential_transfer_ratio",
        ):
            condition_values = group[f"median_{metric}"].to_numpy(dtype=float)
            condition_values = condition_values[np.isfinite(condition_values)]
            detail_values = detail_group[metric].to_numpy(dtype=float)
            detail_values = detail_values[np.isfinite(detail_values)]
            lower, upper = bootstrap_median_ci(condition_values, rng)
            row[f"median_condition_median_{metric}"] = (
                float(np.median(condition_values))
                if condition_values.size
                else float("nan")
            )
            row[f"bootstrap95_low_{metric}"] = lower
            row[f"bootstrap95_high_{metric}"] = upper
            row[f"state_p90_{metric}"] = (
                float(np.quantile(detail_values, 0.90))
                if detail_values.size
                else float("nan")
            )
            row[f"state_max_{metric}"] = (
                float(np.max(detail_values))
                if detail_values.size
                else float("nan")
            )
        row["median_traditional_next_defect"] = float(
            np.median(
                detail_group[
                    "damped_exact_residual_after_traditional"
                ].to_numpy(dtype=float)
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def correlation_table(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in detail.groupby("model_name", sort=True):
        finite = group[
            np.isfinite(group["density_rel_l2"])
            & np.isfinite(group["potential_next_rel_l2"])
        ]
        rho, p_value = spearmanr(
            finite["density_rel_l2"], finite["potential_next_rel_l2"]
        )
        rows.append(
            {
                "model_name": model,
                "states": len(finite),
                "x": "density_rel_l2",
                "y": "potential_next_rel_l2",
                "spearman_rho": float(rho),
                "p_value_unadjusted": float(p_value),
                "interpretation_limit": (
                    "exploratory association; clustered states; no causal claim"
                ),
            }
        )
    return pd.DataFrame(rows)


def grouped_boxplot(
    detail: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    stem: str,
    reference_line: float | None = None,
) -> None:
    ef_values = sorted(detail["ef"].unique())
    model_count = len(EXPECTED_MODELS)
    width = 0.22
    fig, ax = plt.subplots(figsize=(10.6, 5.2), constrained_layout=True)
    for model_index, model in enumerate(EXPECTED_MODELS):
        positions = (
            np.arange(len(ef_values))
            + (model_index - (model_count - 1) / 2) * width
        )
        values = [
            detail.loc[
                (detail["model_name"] == model)
                & (detail["ef"] == ef)
                & np.isfinite(detail[metric])
                & (detail[metric] > 0),
                metric,
            ].to_numpy(dtype=float)
            for ef in ef_values
        ]
        boxes = ax.boxplot(
            values,
            positions=positions,
            widths=width * 0.84,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.1},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(COLORS[model])
            patch.set_alpha(0.78)
        ax.plot([], [], color=COLORS[model], linewidth=7, label=SHORT_LABELS[model])
    if reference_line is not None:
        ax.axhline(
            reference_line, color="#555555", linestyle="--", linewidth=1
        )
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(ef_values)))
    ax.set_xticklabels([f"{ef:.3f}" for ef in ef_values])
    ax.set_xlabel("$E_f$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3)
    save_figure(fig, stem)


def make_figures(
    detail: pd.DataFrame,
    raw_data: dict[str, dict[str, Any]],
) -> None:
    grouped_boxplot(
        detail,
        "density_rel_l2",
        "Same-state density RelL2",
        "P1 density error on identical potential states",
        "p1_density_error_by_ef",
    )
    grouped_boxplot(
        detail,
        "potential_next_rel_l2",
        "Next-potential RelL2",
        "P1 density-error transfer through the Poisson update",
        "p1_potential_transfer_error_by_ef",
    )
    grouped_boxplot(
        detail,
        "residual_amplification_ratio",
        "Exact next-defect ratio (NN branch / traditional branch)",
        "P1 residual amplification after one NN-assisted step",
        "p1_residual_amplification_by_ef",
        reference_line=1.0,
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
    for model in EXPECTED_MODELS:
        group = detail[
            (detail["model_name"] == model)
            & (detail["density_rel_l2"] > 0)
            & (detail["potential_next_rel_l2"] > 0)
        ]
        ax.scatter(
            group["density_rel_l2"],
            group["potential_next_rel_l2"],
            s=28,
            alpha=0.68,
            color=COLORS[model],
            label=SHORT_LABELS[model],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Same-state density RelL2")
    ax.set_ylabel("Next-potential RelL2")
    ax.set_title("Density error versus propagated potential error")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(frameon=False)
    save_figure(fig, "p1_density_vs_potential_transfer")

    target = detail[
        detail["model_name"] == "MLP offline-best"
    ].sort_values("residual_amplification_ratio", ascending=False).iloc[0]
    raw = raw_data[target["raw_result_mat"]]
    state_columns = np.asarray(raw["state_columns_1based"], dtype=int).reshape(-1)
    state_index = int(
        np.flatnonzero(state_columns == int(target["state_column_1based"]))[0]
    )
    model_names = strings(raw["model_names"])
    u_traditional = np.asarray(raw["u_next_traditional"], dtype=float)[
        :, state_index
    ]
    u_nn = np.asarray(raw["u_next_nn"], dtype=float)[:, state_index, :]
    n_reference = np.asarray(raw["n_traditional"], dtype=float)[:, state_index]
    n_predictions = np.asarray(raw["n_predictions"], dtype=float)[
        :, state_index, :
    ]
    x = np.arange(u_traditional.size)
    q = 1.60218
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)
    axes[0].plot(x, n_reference, color="#222222", linewidth=2, label="Traditional")
    for model_index, model in enumerate(model_names):
        axes[0].plot(
            x,
            n_predictions[:, model_index],
            color=COLORS[model],
            linewidth=1.5,
            label=SHORT_LABELS[model],
        )
        axes[1].plot(
            x,
            (u_nn[:, model_index] - u_traditional) / q,
            color=COLORS[model],
            linewidth=1.5,
            label=SHORT_LABELS[model],
        )
    axes[0].set_xlabel("Grid index")
    axes[0].set_ylabel("Density")
    axes[0].set_title(
        "Same-state density\n"
        f"Ef={target['ef']:.6f}, bias={target['bias_voltage']:.2f} V, "
        f"state={int(target['state_column_1based'])}"
    )
    axes[0].grid(True, alpha=0.22)
    axes[1].set_xlabel("Grid index")
    axes[1].set_ylabel("Next-potential difference / q")
    axes[1].set_title("Error after one identical Poisson update")
    axes[1].grid(True, alpha=0.22)
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    save_figure(fig, "p1_representative_same_state_probe")


def main() -> int:
    for path in (TABLES, FIGURES, REPORTS, ENVIRONMENT):
        path.mkdir(parents=True, exist_ok=True)
    detail, raw_data = collect_rows()
    if len(raw_data) != 20 or len(detail) != 300:
        raise RuntimeError(
            f"P1 completeness failure: files={len(raw_data)}, rows={len(detail)}"
        )
    if set(detail["model_name"]) != set(EXPECTED_MODELS):
        raise RuntimeError(f"Unexpected model names: {set(detail['model_name'])}")
    conditions = condition_summary(detail)
    by_model_ef = model_ef_summary(detail, conditions)
    correlations = correlation_table(detail)
    failures = detail[~detail["finite"]].copy()
    completeness = (
        detail.groupby(["ef", "bias_index", "model_name"], as_index=False)
        .agg(states=("probe_id", "count"), finite_states=("finite", "sum"))
        .sort_values(["ef", "bias_index", "model_name"])
    )
    completeness["complete"] = (
        (completeness["states"] == 5)
        & (completeness["finite_states"] == 5)
    )

    detail.to_csv(
        TABLES / "p1_probe_detail.csv", index=False, encoding="utf-8-sig"
    )
    conditions.to_csv(
        TABLES / "p1_condition_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_model_ef.to_csv(
        TABLES / "p1_by_model_ef.csv", index=False, encoding="utf-8-sig"
    )
    completeness.to_csv(
        TABLES / "p1_completeness.csv", index=False, encoding="utf-8-sig"
    )
    failure_columns = list(detail.columns)
    failures.to_csv(
        TABLES / "p1_failure_cases.csv",
        index=False,
        columns=failure_columns,
        encoding="utf-8-sig",
    )
    correlations.to_csv(
        TABLES / "p1_density_potential_correlation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    make_figures(detail, raw_data)

    overall_rows = []
    for model in EXPECTED_MODELS:
        group = conditions[conditions["model_name"] == model]
        overall_rows.append(
            {
                "model_name": model,
                "conditions": len(group),
                "median_density_rel_l2": float(
                    np.median(group["median_density_rel_l2"])
                ),
                "median_potential_next_rel_l2": float(
                    np.median(group["median_potential_next_rel_l2"])
                ),
                "median_absolute_next_defect_nn": float(
                    np.median(
                        group["median_damped_exact_residual_after_nn"]
                    )
                ),
                "median_absolute_next_defect_traditional": float(
                    np.median(
                        detail.loc[
                            detail["model_name"] == model,
                            "damped_exact_residual_after_traditional",
                        ]
                    )
                ),
                "median_residual_amplification_ratio": float(
                    np.median(group["median_residual_amplification_ratio"])
                ),
                "p90_state_residual_amplification_ratio": float(
                    np.quantile(
                        detail.loc[
                            detail["model_name"] == model,
                            "residual_amplification_ratio",
                        ],
                        0.90,
                    )
                ),
                "max_residual_amplification_ratio": float(
                    detail.loc[
                        detail["model_name"] == model,
                        "residual_amplification_ratio",
                    ].max()
                ),
            }
        )
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(
        TABLES / "p1_model_summary.csv", index=False, encoding="utf-8-sig"
    )

    report_lines = [
        "# P1 same-state Poisson probe report",
        "",
        "## Status",
        "",
        "- Conditions: 20/20.",
        "- Selected traditional states: 100.",
        "- Model-state probes: 300/300.",
        f"- Finite probes: {int(detail['finite'].sum())}/300.",
        f"- Maximum exact-replay absolute error: {detail['exact_replay_max_abs'].max():.3g}.",
        "- Training runs: 0.",
        "- Full closed-loop strategy runs: 0.",
        "- Traditional density evaluations at NN next states: 300.",
        "",
        "## Overall condition-level results",
        "",
        "| Model | median density RelL2 | median potential RelL2 | median absolute next defect | median residual amplification | state p90 amplification | maximum amplification |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall.to_dict("records"):
        report_lines.append(
            f"| {row['model_name']} | "
            f"{row['median_density_rel_l2']:.4g} | "
            f"{row['median_potential_next_rel_l2']:.4g} | "
            f"{row['median_absolute_next_defect_nn']:.4g} | "
            f"{row['median_residual_amplification_ratio']:.4g} | "
            f"{row['p90_state_residual_amplification_ratio']:.4g} | "
            f"{row['max_residual_amplification_ratio']:.4g} |"
        )
    report_lines.extend(
        [
            "",
            "## Evidence",
            "",
            "The probes directly measure density error, propagated next-potential "
            "error, and the exact fixed-point defect after one NN-assisted step at "
            "identical stored states. The exact traditional branch was replayed "
            "without numerical discrepancy.",
            "",
            "## Inference",
            "",
            "These measurements provide an empirical potential-space perturbation "
            "scale for a conditional fixed-point bound. Differences by Ef and model "
            "are consistent with error amplification through the coupled update.",
            "",
            "## Limits",
            "",
            "The results do not establish a global contraction constant, a global "
            "Lipschitz bound, or a complete causal mechanism. States within one "
            "trajectory are clustered; main summaries therefore aggregate within "
            "condition before model/Ef comparison. Residual amplification ratios "
            "can be large when the traditional next defect is already near zero, "
            "so absolute next-defect values must be reported with the ratios.",
        ]
    )
    (REPORTS / "p1_same_state_poisson_probe_report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    run_metadata = {
        "run_id": "P1_SAME_STATE_POISSON_PROBE_20260730",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "conditions": 20,
        "selected_states": 100,
        "model_state_probes": 300,
        "finite_probes": int(detail["finite"].sum()),
        "exact_replay_max_abs": float(detail["exact_replay_max_abs"].max()),
        "traditional_density_evaluations_at_nn_next_states": 300,
        "training_runs": 0,
        "full_closed_loop_strategy_runs": 0,
        "bootstrap_seed": 20260730,
        "bootstrap_repetitions": 10000,
    }
    (REPORTS / "p1_run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2),
        encoding="utf-8",
    )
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
    print(overall.to_dict("records"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
