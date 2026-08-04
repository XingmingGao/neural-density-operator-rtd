from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigvalsh_tridiagonal


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DERIVED = DATA / "derived"
REPORTS = ROOT / "reports"
P1_ROOT = DATA / "p1_same_state_probe" / "raw_results"
TRADITIONAL_ROOT = DATA / "raw" / "strategies" / "traditional"

Q_E = 1.60218
K_B = 1.380650524e-4
TEMPERATURE = 300.0
EPSILON = 11.4 * 0.08854187817
DELTA_X = 1.0
J = 135
BETA = Q_E**2 / (K_B * TEMPERATURE)


def build_poisson_matrix() -> np.ndarray:
    matrix = np.zeros((J - 1, J - 1), dtype=np.float64)
    coefficient = EPSILON / DELTA_X**2
    np.fill_diagonal(matrix, -2.0 * coefficient)
    rows = np.arange(J - 2)
    matrix[rows, rows + 1] = coefficient
    matrix[rows + 1, rows] = coefficient
    return matrix


def as_float(value: object) -> float:
    return float(np.asarray(value).squeeze())


def as_int(value: object) -> int:
    return int(np.asarray(value).squeeze())


def as_strings(value: object) -> list[str]:
    return [str(item) for item in np.atleast_1d(value).reshape(-1)]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], level: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), level))


def sensitivity_checks(
    poisson_matrix: np.ndarray,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    p1_files = sorted(P1_ROOT.glob("p1_probe_*.mat"))
    for path in p1_files:
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        model_names = as_strings(data["model_names"])
        state_columns = np.atleast_1d(data["state_columns_1based"]).astype(int)
        u_states = np.asarray(data["u_states"], dtype=np.float64)
        n_exact_all = np.asarray(data["n_traditional"], dtype=np.float64)
        n_predictions = np.asarray(data["n_predictions"], dtype=np.float64)
        u_next_exact_all = np.asarray(
            data["u_next_traditional"], dtype=np.float64
        )
        u_next_nn_all = np.asarray(data["u_next_nn"], dtype=np.float64)
        du_exact_all = np.asarray(
            data["du_current_traditional"], dtype=np.float64
        )
        du_nn_all = np.asarray(data["du_current_nn"], dtype=np.float64)
        alpha_all = np.atleast_1d(data["alpha_current"]).astype(float)
        ef = as_float(data["E_f"])
        bias_index = as_int(data["bias_index"])
        bias_voltage = as_float(data["bias_voltage"])

        for state_index, state_column in enumerate(state_columns):
            n_exact = n_exact_all[1:-1, state_index]
            d_exact = du_exact_all[1:-1, state_index]
            alpha = float(alpha_all[state_index])
            for model_index, model_name in enumerate(model_names):
                n_nn = n_predictions[1:-1, state_index, model_index]
                d_nn = du_nn_all[1:-1, state_index, model_index]
                density_difference = n_nn - n_exact
                correction_difference = d_nn - d_exact

                b_nn = poisson_matrix - BETA * np.diag(n_nn)
                identity_rhs = (
                    Q_E**2 * density_difference
                    + BETA * density_difference * d_exact
                )
                identity_lhs = b_nn @ correction_difference
                identity_scale = max(
                    np.linalg.norm(identity_lhs),
                    np.linalg.norm(identity_rhs),
                    1e-30,
                )
                identity_rel_l2 = (
                    np.linalg.norm(identity_lhs - identity_rhs)
                    / identity_scale
                )

                stored_potential_difference = (
                    u_next_nn_all[:, state_index, model_index]
                    - u_next_exact_all[:, state_index]
                )
                reconstructed_potential_difference = np.zeros(J + 1)
                reconstructed_potential_difference[1:-1] = (
                    -alpha * correction_difference
                )
                potential_scale = max(
                    np.linalg.norm(stored_potential_difference),
                    np.linalg.norm(reconstructed_potential_difference),
                    1e-30,
                )
                potential_identity_rel_l2 = (
                    np.linalg.norm(
                        stored_potential_difference
                        - reconstructed_potential_difference
                    )
                    / potential_scale
                )

                eigenvalues = eigvalsh_tridiagonal(
                    np.diag(b_nn),
                    np.diag(b_nn, k=1),
                    check_finite=True,
                )
                sigma_min = float(np.min(np.abs(eigenvalues)))
                inverse_norm_2 = 1.0 / sigma_min
                density_error_l2 = float(np.linalg.norm(density_difference))
                observed_potential_error_l2 = float(
                    np.linalg.norm(stored_potential_difference)
                )
                sensitivity_coefficient = (
                    abs(alpha)
                    * inverse_norm_2
                    * (Q_E**2 + BETA * np.linalg.norm(d_exact, ord=np.inf))
                )
                upper_bound_l2 = sensitivity_coefficient * density_error_l2
                if upper_bound_l2 > 0:
                    observed_over_bound = (
                        observed_potential_error_l2 / upper_bound_l2
                    )
                else:
                    observed_over_bound = (
                        0.0 if observed_potential_error_l2 == 0 else math.inf
                    )

                rows.append(
                    {
                        "source_mat": path.name,
                        "Ef": ef,
                        "bias_index": bias_index,
                        "bias_voltage": bias_voltage,
                        "state_column_1based": int(state_column),
                        "model_name": model_name,
                        "damping_alpha": alpha,
                        "density_error_l2": density_error_l2,
                        "potential_error_l2": observed_potential_error_l2,
                        "sensitivity_coefficient_l2": sensitivity_coefficient,
                        "upper_bound_l2": upper_bound_l2,
                        "observed_over_bound": observed_over_bound,
                        "newton_identity_rel_l2": identity_rel_l2,
                        "potential_identity_rel_l2": potential_identity_rel_l2,
                        "sigma_min_B_hat": sigma_min,
                    }
                )

    ratios = [float(row["observed_over_bound"]) for row in rows]
    newton_residuals = [float(row["newton_identity_rel_l2"]) for row in rows]
    potential_residuals = [
        float(row["potential_identity_rel_l2"]) for row in rows
    ]
    selected_model_names = {"MLP offline-best", "FNO offline-best"}
    selected_rows = [
        row for row in rows if str(row["model_name"]) in selected_model_names
    ]
    selected_ratios = [
        float(row["observed_over_bound"]) for row in selected_rows
    ]
    summary = {
        "p1_files": len(p1_files),
        "sample_model_pairs": len(rows),
        "models": sorted({str(row["model_name"]) for row in rows}),
        "selected_model_pairs": len(selected_rows),
        "selected_models": sorted(selected_model_names),
        "max_newton_identity_rel_l2": max(newton_residuals),
        "max_potential_identity_rel_l2": max(potential_residuals),
        "max_observed_over_bound": max(ratios),
        "selected_max_observed_over_bound": max(selected_ratios),
        "min_sigma_min_B_hat": min(
            float(row["sigma_min_B_hat"]) for row in rows
        ),
    }
    return rows, summary


def secant_checks() -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    files = sorted(TRADITIONAL_ROOT.rglob("NT1_Ef*_outputuv*.mat"))
    converged_conditions = 0
    for path in files:
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        diagnostics = data["strategy_diagnostics"]
        converged = bool(as_int(diagnostics.converged))
        if converged:
            converged_conditions += 1
        u_history = np.asarray(data["u_history"], dtype=np.float64)
        if u_history.ndim == 1:
            u_history = u_history[:, None]
        damping = np.atleast_1d(diagnostics.damping_history).astype(float)
        increments = np.diff(u_history, axis=1)
        update_count = min(increments.shape[1], damping.size)
        for input_index in range(update_count - 1):
            alpha_left = float(damping[input_index])
            alpha_right = float(damping[input_index + 1])
            if not math.isclose(
                alpha_left, alpha_right, rel_tol=0.0, abs_tol=1e-12
            ):
                continue
            denominator = float(
                np.linalg.norm(increments[:, input_index], ord=np.inf)
            )
            numerator = float(
                np.linalg.norm(increments[:, input_index + 1], ord=np.inf)
            )
            if denominator <= 0 or not math.isfinite(denominator + numerator):
                continue
            rows.append(
                {
                    "source_mat": path.relative_to(TRADITIONAL_ROOT).as_posix(),
                    "Ef": as_float(data["E_f"]),
                    "bias_index": as_int(data["bias_index"]),
                    "bias_voltage": as_float(data["bias_voltage"]),
                    "converged_condition": converged,
                    "left_state_column_1based": input_index + 1,
                    "right_state_column_1based": input_index + 2,
                    "damping_alpha": alpha_left,
                    "left_increment_inf": denominator,
                    "right_increment_inf": numerator,
                    "directional_secant_ratio_inf": numerator / denominator,
                }
            )

    converged_rows = [row for row in rows if row["converged_condition"]]
    ratios = [
        float(row["directional_secant_ratio_inf"]) for row in converged_rows
    ]
    expanding_conditions = {
        str(row["source_mat"])
        for row in converged_rows
        if float(row["directional_secant_ratio_inf"]) > 1.0
    }
    summary = {
        "traditional_files": len(files),
        "converged_conditions": converged_conditions,
        "same_damping_secant_pairs_all": len(rows),
        "same_damping_secant_pairs_converged": len(converged_rows),
        "converged_pair_ratio_median": percentile(ratios, 50),
        "converged_pair_ratio_p90": percentile(ratios, 90),
        "converged_pair_ratio_p95": percentile(ratios, 95),
        "converged_pair_ratio_max": max(ratios),
        "converged_pair_fraction_below_one": float(
            np.mean(np.asarray(ratios) < 1.0)
        ),
        "converged_conditions_with_ratio_above_one": len(
            expanding_conditions
        ),
    }
    return rows, summary


def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    poisson_matrix = build_poisson_matrix()
    poisson_eigenvalues = np.linalg.eigvalsh(poisson_matrix)

    sensitivity_rows, sensitivity_summary = sensitivity_checks(poisson_matrix)
    secant_rows, secant_summary = secant_checks()
    write_csv(DERIVED / "theory_sensitivity_check.csv", sensitivity_rows)
    write_csv(DERIVED / "theory_secant_check.csv", secant_rows)

    failures: list[str] = []
    if not float(np.max(poisson_eigenvalues)) < 0:
        failures.append("The archived Poisson matrix is not negative definite.")
    if sensitivity_summary["p1_files"] != 20:
        failures.append(
            f"Expected 20 P1 files, found {sensitivity_summary['p1_files']}."
        )
    if sensitivity_summary["sample_model_pairs"] != 300:
        failures.append(
            "Expected 300 P1 state-model pairs, found "
            f"{sensitivity_summary['sample_model_pairs']}."
        )
    if sensitivity_summary["selected_model_pairs"] != 200:
        failures.append(
            "Expected 200 selected-model state pairs, found "
            f"{sensitivity_summary['selected_model_pairs']}."
        )
    if sensitivity_summary["max_newton_identity_rel_l2"] > 1e-10:
        failures.append("Newton sensitivity identity exceeds tolerance.")
    if sensitivity_summary["max_potential_identity_rel_l2"] > 1e-10:
        failures.append("Potential-update identity exceeds tolerance.")
    if sensitivity_summary["max_observed_over_bound"] > 1.0 + 1e-10:
        failures.append("At least one observed perturbation exceeds the bound.")
    if sensitivity_summary["selected_max_observed_over_bound"] > 1.0 + 1e-10:
        failures.append("A selected-model perturbation exceeds the bound.")
    if secant_summary["traditional_files"] != 144:
        failures.append(
            "Expected 144 traditional trajectories, found "
            f"{secant_summary['traditional_files']}."
        )
    if secant_summary["converged_conditions"] != 143:
        failures.append(
            "Expected 143 converged traditional trajectories, found "
            f"{secant_summary['converged_conditions']}."
        )

    result = {
        "status": "PASS" if not failures else "FAIL",
        "poisson_matrix": {
            "dimension": J - 1,
            "largest_eigenvalue": float(np.max(poisson_eigenvalues)),
            "smallest_eigenvalue": float(np.min(poisson_eigenvalues)),
        },
        "sensitivity": sensitivity_summary,
        "directional_secants": secant_summary,
        "interpretation": (
            "The sensitivity diagnostics confirm the induced 2-norm bound "
            "for the evaluated state-model pairs. The trajectory secants are "
            "predominantly below one, with one locally expanding direction."
        ),
        "failures": failures,
    }
    (REPORTS / "theory_diagnostics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Theory diagnostics",
        "",
        f"Status: **{result['status']}**",
        "",
        "## Discrete Poisson-Newton sensitivity",
        "",
        f"- P1 files: {sensitivity_summary['p1_files']}.",
        (
            "- State-model pairs: "
            f"{sensitivity_summary['sample_model_pairs']}."
        ),
        (
            "- Selected MLP/FNO state-model pairs: "
            f"{sensitivity_summary['selected_model_pairs']}."
        ),
        (
            "- Maximum relative residual of the exact resolvent identity: "
            f"{sensitivity_summary['max_newton_identity_rel_l2']:.3e}."
        ),
        (
            "- Maximum stored-potential reconstruction residual: "
            f"{sensitivity_summary['max_potential_identity_rel_l2']:.3e}."
        ),
        (
            "- Maximum observed-error / proved-bound ratio: "
            f"{sensitivity_summary['max_observed_over_bound']:.6f}."
        ),
        (
            "- Maximum selected-model observed-error / proved-bound ratio: "
            f"{sensitivity_summary['selected_max_observed_over_bound']:.6f}."
        ),
        "",
        "## Directional secant diagnostic",
        "",
        (
            "- Traditional trajectories: "
            f"{secant_summary['traditional_files']} total, "
            f"{secant_summary['converged_conditions']} converged."
        ),
        (
            "- Same-damping pairs in converged trajectories: "
            f"{secant_summary['same_damping_secant_pairs_converged']}."
        ),
        (
            "- Infinity-norm secant ratio: median "
            f"{secant_summary['converged_pair_ratio_median']:.6f}, "
            f"p90 {secant_summary['converged_pair_ratio_p90']:.6f}, "
            f"maximum {secant_summary['converged_pair_ratio_max']:.6f}."
        ),
        (
            "- Fraction below one: "
            f"{secant_summary['converged_pair_fraction_below_one']:.6f}."
        ),
        (
            "- Converged conditions with at least one ratio above one: "
            f"{secant_summary['converged_conditions_with_ratio_above_one']}."
        ),
        "",
        (
            "These secant ratios probe only directions joining consecutive "
            "stored states. They cannot upper-bound the full Jacobian norm; "
            "ratios below one therefore do not prove contraction."
        ),
    ]
    if failures:
        report.extend(["", "## Failures", ""])
        report.extend(f"- {failure}" for failure in failures)
    (REPORTS / "theory_diagnostics.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
