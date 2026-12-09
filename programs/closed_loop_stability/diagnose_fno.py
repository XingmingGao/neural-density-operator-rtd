"""Read-only local stability experiment on existing FNO endpoints.

Requires --run to perform inference. --check-inputs performs no inference.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def completion_status(rows):
    if not rows or any(row["status"] == "failed" for row in rows):
        return "failed", 1
    if any(row["status"] == "review_required" for row in rows):
        return "review_required", 2
    return "complete", 0


def selected_cases(config, case_args=None, full_grid=False):
    if case_args:
        pairs = []
        for item in case_args:
            ef, index = item.split(":")
            pair = (float(ef), int(index))
            if pair[0] not in config["ef_values"] or not 1 <= pair[1] <= 36:
                raise ValueError(f"Unknown case {item}; use the four configured Ef levels and indices 1..36")
            pairs.append(pair)
    else:
        indices = range(1, 37) if full_grid else config["bias_indices"]
        pairs = [(ef, index) for ef in config["ef_values"] for index in indices]
    if len(set(pairs)) != len(pairs) or not pairs:
        raise ValueError("Empty or duplicate case selection")
    return [{"case": f"Ef{ef:.6f}_b{index:02d}", "ef_parameter": ef, "bias_index": index,
             "filename": f"NT1_Ef{ef:.6f}_outputuv{index}.mat"} for ef, index in pairs]


def validate_config(config):
    import math
    if config["schema_version"] != 1:
        raise ValueError("Unsupported config schema")
    p = config["physics"]
    for key in ("q", "k_b", "temperature", "epsilon_0", "epsilon_r", "dx", "alpha"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"Invalid physical constant {key}")
    if p["n_points"] != 136 or p["alpha"] != 0.5:
        raise ValueError("This experiment targets the 136-node terminal alpha=0.5 map")
    for key in ("radii_u_over_q", "fd_steps_u_over_q"):
        if not config[key] or any(not math.isfinite(x) or x <= 0 for x in config[key]):
            raise ValueError(f"Invalid {key}")
    if config["random_directions"] < 1:
        raise ValueError("At least one random direction is required")


def check_inputs(root, config, cases):
    records = root / config["records"]
    expected = {records / name: digest for name, digest in config["source_sha256"].items()}
    expected[root / config["checkpoint"]] = config["checkpoint_sha256"]
    files = []
    for path, digest in expected.items():
        actual = sha256(path)
        if actual != digest.upper():
            raise ValueError(f"Source/checkpoint changed: {path}. Reconcile the config before running.")
        files.append({"path": path.relative_to(root).as_posix(), "sha256": actual})
    for case in cases:
        path = records / case["filename"]
        files.append({"path": path.relative_to(root).as_posix(), "sha256": sha256(path)})
    return files


def load_case(path, case, physics):
    import numpy as np
    from scipy.io import loadmat

    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    for key in ("u", "NX", "u_history", "n_history", "du_history"):
        array = np.asarray(data[key])
        if np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError(f"Non-real or non-finite {key}")
    u = np.asarray(data["u"], dtype=float).reshape(-1)
    doping = np.asarray(data["NX"], dtype=float).reshape(-1)
    uh, nh, dh = [np.asarray(data[key], dtype=float) for key in ("u_history", "n_history", "du_history")]
    diag = data["strategy_diagnostics"]
    n = physics["n_points"]
    if u.shape != (n,) or doping.shape != (n,) or uh.ndim != 2 or uh.shape[0] != n:
        raise ValueError("Unexpected endpoint/history dimensions")
    if nh.shape != (n, uh.shape[1]-1) or dh.shape != nh.shape or nh.shape[1] < 2:
        raise ValueError("History columns do not describe consecutive updates")
    if not np.allclose(u, uh[:, -1], rtol=0, atol=1e-12):
        raise ValueError("Endpoint differs from the last stored state")
    if not np.allclose(uh[[0, -1], :], u[[0, -1], None], rtol=0, atol=1e-12):
        raise ValueError("Dirichlet boundaries change within the history")
    if not bool(diag.converged) or not float(diag.final_residual) < float(diag.tolerance):
        raise ValueError("Case is not a finite converged endpoint")
    damping = np.asarray(diag.damping_history).reshape(-1)
    if len(damping) != nh.shape[1] or not np.allclose(damping[1:], physics["alpha"], rtol=0, atol=1e-15):
        raise ValueError("Stored damping does not match the terminal map")
    if int(diag.iterations) != nh.shape[1] or int(data["bias_index"]) != case["bias_index"]:
        raise ValueError("Iteration or case index mismatch")
    if abs(float(data["E_f"]) - case["ef_parameter"]) > 5e-7:
        raise ValueError("Ef does not match the selected filename")
    if doping[0] <= 0 or not np.isclose(doping[0], doping[-1]):
        raise ValueError("Contact doping does not match the F0 conditioning convention")
    return {"u": u, "doping": doping, "previous_u": uh[:, -2], "last_density": nh[:, -1],
            "last_du": dh[:, -1], "iterations": int(diag.iterations),
            "stored_residual": float(diag.final_residual), "bias_voltage": float(data["bias_voltage"])}


def run_case(data, case, predictor, density32, density64, config, output):
    import numpy as np
    import torch
    from core import (ClosedLoop, as_numpy, relative_error, jacobian_diagnostics,
                      make_directions, finite_difference_checks, perturbation_checks)

    mapping = ClosedLoop(density64, data["u"], data["doping"], config["physics"])
    v = torch.tensor(data["u"][1:-1] / mapping.q, dtype=torch.float64)
    previous = torch.tensor(data["previous_u"][1:-1] / mapping.q, dtype=torch.float64)
    tol = config["tolerances"]
    with torch.no_grad():
        native = predictor.predict(data["previous_u"], nd_heavy=mapping.nd_heavy)
        adapted32 = as_numpy(density32(torch.tensor(data["previous_u"], dtype=torch.float32), mapping.nd_heavy))
        replay, _, replay_du = mapping.update_from_density(previous, torch.tensor(data["last_density"]))
        native_replay, _, _ = mapping.update_from_density(previous, torch.tensor(native))
        native_center = predictor.predict(data["u"], nd_heavy=mapping.nd_heavy)
        double_center, raw_center = density64.forward_with_raw(mapping.full_u(v), mapping.nd_heavy)
        parity = {
            "bridge_float32_relative_error": relative_error(adapted32, native),
            "archive_density_relative_error": relative_error(native, data["last_density"]),
            "archive_formula_replay_max_u_over_q": float(torch.max(torch.abs(replay-v))),
            "archive_formula_du_max_u_over_q": float(np.max(np.abs(as_numpy(replay_du)-data["last_du"][1:-1])) / mapping.q),
            "native_bridge_replay_max_u_over_q": float(torch.max(torch.abs(native_replay-v))),
            "float64_vs_native_density_relative_error": relative_error(as_numpy(double_center), native_center),
        }
    write_json(output / "reconstruction.json", parity)
    if parity["bridge_float32_relative_error"] > tol["bridge_relative"]:
        raise ValueError("Differentiable float32 adapter disagrees with the original bridge")
    if max(parity["archive_formula_replay_max_u_over_q"], parity["archive_formula_du_max_u_over_q"]) > 1e-10:
        raise ValueError("Poisson update does not reproduce the stored step with its stored density")

    print(f"  {case['case']}: full {v.numel()} x {v.numel()} Jacobian", flush=True)
    metrics, arrays = jacobian_diagnostics(mapping, v)
    seed = config["seed"] + int(round(case["ef_parameter"] * 1e6)) * 100 + case["bias_index"]
    directions = make_directions(v.numel(), arrays["leading_right_singular_vector"], config["random_directions"], seed)
    fd_directions = [directions[0], directions[-1]]
    fd = finite_difference_checks(mapping, v, arrays["jacobian"], config["fd_steps_u_over_q"], fd_directions)
    clamp_enabled = density64.stats.get("n_transform", "zscore") == "log1p"
    print(f"  {case['case']}: local perturbations", flush=True)
    perturbations = perturbation_checks(mapping, v, arrays["jacobian"], config["radii_u_over_q"], directions, clamp_enabled)
    fd_best = max(min(row["relative_error"] for row in fd if row["direction"] == name) for name, _ in fd_directions)
    metrics.update(parity)
    metrics.update({"iterations": data["iterations"], "bias_voltage": data["bias_voltage"],
                    "stored_residual_u_over_q": data["stored_residual"], "direction_seed": seed,
                    "fd_worst_direction_best_relative_error": fd_best,
                    "clamp_enabled": clamp_enabled,
                    "clamp_active_count_center": int((raw_center < 0).sum()) if clamp_enabled else 0,
                    "clamp_exact_kink_count_center": int((raw_center == 0).sum()) if clamp_enabled else 0,
                    "minimum_abs_preclamp_density": float(raw_center.abs().min()),
                    "perturbations_total": len(perturbations),
                    "perturbations_failed": sum(row["status"] != "ok" for row in perturbations)})
    good = [row for row in perturbations if row["status"] == "ok"]
    metrics["sampled_max_gain_2"] = max((row["gain_2"] for row in good), default=None)
    metrics["sampled_max_gain_inf"] = max((row["gain_inf"] for row in good), default=None)
    warnings = []
    checks = [(metrics["analytic_jacobian_relative_error"] > tol["analytic_jacobian_relative"], "jacobian_formula_check"),
              (fd_best > tol["fd_best_relative"], "finite_difference_check"),
              (parity["archive_density_relative_error"] > tol["archive_density_relative"], "stored_density_mismatch"),
              (parity["native_bridge_replay_max_u_over_q"] > tol["archive_replay_absolute_u_over_q"], "native_replay_mismatch"),
              (parity["float64_vs_native_density_relative_error"] > tol["precision_density_relative"], "precision_sensitivity"),
              (metrics["clamp_exact_kink_count_center"] > 0, "center_at_clamp_kink"),
              (metrics["perturbations_failed"] > 0, "perturbation_failures"),
              (any(row.get("clamp_active_set_changes", 0) for row in good), "sampled_clamp_active_set_changes")]
    warnings.extend(name for failed, name in checks if failed)
    metrics["quality_warnings"] = ";".join(warnings)
    arrays["directions_inf_normalized"] = np.stack([direction for _, direction in directions])
    arrays["direction_names"] = np.asarray([name for name, _ in directions])
    np.savez_compressed(output / "jacobian_arrays.npz", **arrays)
    write_csv(output / "finite_difference_checks.csv", fd)
    write_csv(output / "perturbations.csv", perturbations)
    write_json(output / "metrics.json", metrics)
    return metrics


def make_plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    good = [row for row in rows if row["status"] != "failed"]
    if not good:
        return
    fig, axes = plt.subplots(1, 2, figsize=(max(10, min(18, len(good)*0.6)), 4.8))
    x = np.arange(len(good))
    for key, label, marker in [("jacobian_norm_2", r"$\|D T\|_2$", "o"),
                                ("spectral_radius", r"$\rho(D T)$", "s"),
                                ("sampled_max_gain_2", "Sampled max. gain", "^")]:
        axes[0].plot(x, [row[key] for row in good], marker=marker, label=label)
    axes[0].axhline(1, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Pointwise / sampled diagnostic")
    axes[0].legend(fontsize=9)
    axes[1].semilogy(x, [row["B_condition_2"] for row in good], "o-", color="#a44a3f")
    axes[1].set_ylabel(r"$\kappa_2(B)$")
    stride = max(1, int(np.ceil(len(good) / 18)))
    for ax in axes:
        ax.set_xticks(x[::stride], [row["case"] for row in good][::stride], rotation=65, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"stability_summary.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(output, rows):
    text = ["# FNO local closed-loop stability diagnostic", "",
            "## Material Passport", "- Type: numerical diagnostic of existing checkpoints/endpoints.",
            "- Precision/device: float64/complex128 CPU extension of the saved FNO map.",
            "- Scope: terminal damping 0.5; fixed boundaries; interior coordinate v=U/q.",
            "- Evidence status: numerical pointwise and directional samples, not a contraction certificate.", "",
            "| Case | Status | norm2(DT) | rho(DT) | max sampled gain2 |", "|---|---|---:|---:|---:|"]
    for row in rows:
        if row["status"] == "failed":
            text.append(f"| {row['case']} | failed | - | - | - |")
        else:
            gain = row["sampled_max_gain_2"]
            gain_text = "unavailable" if gain is None else f"{gain:.6g}"
            text.append(f"| {row['case']} | {row['status']} | {row['jacobian_norm_2']:.6g} | {row['spectral_radius']:.6g} | {gain_text} |")
    text += ["", "Read quality_warnings and reconstruction.json before interpreting a case.",
             "A Jacobian norm below one applies at the evaluated point; it does not bound a whole neighborhood.",
             "A spectral radius below one is distinct from contraction in the reported norm.",
             "Stored endpoints are approximate fixed points; the next-step residual is reported explicitly.",
             "Finite directional probes neither certify uniform contraction nor give a rigorous Jacobian-Lipschitz bound.",
             "No training, conventional density solve, or I-V rerun is performed by this diagnostic.", ""]
    (output / "report.md").write_text("\n".join(text), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Run the diagnostic, without training or I-V reruns")
    mode.add_argument("--check-inputs", action="store_true", help="Check hashes and MAT metadata only; no inference/output")
    parser.add_argument("--package-root", type=Path, default=PACKAGE)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="Ef:bias_index, e.g. 0.067097:18; may repeat")
    selection.add_argument("--full-grid", action="store_true", help="All 144 FNO endpoints instead of the default 12")
    parser.add_argument("--output", type=Path, help="New directory only; defaults to experiments/local_stability_diagnostic/<timestamp>")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate_config(config)
    root = args.package_root.resolve()
    cases = selected_cases(config, args.case, args.full_grid)
    print(f"Checking {len(cases)} inputs and source/checkpoint hashes...", flush=True)
    input_files = check_inputs(root, config, cases)
    records = root / config["records"]
    # Fail on incompatible/missing cases rather than silently dropping them.
    for case in cases:
        load_case(records / case["filename"], case, config["physics"])
        print(f"  {case['case']}: input OK", flush=True)
    if args.check_inputs:
        print("Input checks passed. No model inference or experiment was run.")
        return 0

    import numpy as np
    import scipy
    import torch
    from core import load_bridge, DifferentiableDensity

    torch.set_num_threads(args.threads)
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    output = (args.output or root / "experiments/local_stability_diagnostic" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "config": config, "cases": cases,
                "command": sys.argv, "config_sha256": sha256(args.config), "input_files": input_files,
                "code_sha256": {p.name: sha256(p) for p in sorted(HERE.iterdir()) if p.is_file()},
                "runtime": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                            "numpy": np.__version__, "scipy": scipy.__version__, "threads": args.threads,
                            "device": "cpu", "real_dtype": "float64", "complex_dtype": "complex128"},
                "status": "running", "output": str(output)}
    write_json(output / "run_metadata.json", metadata)
    print(f"Output: {output}", flush=True)
    rows = []
    try:
        bridge = load_bridge(records / "n_operator_matlab_bridge.py")
        predictor = bridge.DensityPredictor(root / config["checkpoint"], device="cpu")
        density32 = DifferentiableDensity(predictor, torch.float32)
        density64 = DifferentiableDensity(predictor, torch.float64)
        metadata["density_transform"] = predictor.stats.get("n_transform", "zscore")
        metadata["model_parameter_count_real_equivalent"] = sum(p.numel()*(2 if p.is_complex() else 1) for p in predictor.model.parameters())
        write_json(output / "run_metadata.json", metadata)
        for case in cases:
            destination = output / case["case"]
            destination.mkdir()
            row = {key: value for key, value in case.items() if key != "filename"}
            started = time.perf_counter()
            try:
                data = load_case(records / case["filename"], case, config["physics"])
                metrics = run_case(data, case, predictor, density32, density64, config, destination)
                row.update(metrics)
                row["status"] = "review_required" if metrics["quality_warnings"] else "ok"
                if row["status"] == "review_required":
                    print(f"  REVIEW: {case['case']}: {metrics['quality_warnings']}", flush=True)
            except Exception as exc:
                row.update({"status": "failed", "error": str(exc)})
                (destination / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  FAILED: {case['case']}: {exc}", flush=True)
            row["elapsed_seconds"] = time.perf_counter() - started
            rows.append(row)
            write_csv(output / "summary.csv", rows)
            write_report(output, rows)
        if not args.no_plots:
            make_plot(output, rows)
        metadata["status"], exit_code = completion_status(rows)
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        metadata["error"] = str(exc)
        (output / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["completed_cases"] = len(rows)
        metadata["case_counts"] = {status: sum(row["status"] == status for row in rows)
                                   for status in ("ok", "review_required", "failed")}
        write_json(output / "run_metadata.json", metadata)
    print(f"Finished: {metadata['status']}. Results: {output}")
    print(f"Case counts: {metadata['case_counts']}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
