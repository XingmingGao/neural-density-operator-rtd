from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import scipy.io as sio
from build_manifest import included


ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
DATA = ROOT / "data"
DERIVED = DATA / "derived"
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "manifest" / "file_inventory.csv"
TEX = PAPER / "manuscript_density_operator_english_method_tmm_revised_p0_p1_updated.tex"
PDF = TEX.with_suffix(".pdf")
LOG = TEX.with_suffix(".log")
ZH_TEX = PAPER / "manuscript_density_operator_chinese_method_tmm_revised_p0_p1_updated.tex"
ZH_PDF = ZH_TEX.with_suffix(".pdf")
ZH_LOG = ZH_TEX.with_suffix(".log")
EXPECTED_MLP_SHA = (
    "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
)
MLP_RUN = ROOT / "experiments" / "mlp_pure_operator_uniform_1e6_20260803"
MLP_REPLICATE = (
    ROOT
    / "experiments"
    / "mlp_pure_operator_uniform_1e6_20260803_replicate_Ef0p123456"
)
SIMPLE_BASELINE_ROOT = ROOT / "experiments" / "simple_hybrid_baselines_20260804"
TIMING_REPEAT_ROOT = ROOT / "experiments" / "timing_repeats_r2025b_20260804"
EXCLUDED_MANIFEST_PATHS = {
    "manifest/file_inventory.csv",
    "manifest/sha256.txt",
    "reports/summit_verification.json",
    "reports/summit_verification.md",
}
EXCLUDED_MANIFEST_SUFFIXES = {".aux", ".log", ".out"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes"}


def require(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def pdf_page_count(path: Path, log_path: Path | None = None) -> int:
    executable = shutil.which("pdfinfo.exe") or shutil.which("pdfinfo")
    if executable:
        result = subprocess.run(
            [executable, str(path)],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        match = re.search(r"^Pages:\s+(\d+)", result.stdout, flags=re.MULTILINE)
        if match:
            return int(match.group(1))
    if log_path and log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"Output written on .+ \((\d+) pages?", text)
        if match:
            return int(match.group(1))
    return 0


def mat_scalar(value: object, default: object = None) -> object:
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    item = array.reshape(-1)[0]
    return item.item() if hasattr(item, "item") else item


def mlp_mat_signature(path: Path) -> dict[str, object]:
    data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    diagnostics = data.get("strategy_diagnostics")
    iterations = int(mat_scalar(getattr(diagnostics, "iterations", None), -1))
    tolerance = float(mat_scalar(getattr(diagnostics, "tolerance", None), math.nan))
    checkpoint = str(
        mat_scalar(
            data.get(
                "checkpoint_sha256",
                getattr(diagnostics, "checkpoint_sha256", ""),
            ),
            "",
        )
    )
    potential = np.asarray(data.get("u", []), dtype=float)
    density_history = np.asarray(data.get("n_history", []), dtype=float)
    finite_state = bool(
        potential.size
        and density_history.size
        and np.all(np.isfinite(potential))
        and np.all(np.isfinite(density_history))
    )
    return {
        "iterations": iterations,
        "tolerance": tolerance,
        "checkpoint": checkpoint,
        "finite_state": finite_state,
    }


def verify_manifest(failures: list[str]) -> int:
    require(MANIFEST.is_file(), f"Missing manifest: {MANIFEST}", failures)
    if not MANIFEST.is_file():
        return 0
    rows = read_csv(MANIFEST)
    listed = {row["relative_path"] for row in rows}
    current = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and included(path)
    }
    require(listed == current, "Manifest path set does not match package files", failures)
    for row in rows:
        path = ROOT / Path(row["relative_path"])
        require(path.is_file(), f"Manifest file missing: {path}", failures)
        if not path.is_file():
            continue
        require(
            path.stat().st_size == int(row["size_bytes"]),
            f"Manifest size mismatch: {path}",
            failures,
        )
        require(
            sha256(path) == row["sha256"].upper(),
            f"Manifest hash mismatch: {path}",
            failures,
        )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the final code/data package and optional manuscripts.")
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    summary = read_csv(DERIVED / "strategy_summary.csv")
    by_ef = read_csv(DERIVED / "strategy_by_ef.csv")
    detail = read_csv(DERIVED / "strategy_detail.csv")
    require(len(summary) == 6, f"Expected 6 strategy rows, found {len(summary)}", failures)
    require(len(by_ef) == 24, f"Expected 24 by-Ef rows, found {len(by_ef)}", failures)
    require(len(detail) == 864, f"Expected 864 detail rows, found {len(detail)}", failures)

    mlp_rows = [row for row in detail if row["strategy_dir"] == "MLP_pure_operator"]
    require(len(mlp_rows) == 144, f"Expected 144 MLP rows, found {len(mlp_rows)}", failures)
    require(
        sum(as_bool(row["strict_converged"]) for row in mlp_rows) == 108,
        "Uniform-1e-6 MLP strict convergence count is not 108/144",
        failures,
    )
    require(
        sum(as_bool(row["finite_profile"]) for row in mlp_rows) == 108,
        "Uniform-1e-6 MLP finite-profile count is not 108/144",
        failures,
    )
    require(
        sum(
            as_bool(row["strict_converged"]) and int(row["iterations"]) <= 2001
            for row in mlp_rows
        )
        == 100,
        "Uniform-1e-6 MLP convergence-within-2001 count is not 100/144",
        failures,
    )
    require(
        all(math.isclose(float(row["tolerance"]), 1e-6) for row in mlp_rows),
        "At least one final MLP record does not use the uniform 1e-6 tolerance",
        failures,
    )
    require(
        all(row["checkpoint_sha256"] == EXPECTED_MLP_SHA for row in mlp_rows),
        "At least one P0 MLP case has the wrong checkpoint hash",
        failures,
    )

    checkpoint = (
        MLP_RUN
        / "checkpoints"
        / "mlp_offline_best"
        / "overall_best_n_operator_full.pt"
    )
    require(checkpoint.is_file(), f"Missing uniform-1e-6 MLP checkpoint: {checkpoint}", failures)
    if checkpoint.is_file():
        require(
            sha256(checkpoint) == EXPECTED_MLP_SHA,
            "Packaged uniform-1e-6 MLP checkpoint hash mismatch",
            failures,
        )

    strategy_sources = {
        "traditional": DATA / "raw" / "strategies" / "traditional",
        "MLP_pure_operator": MLP_RUN / "raw_results",
        "FNO_pure_operator": DATA / "raw" / "strategies" / "FNO_pure_operator",
        "FNO_nn_guided_damping": DATA
        / "raw"
        / "strategies"
        / "FNO_nn_guided_damping",
        "FNO_defect_corrected_nn_burst": DATA
        / "raw"
        / "strategies"
        / "FNO_defect_corrected_nn_burst",
        "FNO_continuation_short_nn_correction": DATA
        / "raw"
        / "strategies"
        / "FNO_continuation_short_nn_correction",
    }
    for name, source in strategy_sources.items():
        count = len(list(source.rglob("NT1_Ef*_outputuv*.mat")))
        require(count == 144, f"{name}: expected 144 outputuv MAT files, found {count}", failures)

    baseline_summary = read_csv(DERIVED / "simple_hybrid_baseline_summary.csv")
    baseline_detail = read_csv(DERIVED / "simple_hybrid_baseline_detail.csv")
    require(
        len(baseline_summary) == 2 and len(baseline_detail) == 288,
        "Simple hybrid baseline statistics are incomplete",
        failures,
    )
    baseline_expected = {
        "FNO_fixed_1nn_then_traditional": (143, 1.0),
        "FNO_fixed_10nn_then_traditional": (143, 10.0),
    }
    for row in baseline_summary:
        expected = baseline_expected.get(row["strategy_dir"])
        require(expected is not None, f"Unexpected simple baseline: {row['strategy_dir']}", failures)
        if expected is None:
            continue
        require(
            int(row["cases"]) == 144
            and int(row["strict_converged_cases"]) == expected[0]
            and int(row["paired_cases"]) == 143
            and math.isclose(float(row["paired_mean_nn_calls"]), expected[1]),
            f"Simple baseline summary changed: {row['strategy_dir']}",
            failures,
        )
        raw_dir = SIMPLE_BASELINE_ROOT / row["strategy_dir"]
        formal_records = [
            path
            for path in raw_dir.glob("Ef*_IV/NT1_Ef*_outputuv*.mat")
            if path.is_file()
        ]
        require(
            len(formal_records) == 144,
            f"{row['strategy_dir']}: expected 144 formal baseline MAT files, found {len(formal_records)}",
            failures,
        )

    repeated_by_run = read_csv(DERIVED / "repeated_timing_by_run.csv")
    repeated_summary = read_csv(DERIVED / "repeated_timing_summary.csv")
    require(
        len(repeated_by_run) == 21 and len(repeated_summary) == 7,
        "Repeated timing statistics are incomplete",
        failures,
    )
    require(
        all(int(row["repeats"]) == 3 and int(row["conditions_per_repeat"]) == 24 for row in repeated_summary),
        "Repeated timing protocol changed",
        failures,
    )
    repeated_raw = list(TIMING_REPEAT_ROOT.rglob("NT1_Ef*_outputuv*.mat"))
    require(
        len(repeated_raw) == 504,
        f"Expected 504 repeated-timing MAT files, found {len(repeated_raw)}",
        failures,
    )
    repeated_lookup = {row["strategy_dir"]: row for row in repeated_summary}
    require(
        math.isclose(
            float(repeated_lookup.get("FNO_pure_operator", {}).get("median_loop_speedup", math.nan)),
            11.127389790714146,
            rel_tol=1e-9,
        )
        and math.isclose(
            float(
                repeated_lookup.get("FNO_continuation_short_nn_correction", {}).get(
                    "median_total_speedup", math.nan
                )
            ),
            1.2835518114064475,
            rel_tol=1e-9,
        ),
        "Repeated timing headline statistics changed",
        failures,
    )
    rejected_smoke = read_csv(DERIVED / "rejected_periodic_baseline_smoke.csv")
    require(
        len(rejected_smoke) == 2,
        "Rejected periodic-control smoke-test summary is incomplete",
        failures,
    )

    main_high_ef = {
        path.name: path
        for path in (MLP_RUN / "raw_results" / "Ef0.123456_IV").glob(
            "NT1_Ef*_outputuv*.mat"
        )
    }
    replicate_high_ef = {
        path.name: path
        for path in (MLP_REPLICATE / "raw_results" / "Ef0.123456_IV").glob(
            "NT1_Ef*_outputuv*.mat"
        )
    }
    require(
        len(main_high_ef) == 36 and len(replicate_high_ef) == 36,
        "Highest-Ef MLP primary or replicate run does not contain 36 MAT records",
        failures,
    )
    require(
        set(main_high_ef) == set(replicate_high_ef),
        "Highest-Ef MLP primary and replicate filename sets differ",
        failures,
    )
    replicate_matches = True
    replicate_signatures: dict[str, dict[str, object]] = {}
    for name in sorted(set(main_high_ef) & set(replicate_high_ef)):
        primary = mlp_mat_signature(main_high_ef[name])
        repeat = mlp_mat_signature(replicate_high_ef[name])
        replicate_signatures[name] = repeat
        replicate_matches = replicate_matches and (
            primary["iterations"] == repeat["iterations"]
            and primary["finite_state"] == repeat["finite_state"]
        )
        require(
            math.isclose(float(repeat["tolerance"]), 1e-6)
            and repeat["checkpoint"] == EXPECTED_MLP_SHA,
            f"Highest-Ef replicate metadata mismatch: {name}",
            failures,
        )
    require(
        replicate_matches,
        "Highest-Ef MLP replicate does not match the primary iteration/finite-state pattern",
        failures,
    )
    require(
        replicate_signatures.get("NT1_Ef0.123456_outputuv1.mat", {}).get(
            "iterations"
        )
        == 8817
        and not any(
            bool(signature["finite_state"])
            for signature in replicate_signatures.values()
        ),
        "Highest-Ef replicate does not reproduce the 8817-step nonfinite sweep",
        failures,
    )

    split_rows = read_csv(DERIVED / "data_split_audit.csv")
    split_counts = {
        row["split"]: (int(row["cases"]), int(row["samples"]))
        for row in split_rows
    }
    require(
        split_counts
        == {
            "train": (797, 9565),
            "validation": (171, 1896),
            "test": (171, 2075),
        },
        f"Dataset split audit changed: {split_counts}",
        failures,
    )
    closed_loop_rows = read_csv(DERIVED / "closed_loop_grid_audit.csv")
    require(
        len(closed_loop_rows) == 4
        and all(int(row["exact_case_overlap"]) == 0 for row in closed_loop_rows)
        and all(not as_bool(row["exact_ef_in_offline_cases"]) for row in closed_loop_rows),
        "Closed-loop benchmark overlap audit changed",
        failures,
    )
    training_rows = read_csv(DERIVED / "training_protocol_summary.csv")
    require(
        len(training_rows) == 4
        and {row["model"] for row in training_rows}
        == {"MLP", "U-Net", "DeepONet", "FNO"},
        "Training protocol audit is incomplete",
        failures,
    )

    p1_detail = read_csv(
        DATA / "p1_same_state_probe" / "tables" / "p1_probe_detail.csv"
    )
    require(len(p1_detail) == 300, f"Expected 300 P1 detail rows, found {len(p1_detail)}", failures)
    sensitivity_rows = read_csv(DERIVED / "theory_sensitivity_check.csv")
    secant_rows = read_csv(DERIVED / "theory_secant_check.csv")
    require(
        len(sensitivity_rows) == 300,
        f"Expected 300 theory sensitivity rows, found {len(sensitivity_rows)}",
        failures,
    )
    require(
        len(secant_rows) == 3581,
        f"Expected 3581 directional secant rows, found {len(secant_rows)}",
        failures,
    )
    theory_diagnostics_path = REPORTS / "theory_diagnostics.json"
    require(
        theory_diagnostics_path.is_file(),
        f"Missing theory diagnostics: {theory_diagnostics_path}",
        failures,
    )
    theory_diagnostics: dict[str, object] = {}
    if theory_diagnostics_path.is_file():
        theory_diagnostics = json.loads(
            theory_diagnostics_path.read_text(encoding="utf-8")
        )
        require(
            theory_diagnostics.get("status") == "PASS",
            "Theory diagnostics did not pass",
            failures,
        )
        sensitivity_diagnostics = theory_diagnostics.get("sensitivity", {})
        secant_diagnostics = theory_diagnostics.get("directional_secants", {})
        require(
            float(sensitivity_diagnostics.get("max_observed_over_bound", math.inf))
            <= 1.0 + 1e-10,
            "A P1 observation exceeds the proved sensitivity bound",
            failures,
        )
        require(
            int(sensitivity_diagnostics.get("selected_model_pairs", -1)) == 200,
            "Selected MLP/FNO sensitivity pair count changed",
            failures,
        )
        require(
            float(
                sensitivity_diagnostics.get(
                    "selected_max_observed_over_bound", math.inf
                )
            )
            <= 1.0 + 1e-10,
            "A selected MLP/FNO observation exceeds the sensitivity bound",
            failures,
        )
        require(
            int(
                secant_diagnostics.get(
                    "converged_conditions_with_ratio_above_one", -1
                )
            )
            == 1,
            "Directional secant expansion count changed",
            failures,
        )

    manifest_rows = verify_manifest(failures)
    model_rows = read_csv(ROOT / "manifest" / "model_checkpoints.csv")
    require(len(model_rows) == 4, "Expected four final checkpoints", failures)
    for row in model_rows:
        checkpoint = ROOT / row["Checkpoint"]
        require(checkpoint.is_file(), f"Missing checkpoint: {checkpoint}", failures)
        if checkpoint.is_file():
            require(sha256(checkpoint) == row["SHA256"], f"Checkpoint mismatch: {checkpoint}", failures)
    training_cases = list((DATA / "training" / "mat_runs").rglob("NT1_Ef*_outputuv*.mat"))
    require(len(training_cases) == 1139, "Expected 1139 training trajectory files", failures)
    require(
        sha256(DATA / "training" / "density_dataset_Nd.pt")
        == "852A5B33D7B76EACAFE852C4C5FB30D5D101031ED344E36FF921C06B5D27AAFB",
        "Training dataset hash mismatch",
        failures,
    )
    paper_checks = []
    if args.paper_dir:
        label_sets, citation_sets = [], []
        for language in ["english", "chinese"]:
            tex = args.paper_dir / (
                f"manuscript_density_operator_{language}_method_tmm_revised_p0_p1_"
                "updated_local_pathwise_theory.tex"
            )
            require(tex.is_file(), f"Missing manuscript: {tex}", failures)
            if not tex.is_file():
                continue
            text = tex.read_text(encoding="utf-8")
            labels = re.findall(r"\\label\{([^}]+)\}", text)
            refs = re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", text)
            require(len(set(labels)) == len(labels), f"Duplicate labels: {language}", failures)
            require(set(refs) <= set(labels), f"Undefined references: {language}", failures)
            bib = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", text))
            cites = {
                key.strip() for group in re.findall(r"\\cite\w*(?:\[[^\]]*\])?\{([^}]+)\}", text)
                for key in group.split(",")
            }
            require(cites <= bib, f"Undefined citations: {language}", failures)
            figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
            for figure in figures:
                require((args.paper_dir / figure.replace(r"\_", "_")).is_file(),
                        f"Missing figure: {figure}", failures)
            pdf, log = tex.with_suffix(".pdf"), tex.with_suffix(".log")
            require(pdf.is_file() and log.is_file(), f"Missing compiled files: {language}", failures)
            if log.is_file():
                require(log.stat().st_mtime >= tex.stat().st_mtime,
                        f"Compilation predates source: {language}", failures)
                log_text = log.read_text(encoding="utf-8", errors="replace")
                require(not re.search(
                    r"LaTeX Warning|Overfull \\[hv]box|Underfull \\[hv]box|"
                    r"Undefined control sequence|! LaTeX Error|Missing character", log_text),
                    f"Compilation warning/error: {language}", failures)
            pages = pdf_page_count(pdf, log) if pdf.is_file() else 0
            require(pages > 0, f"Cannot read PDF page count: {language}", failures)
            label_sets.append(set(labels))
            citation_sets.append(bib)
            paper_checks.append({"language": language, "pages": pages,
                                 "figure_references": len(figures), "tex_sha256": sha256(tex)})
        require(len(label_sets) == 2 and label_sets[0] == label_sets[1],
                "Bilingual label sets differ", failures)
        require(len(citation_sets) == 2 and citation_sets[0] == citation_sets[1],
                "Bilingual bibliographies differ", failures)
    result = {
        "status": "PASS" if not failures else "FAIL",
        "manifest_files_verified": manifest_rows,
        "strategy_records": len(detail),
        "training_cases": len(training_cases),
        "model_checkpoints": len(model_rows),
        "repeated_timing_records": len(repeated_raw),
        "mlp_strict_converged": sum(as_bool(row["strict_converged"]) for row in mlp_rows),
        "paper_checks": paper_checks,
        "failures": failures,
    }
    (REPORTS / "summit_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Package verification", "", f"Status: {result['status']}", "",
             f"- Manifest files verified: {manifest_rows}",
             f"- Training trajectories: {len(training_cases)}",
             f"- Final checkpoints: {len(model_rows)}",
             f"- Strategy records: {len(detail)}",
             f"- Repeated timing records: {len(repeated_raw)}",
             f"- MLP strict convergence: {result['mlp_strict_converged']}/144"]
    for item in paper_checks:
        lines.append(f"- {item['language']} manuscript: {item['pages']} pages")
    lines.extend(f"- FAILURE: {failure}" for failure in failures)
    (REPORTS / "summit_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
