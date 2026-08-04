from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DERIVED = DATA / "derived"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures_generated"
MANIFEST = ROOT / "manifest" / "file_inventory.csv"
EXPECTED_MLP_SHA = (
    "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
)
ARCHIVE_NAME = "neural-density-operator-rtd-data-v1.3.0.zip"
ARCHIVE_SIZE_BYTES = 759047709
ARCHIVE_SHA = "FC99A3824273BA59A6732978F030B8D314D3CD57C616C5EDF0F40362634005FB"
ARCHIVE_URL = "https://pan.quark.cn/s/5e85e2ff6e7a"
ARCHIVE_INVENTORY = ROOT / "data_archive" / "full_archive_file_inventory_v1.3.0.csv"
ARCHIVE_CHECKPOINT_PATH = (
    "experiments/mlp_pure_operator_uniform_1e6_20260803/checkpoints/"
    "mlp_offline_best/overall_best_n_operator_full.pt"
)
ARCHIVE_P1_DETAIL_PATH = "data/p1_same_state_probe/tables/p1_probe_detail.csv"
MLP_RUN = ROOT / "experiments" / "mlp_pure_operator_uniform_1e6_20260803"
EXCLUDED_MANIFEST_PATHS = {
    "manifest/file_inventory.csv",
    "manifest/sha256.txt",
    "reports/release_verification.json",
    "reports/release_verification.md",
    "reports/summit_verification.json",
    "reports/summit_verification.md",
}
EXCLUDED_MANIFEST_SUFFIXES = {".aux", ".log", ".out", ".pyc"}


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
        and ".git" not in path.relative_to(ROOT).parts
        and "__pycache__" not in path.relative_to(ROOT).parts
        and path.relative_to(ROOT).as_posix() not in EXCLUDED_MANIFEST_PATHS
        and path.suffix.lower() not in EXCLUDED_MANIFEST_SUFFIXES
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
    REPORTS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    require(not (ROOT / "paper").exists(), "The public release must not contain a paper directory", failures)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    require(
        "The manuscript itself is not distributed through this repository." in readme,
        "README does not state the manuscript-exclusion policy",
        failures,
    )
    require(
        ARCHIVE_URL in readme
        and ARCHIVE_SHA in readme
        and ARCHIVE_NAME in readme
        and f"{ARCHIVE_SIZE_BYTES:,} bytes" in readme,
        "README archive metadata is incomplete",
        failures,
    )
    archive_readme = ROOT / "data_archive" / "README.md"
    require(archive_readme.is_file(), f"Missing archive README: {archive_readme}", failures)
    if archive_readme.is_file():
        archive_readme_text = archive_readme.read_text(encoding="utf-8")
        require(
            ARCHIVE_URL in archive_readme_text
            and ARCHIVE_SHA in archive_readme_text
            and ARCHIVE_NAME in archive_readme_text
            and f"{ARCHIVE_SIZE_BYTES:,} bytes" in archive_readme_text,
            "Archive README metadata is incomplete",
            failures,
        )
    archive_checksum = ROOT / "data_archive" / "archive_checksum.txt"
    require(archive_checksum.is_file(), f"Missing archive checksum: {archive_checksum}", failures)
    if archive_checksum.is_file():
        archive_checksum_text = archive_checksum.read_text(encoding="utf-8")
        require(
            ARCHIVE_SHA in archive_checksum_text and ARCHIVE_NAME in archive_checksum_text,
            "Archive checksum changed",
            failures,
        )
    versioned_checksum = ROOT / "data_archive" / f"{ARCHIVE_NAME}.sha256.txt"
    require(versioned_checksum.is_file(), f"Missing versioned archive checksum: {versioned_checksum}", failures)
    if versioned_checksum.is_file():
        versioned_checksum_text = versioned_checksum.read_text(encoding="utf-8")
        require(
            ARCHIVE_SHA in versioned_checksum_text and ARCHIVE_NAME in versioned_checksum_text,
            "Versioned archive checksum changed",
            failures,
        )
    require(ARCHIVE_INVENTORY.is_file(), f"Missing archive inventory: {ARCHIVE_INVENTORY}", failures)
    archive_inventory_rows = read_csv(ARCHIVE_INVENTORY) if ARCHIVE_INVENTORY.is_file() else []
    archive_inventory = {row["relative_path"]: row for row in archive_inventory_rows}

    summary = read_csv(DERIVED / "strategy_summary.csv")
    by_ef = read_csv(DERIVED / "strategy_by_ef.csv")
    detail = read_csv(DERIVED / "strategy_detail.csv")
    require(len(summary) == 6, f"Expected 6 strategy rows, found {len(summary)}", failures)
    require(len(by_ef) == 24, f"Expected 24 by-Ef rows, found {len(by_ef)}", failures)
    require(len(detail) == 864, f"Expected 864 detail rows, found {len(detail)}", failures)

    baseline_summary = read_csv(DERIVED / "simple_hybrid_baseline_summary.csv")
    baseline_detail = read_csv(DERIVED / "simple_hybrid_baseline_detail.csv")
    repeated_by_run = read_csv(DERIVED / "repeated_timing_by_run.csv")
    repeated_summary = read_csv(DERIVED / "repeated_timing_summary.csv")
    require(
        len(baseline_summary) == 2 and len(baseline_detail) == 288,
        "Simple hybrid baseline tables are incomplete",
        failures,
    )
    require(
        len(repeated_by_run) == 21 and len(repeated_summary) == 7,
        "Repeated timing tables are incomplete",
        failures,
    )

    mlp_rows = [row for row in detail if row["strategy_dir"] == "MLP_pure_operator"]
    require(len(mlp_rows) == 144, f"Expected 144 MLP rows, found {len(mlp_rows)}", failures)
    require(
        sum(as_bool(row["strict_converged"]) for row in mlp_rows) == 108,
        "Uniform-1e-6 MLP strict convergence count is not 108/144",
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
        "At least one MLP case has the wrong checkpoint hash",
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
    p1_path = DATA / "p1_same_state_probe" / "tables" / "p1_probe_detail.csv"
    require(p1_path.is_file(), f"Missing archive table: {p1_path}", failures)
    p1_detail = read_csv(p1_path) if p1_path.is_file() else []
    p1_inventory_entry = archive_inventory.get(ARCHIVE_P1_DETAIL_PATH)
    require(
        p1_inventory_entry is not None,
        f"Same-state table is absent from archive inventory: {ARCHIVE_P1_DETAIL_PATH}",
        failures,
    )
    if p1_path.is_file():
        require(
            len(p1_detail) == 300,
            f"Expected 300 same-state rows, found {len(p1_detail)}",
            failures,
        )
        if p1_inventory_entry is not None:
            require(
                sha256(p1_path) == p1_inventory_entry["sha256"].upper(),
                "Same-state table differs from the archived copy",
                failures,
            )

    expected_figures = {
        f"fig{number}_{stem}.{suffix}"
        for number, stem in [
            (1, "workflow_comparison"),
            (2, "dataset_construction"),
            (4, "offline_operator_metrics"),
            (5, "offline_vs_closed_loop"),
            (6, "pure_operator_by_ef"),
            (7, "fno_speedup_error_pareto"),
            (8, "iv_curve_comparison"),
            (9, "residual_convergence_case"),
            (10, "profile_comparison_case"),
            (11, "error_heatmap"),
            (12, "p1_density_vs_potential_transfer"),
            (13, "offline_dataset_distribution"),
        ]
        for suffix in ("pdf", "png")
    }
    for name in sorted(expected_figures):
        path = FIGURES / name
        require(path.is_file() and path.stat().st_size > 1000, f"Missing or empty figure: {path}", failures)

    checkpoint = MLP_RUN / "checkpoints" / "mlp_offline_best" / "overall_best_n_operator_full.pt"
    checkpoint_entry = archive_inventory.get(ARCHIVE_CHECKPOINT_PATH)
    require(
        checkpoint_entry is not None,
        f"Checkpoint is absent from archive inventory: {ARCHIVE_CHECKPOINT_PATH}",
        failures,
    )
    if checkpoint_entry is not None:
        require(
            checkpoint_entry["sha256"].upper() == EXPECTED_MLP_SHA,
            "Archived MLP checkpoint hash mismatch",
            failures,
        )
    if checkpoint.is_file():
        require(sha256(checkpoint) == EXPECTED_MLP_SHA, "MLP checkpoint hash mismatch", failures)

    theory_path = REPORTS / "theory_diagnostics.json"
    require(theory_path.is_file(), f"Missing theory diagnostics: {theory_path}", failures)
    if theory_path.is_file():
        diagnostics = json.loads(theory_path.read_text(encoding="utf-8"))
        require(diagnostics.get("status") == "PASS", "Theory diagnostics did not pass", failures)
        sensitivity = diagnostics.get("sensitivity", {})
        require(
            int(sensitivity.get("selected_model_pairs", -1)) == 200,
            "Selected MLP/FNO sensitivity pair count changed",
            failures,
        )
        require(
            math.isclose(
                float(sensitivity.get("selected_max_observed_over_bound", math.nan)),
                0.5215290996004471,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ),
            "Selected MLP/FNO sensitivity-bound ratio changed",
            failures,
        )

    manifest_rows = verify_manifest(failures)
    result = {
        "status": "PASS" if not failures else "FAIL",
        "manifest_rows": manifest_rows,
        "strategy_summary_rows": len(summary),
        "strategy_by_ef_rows": len(by_ef),
        "strategy_detail_rows": len(detail),
        "simple_baseline_detail_rows": len(baseline_detail),
        "repeated_timing_run_rows": len(repeated_by_run),
        "uniform_1e6_mlp_cases": len(mlp_rows),
        "uniform_1e6_mlp_strict_converged": sum(as_bool(row["strict_converged"]) for row in mlp_rows),
        "uniform_1e6_mlp_within_2001": sum(
            as_bool(row["strict_converged"]) and int(row["iterations"]) <= 2001
            for row in mlp_rows
        ),
        "same_state_rows": len(p1_detail),
        "generated_figure_files": len(expected_figures),
        "mlp_checkpoint_sha256": EXPECTED_MLP_SHA,
        "failures": failures,
    }
    (REPORTS / "release_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# Public release verification",
        "",
        f"Status: **{result['status']}**",
        "",
        f"- Manifest files verified: {manifest_rows}.",
        f"- Strategy tables: {len(detail)} detail, {len(by_ef)} by-Ef, {len(summary)} summary rows.",
        f"- Simple controls: {len(baseline_detail)} detail rows; repeated timing: {len(repeated_by_run)} run summaries.",
        f"- Uniform-1e-6 MLP: {result['uniform_1e6_mlp_strict_converged']}/144 strict; {result['uniform_1e6_mlp_within_2001']}/144 within 2001 updates.",
        f"- Same-state probe rows: {len(p1_detail)}.",
        f"- Generated figure files: {len(expected_figures)}.",
        "- Manuscript files: intentionally excluded.",
    ]
    if failures:
        report_lines.extend(["", "## Failures", ""])
        report_lines.extend(f"- {failure}" for failure in failures)
    (REPORTS / "release_verification.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
