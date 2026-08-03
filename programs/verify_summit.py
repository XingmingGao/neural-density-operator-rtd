from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import scipy.io as sio


ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
DATA = ROOT / "data"
DERIVED = DATA / "derived"
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "manifest" / "file_inventory.csv"
TEX = PAPER / "manuscript.tex"
PDF = TEX.with_suffix(".pdf")
LOG = TEX.with_suffix(".log")
EXPECTED_MLP_SHA = (
    "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
)
MLP_RUN = ROOT / "experiments" / "mlp_pure_operator_uniform_1e6_20260803"
MLP_REPLICATE = (
    ROOT
    / "experiments"
    / "mlp_pure_operator_uniform_1e6_20260803_replicate_Ef0p123456"
)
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


def pdf_page_count(path: Path) -> int:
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
    if LOG.is_file():
        text = LOG.read_text(encoding="utf-8", errors="replace")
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
            int(
                secant_diagnostics.get(
                    "converged_conditions_with_ratio_above_one", -1
                )
            )
            == 1,
            "Directional secant expansion count changed",
            failures,
        )

    tex_text = TEX.read_text(encoding="utf-8")
    figure_refs = re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",
        tex_text,
    )
    require(len(figure_refs) == 15, f"Expected 15 figure references, found {len(figure_refs)}", failures)
    for reference in figure_refs:
        relative = reference.replace("\\_", "_")
        path = PAPER / relative
        require(
            path.is_file() and path.stat().st_size > 1000,
            f"Missing or empty referenced figure: {path}",
            failures,
        )

    tex_lines = tex_text.splitlines()
    intentional_post_display_paragraphs = (
        "The training, validation, and test sets are partitioned",
        "The 1139 trajectories are partitioned at the case level",
        "At each self-consistent step, the current potential",
    )
    for index, line in enumerate(tex_lines):
        if line.strip() == "\\[" and index > 0:
            require(
                bool(tex_lines[index - 1].strip()),
                f"Blank line before display math at TeX line {index + 1}",
                failures,
            )
        if (
            line.strip() == "\\]"
            and index + 1 < len(tex_lines)
            and not tex_lines[index + 1].strip()
        ):
            next_text = next(
                (
                    candidate.strip()
                    for candidate in tex_lines[index + 2 :]
                    if candidate.strip()
                ),
                "",
            )
            require(
                next_text.startswith(intentional_post_display_paragraphs),
                (
                    "Unexpected paragraph break after display math at "
                    f"TeX line {index + 1}: {next_text[:80]}"
                ),
                failures,
            )

    stale_patterns = [
        r"72/144",
        r"MLP.{0,100}(?:unstable|non-finite)",
        r"14\.990",
        r"0\.125 s",
        r"6\.692\\times10\^\{-3\}",
    ]
    for pattern in stale_patterns:
        require(
            re.search(pattern, tex_text, flags=re.IGNORECASE) is None,
            f"Stale manuscript pattern remains: {pattern}",
            failures,
        )
    for phrase in [
        "Conditional Stability Analysis for the Discrete Poisson--Newton Update",
        "\\begin{lemma}[Discrete density-to-potential sensitivity]",
        "\\begin{proposition}[Conditional learned-map perturbation bound]",
        "\\begin{corollary}[Residual-to-physical-error estimate]",
        "\\begin{proposition}[Sufficient local Jacobian condition]",
        "\\begin{proposition}[Conditional learned-burst and exact-correction bound]",
        "\\begin{proof}",
        "\\end{proof}",
        "Proposition~\\ref{prop:conditional_perturbation}",
        "Lemma~\\ref{lem:poisson_sensitivity}",
        "Proposition~\\ref{prop:jacobian_contraction}",
        "Proposition~\\ref{prop:hybrid_cycle}",
        "5.810\\times10^{-12}",
        "1.1100",
        "100/144 & 108/144",
        "fig1\\_workflow\\_comparison.pdf",
        "fig2\\_dataset\\_construction.pdf",
        "fig3a\\_mlp\\_density\\_operator\\_image2.png",
        "fig3b\\_unet\\_density\\_operator\\_image2.png",
        "fig3c\\_deeponet\\_density\\_operator\\_image2.png",
        "fig3d\\_fno\\_density\\_operator\\_image2.png",
        "fig12\\_p1\\_density\\_vs\\_potential\\_transfer.pdf",
        "Intel Core i9-13900KF",
        "NVIDIA GeForce RTX~4070",
        "10.1109/T-ED.1964.15364",
        "10.1017/CBO9781139164313",
        "10.1016/j.jcp.2012.12.009",
        "10.1103/PhysRevB.108.195143",
        "10.1016/j.sse.2022.108468",
        "10.1109/EDTM61175.2025.11040268",
        "10.1145/3648506",
        "10.1587/elex.17.20190739",
        "https://openreview.net/forum?id=c8P9NQVtmnO",
        "Neural operator: Learning maps between function spaces with applications to PDEs",
        "https://www.jmlr.org/papers/v24/21-1524.html",
        "vol.~33, pp.~6111--6122",
        "https://proceedings.neurips.cc/paper/2020/hash/43e4e6a6f341e00671e123714de019a8-Abstract.html",
        "797 training, 171 validation, and 171 test cases",
        "100 cases satisfy the strict criterion within 2001 updates and 108 do so under the extended budget",
        "18.723 & 5.228",
    ]:
        require(phrase in tex_text, f"Required manuscript content missing: {phrase}", failures)
    require(
        "10.1109/T-ED.1964.15264" not in tex_text,
        "Obsolete incorrect Gummel DOI remains in the manuscript",
        failures,
    )
    require(
        "arxiv.org" not in tex_text.lower(),
        "An arXiv URL remains although a formal publication record is available",
        failures,
    )
    require(
        tex_text.count("\\begin{proof}") == 5
        and tex_text.count("\\end{proof}") == 5,
        "Expected five complete proof environments",
        failures,
    )
    require(
        tex_text.count("\\begin{algorithm}") == 3
        and tex_text.count("\\end{algorithm}") == 3,
        "Expected three complete hybrid-strategy algorithms",
        failures,
    )
    for phrase in ["P0 rerun", "archived P1", "historical MLP"]:
        require(
            phrase not in tex_text,
            f"Internal audit wording remains in manuscript: {phrase}",
            failures,
        )
    require(
        "certifies convergence to a fixed point" not in tex_text,
        "Overstated residual-convergence claim remains in the manuscript",
        failures,
    )
    cite_keys = {
        key.strip()
        for group in re.findall(r"\\cite\{([^}]+)\}", tex_text)
        for key in group.split(",")
    }
    bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex_text))
    require(
        cite_keys == bib_keys,
        (
            "Citation/bibliography key mismatch: "
            f"undefined={sorted(cite_keys - bib_keys)}, "
            f"uncited={sorted(bib_keys - cite_keys)}"
        ),
        failures,
    )

    figure_code = (
        ROOT / "programs" / "generate_paper_figures_summit.py"
    ).read_text(encoding="utf-8")
    for function_name in [
        "def fig1_workflow_comparison()",
        "def fig2_dataset_construction()",
    ]:
        require(
            function_name in figure_code,
            f"Missing programmatic schematic generator: {function_name}",
            failures,
        )
    require(
        "fig1_workflow_comparison,\n        fig2_dataset_construction,"
        in figure_code,
        "Figure 1-2 generators are not registered in generate_all()",
        failures,
    )
    require(
        'strategies = ["traditional", "MLP_pure_operator"] + FNO_STRATEGY_DIRS'
        in figure_code,
        "Fig. 8 strategy list does not include MLP_pure_operator",
        failures,
    )
    case_block = figure_code.split("CASE_STRATEGIES = [", 1)[1].split("]", 1)[0]
    require(
        '"MLP_pure_operator"' in case_block,
        "Fig. 9-10 representative strategy list does not include MLP_pure_operator",
        failures,
    )
    require(
        '"mlp_pure_operator_uniform_1e6_20260803"'
        in figure_code,
        "Figure script does not point MLP cases to the packaged uniform-1e-6 results",
        failures,
    )

    require(PDF.is_file(), f"Missing compiled paper: {PDF}", failures)
    pages = pdf_page_count(PDF) if PDF.is_file() else 0
    require(pages == 27, f"Expected 27 PDF pages, found {pages}", failures)
    require(LOG.is_file(), f"Missing XeLaTeX log: {LOG}", failures)
    if LOG.is_file():
        log_text = LOG.read_text(encoding="utf-8", errors="replace")
        for warning in [
            "LaTeX Warning",
            "Overfull \\hbox",
            "Underfull \\hbox",
            "Undefined control sequence",
            "! LaTeX Error",
        ]:
            require(warning not in log_text, f"Compile log contains: {warning}", failures)

    manifest_rows = verify_manifest(failures)
    result = {
        "status": "PASS" if not failures else "FAIL",
        "manifest_rows": manifest_rows,
        "strategy_summary_rows": len(summary),
        "strategy_by_ef_rows": len(by_ef),
        "strategy_detail_rows": len(detail),
        "uniform_1e6_mlp_cases": len(mlp_rows),
        "uniform_1e6_mlp_strict_converged": sum(
            as_bool(row["strict_converged"]) for row in mlp_rows
        ),
        "uniform_1e6_mlp_within_2001": sum(
            as_bool(row["strict_converged"]) and int(row["iterations"]) <= 2001
            for row in mlp_rows
        ),
        "highest_ef_replicate_cases": len(replicate_high_ef),
        "p1_detail_rows": len(p1_detail),
        "referenced_figures": len(figure_refs),
        "citation_keys": len(cite_keys),
        "proved_propositions": tex_text.count("\\begin{proposition}"),
        "proved_lemmas": tex_text.count("\\begin{lemma}"),
        "proved_corollaries": tex_text.count("\\begin{corollary}"),
        "proof_environments": tex_text.count("\\begin{proof}"),
        "pdf_pages": pages,
        "mlp_checkpoint_sha256": EXPECTED_MLP_SHA,
        "failures": failures,
        "output_hashes": {
            "tex_sha256": sha256(TEX),
            "pdf_sha256": sha256(PDF) if PDF.is_file() else "",
            "strategy_summary_sha256": sha256(DERIVED / "strategy_summary.csv"),
            "strategy_by_ef_sha256": sha256(DERIVED / "strategy_by_ef.csv"),
            "strategy_detail_sha256": sha256(DERIVED / "strategy_detail.csv"),
        },
    }
    (REPORTS / "summit_verification.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    report_lines = [
        "# Summit package verification",
        "",
        f"Status: **{result['status']}**",
        "",
        f"- Manifest files verified: {manifest_rows}.",
        f"- Strategy data: {len(detail)} detail, {len(by_ef)} by-Ef, {len(summary)} summary rows.",
        (
            "- Uniform-1e-6 MLP cases: "
            f"{len(mlp_rows)}/144; strict finite {result['uniform_1e6_mlp_strict_converged']}/144; "
            f"within 2001 updates {result['uniform_1e6_mlp_within_2001']}/144."
        ),
        f"- Highest-Ef independent replicate records matched: {len(replicate_high_ef)}/36.",
        f"- Same-state probe rows: {len(p1_detail)}.",
        f"- Paper figures referenced: {len(figure_refs)}.",
        f"- Citation keys matched: {len(cite_keys)}.",
        (
            "- Proved results: "
            f"{result['proved_propositions']} propositions, "
            f"{result['proved_lemmas']} lemma, "
            f"{result['proved_corollaries']} corollary."
        ),
        f"- Complete proof environments: {result['proof_environments']}.",
        f"- Theory sensitivity rows: {len(sensitivity_rows)}.",
        f"- Directional secant rows: {len(secant_rows)}.",
        f"- Compiled PDF pages: {pages}.",
        f"- MLP checkpoint SHA-256: `{EXPECTED_MLP_SHA}`.",
    ]
    if failures:
        report_lines.extend(["", "## Failures", ""])
        report_lines.extend(f"- {failure}" for failure in failures)
    (REPORTS / "summit_verification.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
