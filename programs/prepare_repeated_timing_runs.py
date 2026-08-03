from __future__ import annotations

import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PROJECT_NEW = PACKAGE_ROOT.parent
OUTPUT_ROOT = PACKAGE_ROOT / "experiments" / "timing_repeats_r2025b_20260804"
SOURCE_ROOTS = [
    PROJECT_NEW / "strategies",
    PACKAGE_ROOT / "data" / "strategy_code",
]

STRATEGIES = [
    "traditional",
    "FNO_pure_operator",
    "FNO_nn_guided_damping",
    "FNO_defect_corrected_nn_burst",
    "FNO_continuation_short_nn_correction",
    "FNO_fixed_1nn_then_traditional",
    "FNO_fixed_10nn_then_traditional",
]
REPEATS = 3
BIAS_EXPRESSION = "0:0.01:0.05"


def locate_source(strategy: str) -> Path:
    for root in SOURCE_ROOTS:
        candidate = root / strategy
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find {strategy} under: "
        + ", ".join(str(root) for root in SOURCE_ROOTS)
    )


def prepare_copy(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix.lower() in {".m", ".py"}:
            shutil.copy2(path, target / path.name)

    dlmd = target / "dlmd.m"
    text = dlmd.read_text(encoding="utf-8", errors="replace")
    if "0:0.01:0.35" not in text:
        raise RuntimeError(f"Could not locate the full bias grid in {dlmd}")
    text = text.replace("0:0.01:0.35", BIAS_EXPRESSION, 1)
    dlmd.write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    entries = []
    for strategy in STRATEGIES:
        source = locate_source(strategy)
        for repeat in range(1, REPEATS + 1):
            target = OUTPUT_ROOT / strategy / f"repeat_{repeat:02d}"
            prepare_copy(source, target)
            entries.append(
                {
                    "strategy": strategy,
                    "repeat": repeat,
                    "source": str(source),
                    "target": str(target),
                    "bias_expression": BIAS_EXPRESSION,
                    "ef_values_eV": [0.023953, 0.067097, 0.098348, 0.123456],
                    "expected_conditions": 24,
                }
            )

    manifest = {
        "purpose": "Three repeated implementation-level timing passes on a common 24-condition subset.",
        "matlab_version": "R2025b",
        "warmup": "One unrecorded FNO prediction before dlmd for neural strategies; no warmup for traditional.",
        "entries": entries,
    }
    (OUTPUT_ROOT / "timing_run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(entries)} timing-run directories under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
