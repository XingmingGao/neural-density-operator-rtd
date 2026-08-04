param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

& $PythonExe (Join-Path $PSScriptRoot "analyze_strategy_results_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Strategy analysis failed." }

$releaseRoot = Split-Path $PSScriptRoot -Parent
$offlineRawRoot = Join-Path (Split-Path $releaseRoot -Parent) "spatial_refinement_training_data\mat_runs"
if (Test-Path -LiteralPath $offlineRawRoot) {
    & $PythonExe (Join-Path $PSScriptRoot "build_offline_dataset_audit.py")
    if ($LASTEXITCODE -ne 0) { throw "Offline dataset audit failed." }
} else {
    Write-Host "Raw offline trajectories are absent; retaining the distributed dataset-audit tables."
}

$timingRoot = Join-Path $releaseRoot "experiments\timing_repeats_r2025b_20260804"
if (Test-Path -LiteralPath $timingRoot) {
    & $PythonExe (Join-Path $PSScriptRoot "analyze_p1_baselines_and_timing.py")
    if ($LASTEXITCODE -ne 0) { throw "Baseline and repeated-timing analysis failed." }
} else {
    Write-Host "Raw v1.1.0 timing records are absent; retaining the distributed processed timing tables."
}

& $PythonExe (Join-Path $PSScriptRoot "build_reproducibility_audit.py")
if ($LASTEXITCODE -ne 0) { throw "Reproducibility audit failed." }

$fullGridRoot = Join-Path $releaseRoot "experiments\full_grid_r2025b_20260804"
if (Test-Path -LiteralPath $fullGridRoot) {
    & $PythonExe (Join-Path $PSScriptRoot "audit_full_grid_r2025b_rerun.py")
    if ($LASTEXITCODE -ne 0) { throw "Full-grid R2025b rerun audit failed." }
} else {
    Write-Host "Full-grid MAT records are absent; retaining the distributed rerun-audit tables."
}

& $PythonExe (Join-Path $PSScriptRoot "theory_diagnostics.py")
if ($LASTEXITCODE -ne 0) { throw "Theory diagnostics failed." }

& $PythonExe (Join-Path $PSScriptRoot "generate_paper_figures_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Manifest generation failed." }

& $PythonExe (Join-Path $PSScriptRoot "verify_release.py")
if ($LASTEXITCODE -ne 0) { throw "Release verification failed." }

Write-Host "Statistics, diagnostics, figures, and release verification completed successfully."
