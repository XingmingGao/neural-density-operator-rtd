param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

& $PythonExe (Join-Path $PSScriptRoot "analyze_strategy_results_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Strategy analysis failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_reproducibility_audit.py")
if ($LASTEXITCODE -ne 0) { throw "Reproducibility audit failed." }

& $PythonExe (Join-Path $PSScriptRoot "theory_diagnostics.py")
if ($LASTEXITCODE -ne 0) { throw "Theory diagnostics failed." }

& $PythonExe (Join-Path $PSScriptRoot "generate_paper_figures_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Manifest generation failed." }

& $PythonExe (Join-Path $PSScriptRoot "verify_release.py")
if ($LASTEXITCODE -ne 0) { throw "Release verification failed." }

Write-Host "Statistics, diagnostics, figures, and release verification completed successfully."
