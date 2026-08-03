param(
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Paper = Join-Path $Root "paper"
$TexName = "manuscript.tex"

& $PythonExe (Join-Path $PSScriptRoot "analyze_strategy_results_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Strategy analysis failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_reproducibility_audit.py")
if ($LASTEXITCODE -ne 0) { throw "Reproducibility audit failed." }

& $PythonExe (Join-Path $PSScriptRoot "theory_diagnostics.py")
if ($LASTEXITCODE -ne 0) { throw "Theory diagnostics failed." }

& $PythonExe (Join-Path $PSScriptRoot "generate_paper_figures_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }

Push-Location $Paper
try {
    & xelatex -interaction=nonstopmode $TexName
    if ($LASTEXITCODE -ne 0) { throw "First XeLaTeX pass failed." }
    & xelatex -interaction=nonstopmode $TexName
    if ($LASTEXITCODE -ne 0) { throw "Second XeLaTeX pass failed." }
}
finally {
    Pop-Location
}

& $PythonExe (Join-Path $PSScriptRoot "build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Manifest generation failed." }

& $PythonExe (Join-Path $PSScriptRoot "verify_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Summit verification failed." }

Write-Host "Summit reproduction and verification completed successfully."
