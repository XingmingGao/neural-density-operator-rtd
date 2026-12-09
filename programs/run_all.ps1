param(
    [string]$PythonExe = "python",
    [string]$PaperDirectory = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$Paper = $PaperDirectory
$TexNames = @(
    "manuscript_density_operator_english_method_tmm_revised_p0_p1_updated_local_pathwise_theory.tex",
    "manuscript_density_operator_chinese_method_tmm_revised_p0_p1_updated_local_pathwise_theory.tex"
)

& $PythonExe (Join-Path $PSScriptRoot "analyze_strategy_results_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Strategy analysis failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_offline_dataset_audit.py")
if ($LASTEXITCODE -ne 0) { throw "Offline dataset audit failed." }

& $PythonExe (Join-Path $PSScriptRoot "analyze_p1_baselines_and_timing.py")
if ($LASTEXITCODE -ne 0) { throw "Baseline and repeated-timing analysis failed." }

& $PythonExe (Join-Path $PSScriptRoot "build_reproducibility_audit.py")
if ($LASTEXITCODE -ne 0) { throw "Reproducibility audit failed." }

& $PythonExe (Join-Path $PSScriptRoot "theory_diagnostics.py")
if ($LASTEXITCODE -ne 0) { throw "Theory diagnostics failed." }

& $PythonExe (Join-Path $PSScriptRoot "generate_paper_figures_summit.py")
if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }

if ($Paper) {
Push-Location $Paper
try {
    foreach ($TexName in $TexNames) {
        & xelatex -interaction=nonstopmode $TexName
        if ($LASTEXITCODE -ne 0) { throw "First XeLaTeX pass failed for $TexName." }
        & xelatex -interaction=nonstopmode $TexName
        if ($LASTEXITCODE -ne 0) { throw "Second XeLaTeX pass failed for $TexName." }
    }
}
finally {
    Pop-Location
}
}

& $PythonExe (Join-Path $PSScriptRoot "build_manifest.py")
if ($LASTEXITCODE -ne 0) { throw "Manifest generation failed." }

if ($Paper) {
    & $PythonExe (Join-Path $PSScriptRoot "verify_summit.py") --paper-dir $Paper
} else {
    & $PythonExe (Join-Path $PSScriptRoot "verify_summit.py")
}
if ($LASTEXITCODE -ne 0) { throw "Summit verification failed." }

Write-Host "Summit reproduction and verification completed successfully."
