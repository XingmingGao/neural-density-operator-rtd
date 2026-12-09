param(
    [string]$Python = 'python',
    [switch]$CheckOnly,
    [string]$Case,
    [switch]$FullGrid,
    [string]$Output,
    [int]$Threads = 1,
    [switch]$NoPlots
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf) -and -not (Get-Command -Name $Python -CommandType Application -ErrorAction SilentlyContinue)) {
    throw "Python not found: $Python. Specify -Python with an environment containing torch, numpy, scipy and matplotlib."
}
if ($Case -and $FullGrid) { throw '-Case and -FullGrid are mutually exclusive.' }
$arguments = @('-B', (Join-Path $PSScriptRoot 'diagnose_fno.py'))
if ($CheckOnly) { $arguments += '--check-inputs' } else { $arguments += '--run' }
if ($Case) { $arguments += @('--case', $Case) }
if ($FullGrid) { $arguments += '--full-grid' }
if ($Output) { $arguments += @('--output', $Output) }
if ($NoPlots) { $arguments += '--no-plots' }
$arguments += @('--threads', [string]$Threads)
& $Python @arguments
$diagnosticExitCode = $LASTEXITCODE
if ($diagnosticExitCode -eq 2) {
    Write-Warning 'Diagnostic completed with review flags. Results are saved; inspect quality_warnings in summary.csv and reconstruction.json. Exit code 2 is preserved for automation. No experiment rerun is needed just to address this message.' -WarningAction Continue
} elseif ($diagnosticExitCode -ne 0) {
    throw "Diagnostic failed or was interrupted (exit code $diagnosticExitCode). Inspect the preceding error and any failure.txt in the new output directory; partial results are preserved."
}
