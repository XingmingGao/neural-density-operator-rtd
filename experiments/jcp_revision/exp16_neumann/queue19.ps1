# Queue the independent S1 training behind the validated main GPU run.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][int]$MainProcessId,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot 'run04'
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$matlabPath = (Get-Command 'matlab.exe').Source
$main = Get-Process -Id $MainProcessId -ErrorAction SilentlyContinue
if ($main -and $main.ProcessName -ne 'python') { throw 'Unexpected main worker' }
if (-not (Test-Path -LiteralPath 'run04/evaluate/trial/pass.mat')) { throw 'Inference test missing' }
$trials = Get-ChildItem -LiteralPath 'run04/trial' -Recurse -Filter done.json
if ($trials.Count -ne 10) { throw 'Expected ten supplement trials' }
$primary = Get-ChildItem -LiteralPath 'run02/models' -Recurse -Filter done.json
Write-Output "Ready: trials $($trials.Count); main models $($primary.Count)/10; predecessor $MainProcessId"
if ($CheckOnly) { return }
$lock = [System.IO.File]::Open((Join-Path $root 'queue.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    foreach ($log in 'training.log','evaluation.log','errors.log') {
        if (Test-Path -LiteralPath (Join-Path $root $log)) { throw 'Existing run04 logs: verify manually before resume.' }
    }
    if ($main -and -not $main.WaitForExit(86400000)) { throw 'Main worker timeout' }
    $primary = Get-ChildItem -LiteralPath 'run02/models' -Recurse -Filter done.json
    $marker = Get-Content -LiteralPath 'run02/training.log' -Tail 1 -Encoding UTF8
    if ($marker -ne 'TRAINING_COMPLETE' -or $primary.Count -ne 10) { throw 'Main worker incomplete' }
    foreach ($file in $primary) {
        $m = Get-Content -LiteralPath $file.FullName -Raw -Encoding utf8 | ConvertFrom-Json
        if ($m.epochs -ne 1500) { throw "Wrong budget: $file" }
    }
    $trainer = Start-Process -FilePath $pythonPath -ArgumentList '-B -u nn19.py all' -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru -RedirectStandardOutput (Join-Path $root 'training.log') -RedirectStandardError (Join-Path $root 'errors.log')
    Write-Output "Trainer PID $($trainer.Id) at $(Get-Date -Format s)"
    # Delay MATLAB startup until the first real, validated checkpoint exists.
    while (-not (Test-Path -LiteralPath 'run04/models/dual_MLP_1/done.json')) {
        if ($trainer.WaitForExit(30000)) { throw "Trainer exited early $($trainer.ExitCode)" }
    }
    $evaluator = Start-Process -FilePath $matlabPath -ArgumentList '-wait -singleCompThread -logfile run04/evaluation.log -batch "supplement19(false)"' -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru
    Write-Output "Evaluator PID $($evaluator.Id) at $(Get-Date -Format s)"
    $trainer.WaitForExit()
    if ($trainer.ExitCode -ne 0) { throw "Training failed: $($trainer.ExitCode)" }
    $evaluator.WaitForExit()
    if ($evaluator.ExitCode -ne 0) { throw "Evaluation failed: $($evaluator.ExitCode)" }
    if (-not (Test-Path -LiteralPath 'run04/evaluate/models/pass.mat')) { throw 'Evaluation marker missing' }
    Write-Output 'QUEUE_COMPLETE'
} finally {
    $lock.Dispose()
}
