# Start fine-tuning only after the last S1 learning-curve replication.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][int]$PreviousId,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot 'run05'
$exe = (Resolve-Path -LiteralPath $Python).Path
$matlab = (Get-Command 'matlab.exe').Source
$previous = Get-Process -Id $PreviousId -ErrorAction SilentlyContinue
if ($previous -and $previous.ProcessName -ne 'python') { throw 'Wrong predecessor process' }
$pidEvidence = Select-String -LiteralPath 'run04/queue.log' -Pattern "^Trainer PID $PreviousId at "
if (-not $pidEvidence) { throw 'Expected S1 predecessor not found in its log' }
$jobs = @('FNO_50','MLP_49')
foreach ($j in $jobs) {
    foreach ($file in "collect/full/$j/pass.mat","evaluation/tests/$j/pass.mat") {
        if (-not (Test-Path -LiteralPath (Join-Path $root $file))) { throw "Incomplete trial or labels: $file" }
    }
    $expected = if ($j -eq 'FNO_50') { 4 } else { 3 }
    $test = Get-ChildItem -LiteralPath (Join-Path $root "tests/$j") -Filter done.json -Recurse
    if ($test.Count -ne $expected) { throw "Missing trial weights: $j" }
}
$recipe = (Get-FileHash -LiteralPath 'nn20.py' -Algorithm SHA256).Hash
$matlabSource = (Get-FileHash -LiteralPath 'aggregate20.m' -Algorithm SHA256).Hash
Write-Output "Both aggregation trials ready. Waiting for S1 Python PID $PreviousId."
if ($CheckOnly) { return }
$lock = [System.IO.File]::Open((Join-Path $root 'queue.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    foreach ($job in $jobs) {
        foreach ($suffix in 'training.log','errors.log','evaluation.log') {
            if (Test-Path -LiteralPath (Join-Path $root "$job.$suffix")) { throw "Review old logs before resuming $job" }
        }
    }
    if ($previous -and -not $previous.WaitForExit(86400000)) { throw 'S1 training timeout' }
    $marker = Get-Content -LiteralPath 'run04/training.log' -Encoding utf8 -Tail 1
    if ($marker -notmatch '^SUPPLEMENT_TRAINING_COMPLETE smoke=\s+False$') { throw 'Missing S1 success marker' }
    $prior = Get-ChildItem -LiteralPath 'run04/models' -Recurse -Filter done.json
    if ($prior.Count -ne 10) { throw 'Missing S1 checkpoints' }
    foreach ($f in $prior) {
        $m = Get-Content -LiteralPath $f.FullName -Raw -Encoding utf8 | ConvertFrom-Json
        $epochs = if ($m.key.run -like 'cos_*') { 2000 } else { 1500 }
        if ($m.key.smoke -or $m.epochs -ne $epochs) { throw "Unexpected checkpoint: $f" }
    }
    foreach ($job in $jobs) {
        if ($recipe -ne (Get-FileHash -LiteralPath 'nn20.py').Hash) { throw 'Training file changed' }
        $proc = Start-Process -FilePath $exe -ArgumentList "-B -u nn20.py $job" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root "$job.training.log") -RedirectStandardError (Join-Path $root "$job.errors.log")
        Write-Output "Training $job PID $($proc.Id) at $(Get-Date -Format s)"
        $proc.WaitForExit()
        if ($proc.ExitCode -ne 0) { throw "Training failed: $job $($proc.ExitCode)" }
        $marker = Get-Content -LiteralPath (Join-Path $root "$job.training.log") -Tail 1
        if ($marker -ne "AGGREGATION_TRAINED $job smoke False") { throw "Missing marker for $job" }
    }
    foreach ($job in $jobs) {
        if ($matlabSource -ne (Get-FileHash -LiteralPath 'aggregate20.m').Hash) { throw 'Evaluation file changed' }
        $options = '-wait -singleCompThread -logfile run05/{0}.evaluation.log -batch "aggregate20(''{0}'',false)"' -f $job
        $proc = Start-Process -FilePath $matlab -ArgumentList $options -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
        Write-Output "Evaluating $job PID $($proc.Id) at $(Get-Date -Format s)"
        $proc.WaitForExit()
        if ($proc.ExitCode -ne 0) { throw "Evaluation failed: $job $($proc.ExitCode)" }
        if (-not (Test-Path -LiteralPath (Join-Path $root "evaluation/models/$job/pass.mat"))) { throw "Missing evaluation marker: $job" }
    }
    Write-Output 'AGGREGATION_QUEUE_COMPLETE'
} finally {
    $lock.Dispose()
}
