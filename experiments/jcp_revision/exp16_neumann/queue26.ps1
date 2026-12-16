[CmdletBinding()]
param([int]$PreviousId,[switch]$CheckOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$exe=(Get-Command matlab.exe).Source
$pre=$null
if ($PreviousId) {
    $pre=Get-Process -Id $PreviousId -ErrorAction SilentlyContinue
    if ($pre -and $pre.ProcessName -ne 'matlab') {throw 'Wrong predecessor'}
}
$root=Join-Path $PSScriptRoot 'run08'
$guard=Get-FileHash -LiteralPath 'timing26.m','solve17.m','solve_path16.m','nn16.py','control24.m','panel24.m'
foreach ($file in 'run02/mixed/core/pass.mat','run02/mixed/variants/pass.mat','run07/extras/complete.mat','run01/dataset.mat'){
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {throw "Missing $file"}
}
foreach ($job in 'FNO_50','C_50','FNO_1','FNO_2','C_1','C_2'){
    $meta=Get-Content -LiteralPath "run01/models/$job/done.json" -Encoding utf8 -Raw | ConvertFrom-Json
    if ($meta.epochs -ne 1500 -or $meta.key.job -ne $job -or $meta.weights -ne (Get-FileHash -LiteralPath "run01/models/$job/best.pt").Hash) {throw "Bad checkpoint $job"}
}
Write-Output "Verified six weights and source inputs at $(Get-Date -Format s); prior process $PreviousId"
if ($CheckOnly) {return}
if (!(Test-Path -LiteralPath $root)) {[void](New-Item -ItemType Directory -Path $root)}
$lock=[System.IO.File]::Open((Join-Path $root 'queue.lock'),'OpenOrCreate','ReadWrite','None')
try {
    if ($pre) { $pre.WaitForExit() }
    foreach ($stage in 'ranking','confirmation','subset','original','classical'){
        foreach ($artifact in 'complete.mat','attempts.csv','summary.csv'){
            if (!(Test-Path -LiteralPath "run07/$stage/$artifact")) {throw "Incomplete run07 $stage/$artifact"}
        }
    }
    foreach ($mode in 'trial','full'){
        foreach ($tag in 'aa','short','half'){
            $marker="run08/$tag/$mode/complete.mat"
            if (Test-Path -LiteralPath $marker) {continue}
            foreach ($f in $guard) {
                if ((Get-FileHash -LiteralPath $f.Path).Hash -ne $f.Hash) {throw "Changed source $($f.Path)"}
            }
            while (Get-Process -Name 'MATLAB','python','pythonw' -ErrorAction SilentlyContinue) {
                Write-Output "Waiting for other MATLAB/Python processes $(Get-Date -Format s)"
                Start-Sleep -Seconds 60
            }
            $trial=($mode -eq 'trial').ToString().ToLowerInvariant()
            $log="run08/"+$tag+"_"+$mode+"_"+(Get-Date -Format 'yyyyMMdd_HHmmss')+".log"
            $arg="-wait -singleCompThread -logfile $log -batch ""timing26('$tag',$trial)"""
            $proc=Start-Process -FilePath $exe -ArgumentList $arg -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
            Write-Output "Started $tag $mode PID $($proc.Id) $(Get-Date -Format s) $log"
            while (!$proc.WaitForExit(5000)) {
                $running=@(Get-Process -Name 'MATLAB','python','pythonw' -ErrorAction SilentlyContinue)
                if ($running.Count -gt 2 -or ($running.ProcessName -match '^python')) {
                    Write-Output "OVERLAP $tag $mode $(Get-Date -Format s) PIDs $($running.Id -join ',')"
                }
            }
            if ($proc.ExitCode -ne 0 -or !(Test-Path -LiteralPath $marker)) {throw "Review $tag $mode log: $log"}
            Write-Output "Completed $tag $mode $(Get-Date -Format s)"
        }
    }
    Write-Output "ALL_TIMINGS_COMPLETE $(Get-Date -Format s)"
} finally {
    $lock.Dispose()
}
