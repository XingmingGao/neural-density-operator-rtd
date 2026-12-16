[CmdletBinding()]
param([int]$After=0,[switch]$CheckOnly)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$exe=(Get-Command matlab.exe).Source
$before=$null
if($After){
    $before=Get-Process -Id $After -ErrorAction SilentlyContinue
    if($before -and $before.ProcessName -ne 'pwsh'){throw 'Wrong prior queue process'}
}
function Get-Plan([string]$tag) {
    $log=Get-Content -LiteralPath 'run08/queue.log' -Encoding utf8
    $starts=@($log | Where-Object { $_ -match "^Started $tag full PID " })
    $ends=@($log | Where-Object { $_ -match "^Completed $tag full " })
    if ($starts.Count -ne 1 -or $ends.Count -ne 1 -or !(Test-Path -LiteralPath "run08/$tag/full/complete.mat")){
        throw "Check original $tag timing completion"
    }
    $start=$starts[0] -split ' '
    $left=[datetime]::Parse($start[5])
    $path=$start[6]
    $lines=Get-Content -LiteralPath $path -Encoding utf8
    if($lines[-1] -notmatch "^TIMING_COMPLETE $tag trial=0 rows="){throw "Incomplete log: $path"}
    $hits=@($log | Where-Object { $_ -match "^OVERLAP $tag full " } | ForEach-Object {
        [datetime]::Parse(($_ -split ' ')[3])
    })
    foreach ($k in 1..3){
        $end=($lines | Where-Object {$_ -match " $tag p$k c3 .+ mismatches=0$"} | Select-Object -Last 1)
        if(!$end){throw "Missing pass $k in $path"}
        $right=[datetime]::ParseExact($end.Substring(0,19),'yyyy-MM-dd HH:mm:ss',[cultureinfo]::InvariantCulture)
        if($k -eq 3){$right=[datetime]::Parse(($ends[0] -split ' ')[3])}
        if ($right -le $left){throw "Invalid interval $tag $k"}
        $within=@($hits | Where-Object {$_ -ge $left.AddSeconds(-6) -and $_ -le $right.AddSeconds(6)})
        [PSCustomObject]@{tag=$tag;pass=$k;start=$left.ToString('s');end=$right.ToString('s');overlap=$within.Count}
        $left=$right
    }
}
$guard=Get-FileHash -LiteralPath 'retime28.m','timing26.m','solve17.m','solve_path16.m','control24.m','nn16.py'
if ($CheckOnly) {
    Get-Plan 'aa'
    Get-Plan 'short'
    if (Test-Path -LiteralPath 'run08/half/full/complete.mat') {Get-Plan 'half'}
    return
}
$lock=[IO.File]::Open((Join-Path $PSScriptRoot 'run08/retime.lock'),'OpenOrCreate','ReadWrite','None')
try {
    if ($before) {
        Write-Output "Waiting for queue $After at $(Get-Date -Format s)"
        $before.WaitForExit()
    }
    $log=Get-Content -LiteralPath 'run08/queue.log' -Encoding utf8
    if ($log[-1] -notmatch '^ALL_TIMINGS_COMPLETE '){throw 'Original queue has not completed successfully'}
    if ((Get-Item -LiteralPath 'run08/errors.log').Length -gt 0) {throw 'Review original queue errors'}
    $batch='run08/retime_'+(Get-Date -Format 'yyyyMMdd_HHmmss')
    [void](New-Item -ItemType Directory -Path $batch)
    $plan=@(foreach($tag in 'aa','short','half'){Get-Plan $tag})
    if ($plan.Count -ne 9 -or ($plan | Where-Object { $_.tag -eq 'aa' -and $_.overlap -gt 0 })){
        throw 'Review timing plan'
    }
    $plan | Export-Csv -LiteralPath "$batch/plan.csv" -NoTypeInformation -Encoding utf8
    $hash=(Get-FileHash -LiteralPath 'run08/queue.log').Hash
    Write-Output "Plan: $batch/plan.csv"
    $accepted=@()
    foreach ($row in $plan){
        if($row.overlap -eq 0){continue}
        $tag=$row.tag
        $rep=$row.pass
        $ok=$false
        foreach ($attempt in 1..3){
            foreach ($file in $guard){
                if ((Get-FileHash -LiteralPath $file.Path).Hash -ne $file.Hash){throw "Changed source: $($file.Path)"}
            }
            $idle=0
            while($idle -lt 12){
                if (Get-Process -Name matlab,python,pythonw -ErrorAction SilentlyContinue) { $idle=0 } else { $idle++ }
                Start-Sleep -Seconds 5
            }
            $stem=$tag+'_p'+$rep+'_try'+$attempt
            $target="$batch/$stem"
            $args28="-wait -singleCompThread -logfile $target.log -batch ""retime28('$tag',$rep,'$target')"""
            $proc=Start-Process -FilePath $exe -WorkingDirectory $PSScriptRoot -ArgumentList $args28 -WindowStyle Hidden -PassThru
            Write-Output "Started $stem PID $($proc.Id) $(Get-Date -Format s)"
            $busy=$false
            while(!$proc.WaitForExit(5000)){
                $running=@(Get-Process -Name matlab,python,pythonw -ErrorAction SilentlyContinue)
                if($running.Count -gt 2 -or ($running.ProcessName -match '^python')){
                    Write-Output "OVERLAP $stem $(Get-Date -Format s) PIDs $($running.Id -join ',')"
                    $busy=$true
                }
            }
            if($proc.ExitCode -ne 0 -or !(Test-Path -LiteralPath "$target/complete.mat")){throw "Review $target.log"}
            if ($busy){
                Write-Output "Excluded $stem due to concurrent load"
                continue
            }
            $accepted+=[PSCustomObject]@{tag=$tag;pass=$rep;source=$stem;sha256=(Get-FileHash -LiteralPath "$target/complete.mat").Hash;queue_sha256=$hash}
            Write-Output "Accepted $stem $(Get-Date -Format s)"
            $ok=$true
            break
        }
        if(!$ok){throw "No uncontended repetition for $tag p$rep after three attempts"}
    }
    if ($hash -ne (Get-FileHash -LiteralPath 'run08/queue.log').Hash){throw 'Queue log changed'}
    $accepted | Export-Csv -LiteralPath "$batch/accepted.csv" -NoTypeInformation -Encoding utf8
    Write-Output "RETIME_QUEUE_COMPLETE $batch $(Get-Date -Format s)"
} finally {
    $lock.Dispose()
}
