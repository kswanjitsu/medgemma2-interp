# Steering test (H2). Only start this after the method is posted as an update to the OSF registration.
param([switch]$MethodIsOnOSF)
if (-not $MethodIsOnOSF) { throw "Post the steering method to OSF first, then run this with -MethodIsOnOSF" }
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
New-Item -ItemType Directory -Force "results\steer" | Out-Null
function Both($stage, $one, $two) {
    Write-Host "$(Get-Date -Format t)  $stage. Watch with:  Get-Content results\steer\${stage}_0.log -Wait"
    $n = 0
    $jobs = foreach ($extra in @($one, $two) | Where-Object { $_ }) {
        $j = Start-Process $py -ArgumentList "scripts\steer_test.py --stage $stage $extra" -PassThru -NoNewWindow `
            -RedirectStandardOutput "results\steer\${stage}_$n.log" -RedirectStandardError "results\steer\${stage}_$n.err.log"
        $null = $j.Handle; $n++
        $j
    }
    $jobs | Wait-Process
    if ($jobs | Where-Object { $_.ExitCode -ne 0 }) { throw "$stage failed. See results\steer\${stage}_*.err.log" }
}
$a = "--shard 0 --shards 2 --gpu 3090"; $b = "--shard 1 --shards 2 --gpu 5080 --batch 6"   # 16 GB card: smaller batches, or it spills into system RAM and crawls
Both "find" "--model gemma --gpu 3090" "--model medgemma --gpu 5080"
Both "search" $a $b
Both "refine" $a $b
& $py scripts\steer_test.py --stage choose
if ($LASTEXITCODE -ne 0) { throw "choose failed" }
Both "test" "--gpu 3090" $null   # the runs that decide H2 all use one card
& $py scripts\steer_test.py --stage report
if ($LASTEXITCODE -eq 3) { Both "random" $a $b; & $py scripts\steer_test.py --stage report }
