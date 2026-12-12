# Runs both models at once, one per card. Stop and rerun any time: finished items are skipped.
param([int]$N = 300, [string]$Tag = "step1")
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
New-Item -ItemType Directory -Force "results\$Tag" | Out-Null
$jobs = foreach ($m in "gemma", "medgemma") {
    $j = Start-Process $py -ArgumentList "scripts\run_eval.py --model $m --n $N --batch 12 --tag $Tag" -PassThru -NoNewWindow `
        -RedirectStandardOutput "results\$Tag\$m.log" -RedirectStandardError "results\$Tag\$m.err.log"
    $null = $j.Handle   # keeps ExitCode readable after the process ends
    $j
}
Write-Host "Running. Watch with:  Get-Content results\$Tag\medgemma.log -Wait"
$jobs | Wait-Process
if ($jobs | Where-Object { $_.ExitCode -ne 0 }) { throw "A run failed. See results\$Tag\*.err.log" }
& $py scripts\compare.py --tag $Tag
