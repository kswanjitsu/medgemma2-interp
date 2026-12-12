# OSF update 5: the H3 free answer questions again with a 2,048 token limit. Run only after update 5 is submitted.
param([switch]$UpdateIsOnOSF)
if (-not $UpdateIsOnOSF) { throw "Submit update 5 on OSF first, then run this with -UpdateIsOnOSF" }
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
foreach ($m in "gemma", "medgemma") {
    Write-Host "$(Get-Date -Format t)  $m. Watch with:  Get-Content results\logs\free2048_$m.log -Wait"
    $j = Start-Process $py -ArgumentList "scripts\noharm.py --model $m --gpu 3090 --parts free --free-tokens 2048" -PassThru -NoNewWindow -RedirectStandardOutput "results\logs\free2048_$m.log" -RedirectStandardError "results\logs\free2048_$m.err.log"
    $null = $j.Handle
    $j | Wait-Process
    if ($j.ExitCode -ne 0) { throw "$m failed. See results\logs\free2048_$m.err.log" }
}
& $py scripts\noharm.py --compare --free-tokens 2048 | Tee-Object results\logs\free2048_compare.log
