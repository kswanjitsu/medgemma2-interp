# OSF update 7: crosscoder on layer 19 of both models.
# Only start this after update 7 is approved on OSF. Training cannot resume: if it stops, it starts over.
# Analysis and steering run as separate steps on the saved crosscoders, so a failure there does not repeat training.
param([switch]$UpdateIsOnOSF)
if (-not $UpdateIsOnOSF) { throw "Submit update 7 on OSF first, then run this with -UpdateIsOnOSF" }
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
New-Item -ItemType Directory -Force "results\logs" | Out-Null
function Step($name, $argline) {
    Write-Host "$(Get-Date -Format t)  $name. Watch with:  Get-Content results\logs\$name.log -Wait"
    $j = Start-Process $py -ArgumentList $argline -PassThru -NoNewWindow -RedirectStandardOutput "results\logs\$name.log" -RedirectStandardError "results\logs\$name.err.log"
    $null = $j.Handle
    $j | Wait-Process
    if ($j.ExitCode -ne 0) { throw "$name failed. See results\logs\$name.err.log" }
}
Step "update7_tests" "-m pytest -q tests\test_crosscoder.py tests\test_warfarin_direction.py tests\test_warfarin.py"
# The meta file is written last, after both crosscoders are saved. If it is there, training finished: do not train again.
if (Test-Path "results\crosscoder\main_meta.json") { Write-Host "Training already finished, skipping it." }
else { Step "crosscoder_train" "scripts\crosscoder.py --stage train" }
Step "crosscoder_analyze" "scripts\crosscoder.py --stage analyze"
foreach ($m in "gemma", "medgemma") { Step "crosscoder_steer_$m" "scripts\crosscoder.py --stage steer --model $m --gpu 3090" }
$out = "results\update7_summary.txt"
"Update 7 summary, $(Get-Date -Format g)" | Set-Content $out
foreach ($f in "results\crosscoder\main_meta.json", "results\crosscoder\main_report.txt", "results\crosscoder\main_steer_gemma.txt", "results\crosscoder\main_steer_medgemma.txt") {
    "`n===== $f =====" | Add-Content $out
    Get-Content $f | Add-Content $out
}
Write-Host "Done. Everything is in $out"
