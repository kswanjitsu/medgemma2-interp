# OSF update 4 runs: weight and activation differences, layer swap, visit notes, NOHARM free answers and plans.
# Only start this after update 4 is submitted on OSF. Stop and rerun any time: finished items are skipped.
param([switch]$UpdateIsOnOSF)
if (-not $UpdateIsOnOSF) { throw "Submit update 4 on OSF first, then run this with -UpdateIsOnOSF" }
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
Step "download_base" "scripts\download.py gemma_base"
Step "weights_instruct" "scripts\weight_diff.py --base gemma --tuned medgemma"
Step "weights_base" "scripts\weight_diff.py --base gemma_base --tuned medgemma"
Step "weights_summary" "scripts\act_diff.py --summary"
Step "activations" "scripts\act_diff.py --gemma-gpu 3090 --medgemma-gpu 5080"   # forward passes only, so the 5080 is fine here
Step "swap" "scripts\swap_test.py --stage run --gemma-gpu 3090 --medgemma-gpu 5080"
Step "swap_report" "scripts\swap_test.py --stage report"
foreach ($m in "gemma", "medgemma") {   # everything that writes text runs on the 3090
    Step "notes_$m" "scripts\visit_notes.py --model $m --gpu 3090"
    Step "noharm_$m" "scripts\noharm.py --model $m --gpu 3090 --parts free plan"
}
Step "notes_page" "scripts\visit_notes.py --page"
Step "noharm_compare" "scripts\noharm.py --compare"
Write-Host "Done. Results: results\diff, results\swap\report.txt, results\notes\grade.html, results\noharm."
