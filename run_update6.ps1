# OSF update 6: formula localization, NOHARM probes, note grounding, clinical activation comparison.
# Only start this after update 6 is submitted on OSF and update 5 has finished. Stop and rerun any time: finished parts are skipped.
param([switch]$UpdateIsOnOSF)
if (-not $UpdateIsOnOSF) { throw "Submit update 6 on OSF first, then run this with -UpdateIsOnOSF" }
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$free = "results\noharm\free2048_medgemma.jsonl"
if (-not (Test-Path $free) -or (Get-Content $free | Measure-Object -Line).Lines -lt 720) { throw "Update 5 is still running (it needs the 3090). Start this when it finishes." }
New-Item -ItemType Directory -Force "results\logs" | Out-Null
function Step($name, $argline) {
    Write-Host "$(Get-Date -Format t)  $name. Watch with:  Get-Content results\logs\$name.log -Wait"
    $j = Start-Process $py -ArgumentList $argline -PassThru -NoNewWindow -RedirectStandardOutput "results\logs\$name.log" -RedirectStandardError "results\logs\$name.err.log"
    $null = $j.Handle
    $j | Wait-Process
    if ($j.ExitCode -ne 0) { throw "$name failed. See results\logs\$name.err.log" }
}
Step "update6_tests" "-m pytest -q tests\test_update6.py"
Step "knowledge" "scripts\knowledge_loc.py --stage run --gemma-gpu 3090 --medgemma-gpu 5080"
Step "knowledge_report" "scripts\knowledge_loc.py --stage report"
foreach ($m in "gemma", "medgemma") {
    Step "probe_$m" "scripts\noharm_probe.py --stage run --model $m --gpu 3090"
    Step "grounding_$m" "scripts\note_grounding.py --stage run --model $m --gpu 3090"
}
Step "probe_report" "scripts\noharm_probe.py --stage report"
Step "grounding_report" "scripts\note_grounding.py --stage report"
Step "activations_clinical" "scripts\act_diff_clinical.py"
$out = "results\update6_summary.txt"
"Update 6 summary, $(Get-Date -Format g)" | Set-Content $out
foreach ($f in "results\knowledge\report.txt", "results\probe\report.txt", "results\grounding\report.txt", "results\logs\activations_clinical.log") {
    "`n===== $f =====" | Add-Content $out
    Get-Content $f | Add-Content $out
}
Write-Host "Done. Everything is in $out"
