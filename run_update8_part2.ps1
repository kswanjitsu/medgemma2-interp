# OSF update 8, part 2: component patching on this PC, thinking off. About 20 minutes.
# Only start this after update 8 is approved on OSF. Stop and rerun any time: finished calculators are skipped.
param([switch]$UpdateIsOnOSF)
if (-not $UpdateIsOnOSF) { throw "Submit update 8 on OSF first, then run this with -UpdateIsOnOSF" }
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
Step "update8_tests" "-m pytest -q tests\test_component_patch.py"
Step "components" "scripts\component_patch.py --stage run"
Step "components_report" "scripts\component_patch.py --stage report"
Get-Content "results\components\report.txt"
