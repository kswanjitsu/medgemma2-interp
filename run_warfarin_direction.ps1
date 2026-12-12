# Exploratory warfarin demo, part 2 (not registered). Needs results\warfarin\neurons_*.json from warfarin_neurons.py.
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
& $py -m pytest -q tests\test_warfarin_direction.py
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
foreach ($m in "gemma", "medgemma") {
    foreach ($s in "read", "steer") {
        Write-Host "$(Get-Date -Format t)  $m $s"
        & $py scripts\warfarin_direction.py --stage $s --model $m --gpu 3090 2>&1 | Tee-Object -Append "results\logs\warfarin_direction_$m.log"
        if ($LASTEXITCODE -ne 0) { throw "$m $s failed. See results\logs\warfarin_direction_$m.log" }
    }
}
& $py scripts\warfarin_direction.py --stage report
