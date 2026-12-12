# Formula check, both models at once. Stop and rerun any time: finished items are skipped.
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
New-Item -ItemType Directory -Force "results\formula" | Out-Null
foreach ($stage in "recall", "apply") {
    Write-Host "Running $stage. Watch with:  Get-Content results\formula\medgemma_$stage.log -Wait"
    $jobs = foreach ($m in "gemma", "medgemma") {
        $j = Start-Process $py -ArgumentList "scripts\formula_check.py --stage $stage --model $m" -PassThru -NoNewWindow `
            -RedirectStandardOutput "results\formula\${m}_$stage.log" -RedirectStandardError "results\formula\${m}_$stage.err.log"
        $null = $j.Handle
        $j
    }
    $jobs | Wait-Process
    if ($jobs | Where-Object { $_.ExitCode -ne 0 }) { throw "A run failed. See results\formula\*.err.log" }
}
& $py scripts\formula_check.py --stage report
