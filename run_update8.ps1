# OSF update 8, part 1, on this PC. The fallback if Hugging Face Jobs cannot be used. Same script, settings and seeds.
# Only start the real run after update 8 is approved on OSF. Stop and rerun any time: finished items are skipped.
#   .\run_update8.ps1 -UpdateIsOnOSF                    Gemma on the 5080, MedGemma on the 3090
#   .\run_update8.ps1 -UpdateIsOnOSF -MedGemmaCards 2   MedGemma split over two 3090s
#   .\run_update8.ps1 -Dry pc -Limit 5                  dry run, kept in dry_run\pc and never scored
param([switch]$UpdateIsOnOSF, [int]$MedGemmaCards = 1, [int]$Batch = 5, [string]$Dry = "", [int]$Limit = 5)
if (-not $UpdateIsOnOSF -and -not $Dry) { throw "Submit update 8 on OSF first, then run this with -UpdateIsOnOSF" }
$ErrorActionPreference = "Stop"
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path
$out = "D:\medgemma-interp\results\update8"
$extra = ""
if ($Dry) { $out = "$out\dry_run\$Dry"; $extra = "--limit $Limit" }
New-Item -ItemType Directory -Force "$out\logs" | Out-Null
& $py -m pytest -q tests\test_thinking_rerun.py
if ($LASTEXITCODE -ne 0) { throw "Tests failed." }
$runs = @("--model gemma --gpu 5080")
foreach ($i in 0..($MedGemmaCards - 1)) { $runs += "--model medgemma --gpu 3090 --gpu-index $i --part $i/$MedGemmaCards" }
Write-Host "$(Get-Date -Format t)  Running. Watch with:  Get-Content $out\logs\card0.log -Wait  (0 is Gemma, the rest MedGemma)"
$n = 0
$jobs = foreach ($r in $runs) {
    $j = Start-Process $py -ArgumentList "scripts\thinking_rerun.py --stage run $r --batch $Batch --out $out $extra" -PassThru -NoNewWindow `
        -RedirectStandardOutput "$out\logs\card$n.log" -RedirectStandardError "$out\logs\card$n.err.log"
    $null = $j.Handle
    $n++
    $j
}
$jobs | Wait-Process
if ($jobs | Where-Object { $_.ExitCode -ne 0 }) { throw "A run failed. See $out\logs\*.err.log" }
if ($Dry) { Write-Host "Dry run done. Output kept in $out. It is not scored."; return }
& $py scripts\thinking_rerun.py --stage report --out $out
if ($LASTEXITCODE -ne 0) { throw "The report failed." }
Write-Host "Done. The report is in $out\report.txt"
