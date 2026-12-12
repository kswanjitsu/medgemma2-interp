# Run once from the repo folder:  powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
function Check { if ($LASTEXITCODE -ne 0) { throw "Last step failed. Nothing after it ran." } }
python -m venv .venv; Check
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip; Check
# cu128 or newer is required for the 5080. If this index has no build for your Python, pick a newer one at pytorch.org.
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128; Check
& $py -m pip install -e ".[dev]"; Check
& $py -m pytest -q; Check
& $py scripts\check_setup.py; Check
Write-Host "Next: accept the terms on both Hugging Face model pages, then run .\.venv\Scripts\hf.exe auth login"
