# Notes for Claude

Compares Gemma 4 E4B with MedGemma 2 E4B to find what medical tuning changed. Read PLAN.md first, then docs/LIT_REVIEW.md.

## Commands (Windows, from the repo root)
- Tests, no GPU: `.\.venv\Scripts\python.exe -m pytest -q`
- Check the machine: `.\.venv\Scripts\python.exe scripts\check_setup.py`
- Smoke run: `.\run_step1.ps1 -N 5 -Tag smoke`
- Step 1: `.\run_step1.ps1`

## Rules
- Models, datasets and activations go on D (`configs/paths.yaml`). Never let a download fall back to C. Call `setup()` before importing transformers or datasets.
- Don't touch `D:\Strata-data`.
- Never pass model output to exec or eval. Use `mgi.calc`.
- Don't change the step 1 gate after seeing results. New analyses get labeled exploratory.
- Every steering or swapping result needs a matched random control.
- Full bf16 weights only. Quantizing shifts the activations we measure.
- Don't put the E4B embedding table in a device_map as "cpu". `models.py` explains why.
- No real patient data in prompts.
- Karl accepts model terms and logs in to Hugging Face himself.

## Style
Plain language, minimal hyphenation, no em dashes. Short code over clever code.
