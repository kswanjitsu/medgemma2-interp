# MedGemma 2 interpretability

What did medical tuning change inside MedGemma 2 E4B, compared with its base model Gemma 4 E4B?

This is the code, study record and result files for a preregistered study. MedGemma 2 is more accurate than Gemma 4 on clinical calculation (MedCalc-Bench Verified). We asked whether that lead comes from the formulas each model recalls, by having each model answer with formulas written by the other, and then looked for where the difference sits in the network by patching MedGemma 2's activations and weights into Gemma 4 against matched random controls. The study also compares the two models on management plans (NOHARM) and visit notes. The preprint is in `paper/arxiv/`.

Registration and all dated updates: https://osf.io/e9zcf. Analyses run outside the registration are labeled exploratory in the study log and the paper. `docs/STUDY_LOG.md` records what ran, when, and what changed.

## Install

Windows, Python 3.11 or newer, an NVIDIA card.

1. `powershell -ExecutionPolicy Bypass -File setup.ps1` makes `.venv`, installs PyTorch (CUDA 12.8 build) and this package, runs the tests and checks the machine.
2. Accept the terms for [MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it) and [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) on Hugging Face.
3. `.\.venv\Scripts\hf.exe auth login`
4. Edit `configs/paths.yaml` to say where weights and activations go (about 32 GB for the two models), and `configs/models.yaml` to match your cards.
5. `.\.venv\Scripts\python.exe scripts\download.py gemma medgemma`

Tests need no GPU and no download: `.\.venv\Scripts\python.exe -m pytest -q`

## Models and data

Models and datasets download from Hugging Face. Nothing large is in this repo.

- Update 8 (thinking enabled) loads fixed revisions: Gemma 4 E4B `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, MedGemma 2 E4B `394ee9f08c07a240872abc64a7b63e0bb8cbc13b`, MedCalc-Bench Verified `58fc3de568bfc53a68f32327e58f60dc6eaa17f8`. The crosscoder text sets are also loaded at fixed revisions (see `scripts/crosscoder.py`).
- Earlier runs downloaded the current revision in December 2026 and printed it in the run log. Use the revisions above to match them.
- Full bf16 weights only. Quantized weights shift the activations being measured.
- `data/` holds trimmed copies of NOHARM, PriMock57 and ACI-Bench, all CC BY 4.0. `data/SOURCES.md` gives the sources, citations and the changes made.
- NOHARM plans were judged with the MAST harness, which is not copied here: https://github.com/ARISENetwork/mast at commit `0a1c1452acfd731e0ed260ce54f8eeca36057b9c` (MIT code, CC BY 4.0 data). The two model configs added to it are in `configs/mast/` (they go in `benchmarks/donoharm/config/models/`).
- The two crosscoder weight files from update 7 (1.34 GB each) are on Hugging Face: https://huggingface.co/kswanjitsu/medgemma-interp-crosscoder. Put them in the `crosscoder` folder under the `activations` path in `configs/paths.yaml` to rerun the analyze and steer stages.
- `results/update8/dry_run/` holds the dry runs disclosed in update 8. They were never scored and the report code refuses to read them.

## Which script produces which result

Run each `run_*.ps1` from the repo root. Runners for registered analyses refuse to start without a switch saying the update is on OSF.

| Result in the paper | Runner | Scripts | Output |
| --- | --- | --- | --- |
| Accuracy with thinking off, the gate (Figure 1a) | `run_step1.ps1` | `run_eval.py`, `compare.py`, `regrade.py` | `results/step1`, `results/step1_regraded` |
| Formula exchange, H1 (Figure 1b) | `run_formula.ps1` | `formula_check.py` | `results/formula/report.txt` |
| Steering, H2 | `run_steer.ps1` | `steer_test.py` | `results/steer/report.txt` |
| Weight and activation differences (update 4) | `run_update4.ps1` | `weight_diff.py`, `act_diff.py` | `results/diff`, `results/weight_diff_*.csv` |
| Residual stream swap by layer (update 4, Figure 2a) | `run_update4.ps1` | `swap_test.py` | `results/swap/report.txt`, `recovery.csv` |
| Visit notes (update 4) | `run_update4.ps1` | `visit_notes.py` | `results/notes/report.txt` |
| NOHARM plans and free answers (updates 4 and 5) | `run_update4.ps1`, `run_update5.ps1` | `noharm.py` | `results/noharm`, `results/logs/noharm_compare.log`, `free2048_compare.log` |
| Weight replacement by layer (update 6, Figure 2b) | `run_update6.ps1` | `knowledge_loc.py` | `results/knowledge/report.txt`, `recovery.csv` |
| NOHARM probes, note grounding, clinical activations (update 6) | `run_update6.ps1` | `noharm_probe.py`, `note_grounding.py`, `act_diff_clinical.py` | `results/probe/report.txt`, `results/grounding/report.txt`, `results/update6_summary.txt` |
| Crosscoder, H4 (update 7) | `run_update7.ps1` | `crosscoder.py` | `results/crosscoder/main_report.txt`, `results/update7_summary.txt` |
| Thinking enabled, H5 and H6 (update 8, Figure 3) | `run_update8.ps1`, `job_update8.sh` | `thinking_rerun.py` | `results/update8/` (answers, `report.txt`, `sha256.txt`), `results/logs/update8_report.log` |
| Component patching, H7 (update 8, Figure 4) | `run_update8_part2.ps1` | `component_patch.py` | `results/components/report.txt`, `single.jsonl`, `topk.jsonl` |
| Warfarin demos (exploratory) | `run_warfarin_direction.ps1` | `warfarin_neurons.py`, `warfarin_direction.py`, `knob_demo.py` | `results/warfarin`, `results/knob` |
| Extra update 8 differences (exploratory) | none | `update8_extra.py` | `results/update8/exploratory_gaps.txt` |

Figures: `paper/figures/make_paper_figures.py` draws Figures 1 and 2 from `results/swap/recovery.csv` and `results/knowledge/recovery.csv`. `paper/figures/make_paper_figures_3_4.py` draws Figure 3 from the numbers in `results/logs/update8_report.log` and Figure 4 from `results/components/*.jsonl`. `paper/arxiv/build.py` builds the manuscript.

Files named in an OSF update are fixed by SHA-256 in that update (`docs/osf_update7.md`, `docs/osf_update8.md`, and Supplementary Table S2 of the paper). They have not been edited since.

## Hardware

- Local runs: one RTX 3090 (24 GB, Gemma 4 and everything that writes text) and one RTX 5080 (16 GB, MedGemma 2 forward passes), Windows 11.
- Update 8 part 1 ran as a Hugging Face Job on 4 x RTX PRO 6000 (96 GB each), image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, torch 2.11.0, transformers 5.26.0.

## Files

- `PLAN.md`: the question, steps and stopping rule
- `docs/`: study log, OSF update texts, literature review, steering method
- `src/mgi/`: loading, activation swapping, steering, grading
- `scripts/`, `tests/`: analyses and their tests
- `results/`: reports, report logs, raw model outputs and grade files. Weights, activations and run logs are left out.
- `paper/`: manuscript source, PDF and figure code
- `CLAUDE.md`: rules given to the coding assistant used on this project

## License and citation

Code is MIT (`LICENSE`). Data in `data/` is CC BY 4.0 from its original authors. To cite, see `CITATION.cff`.
