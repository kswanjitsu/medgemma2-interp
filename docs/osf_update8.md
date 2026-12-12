# OSF update 8: thinking on, and component patching

Draft, December 11, 2026. Not yet submitted. Nothing in this update has been run except the dry runs described at the end.

## Why

Every result so far used greedy decoding with thinking off. Google's model card reports MedGemma 2 with sampling, and both models can think before they answer. Part 1 asks whether the two main results hold in that setting: the MedCalc gap (step 1), and the gain Gemma 4 gets from MedGemma 2's formulas (H1). Part 2 goes back to thinking off and asks a finer question than updates 4 and 6 did: which MLP and attention blocks carry MedGemma's extra formulas, and do a few of them carry most of it.

## Part 1. MedCalc with thinking on

**Models.** Gemma 4 E4B instruct (`google/gemma-4-E4B-it`, revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) and MedGemma 2 E4B (`google/medgemma-2-E4B-it`, revision `394ee9f08c07a240872abc64a7b63e0bb8cbc13b`), full bf16 weights. These are the revisions used in all earlier runs.

**Settings.** Thinking on (`enable_thinking=True` in the chat template). Temperature 1.0, top-p 0.95, top-k 64, the settings in both models' `generation_config.json`. The script reads that file from the loaded model, stops if it differs, and saves what it read. Up to 16,384 new tokens.

**Questions.** The same 300 MedCalc-Bench Verified questions as step 1 (dataset revision `58fc3de568bfc53a68f32327e58f60dc6eaa17f8`), with the step 1 plain prompt. The script stops if the 300 ids differ from step 1's.

**Runs.**

| Run | Model | Prompt |
| --- | --- | --- |
| plain | Gemma 4 | step 1 plain prompt |
| plain | MedGemma 2 | step 1 plain prompt |
| own formulas | Gemma 4 | Gemma's saved H1 formula in front of the plain prompt |
| MedGemma's formulas | Gemma 4 | MedGemma's saved H1 formula in front of the plain prompt |

The formulas are the ones each model wrote for H1, with thinking off and greedy decoding. They are reused unchanged, with the H1 prompt wording.

**Seeds.** One answer per question per run. Each question has one fixed seed, its MedCalc row number, used for both models and all runs. Each question has its own random stream: the script filters the scores as the library does (temperature, then top-k, then top-p) and draws each row's token from a generator seeded for that question alone, so a question's draws do not depend on which other questions share its batch.

**Batching and the assignment rule.** One process per card, 20 questions per batch. Each model's questions keep the step 1 order. A model that runs on n cards is split so that card i takes every nth question starting at the ith. On each card the runs go in the order plain, own formulas, MedGemma's formulas, greedy, and batches are consecutive groups of 20 from that card's list. Cards 0 and 1 run Gemma 4, cards 2 and 3 run MedGemma 2. Shorter prompts in a batch are padded on the left.

Results are reproducible given the same batches and hardware. We do not promise identical output on other hardware or with other batches: padding and the card change the last digits of the scores, and a sampled answer can then take a different path.

**Out of memory rule.** A batch that runs out of memory is rerun as two halves with the same per question seeds, and again if needed. Every time this happens it is logged with the batch, and the count is reported.

**Restart rule.** A job that is interrupted is restarted with the same command. Questions that already have a saved answer are kept and not run again. The remaining questions of each card are grouped into new batches by the same rule, so they may share a batch with different questions than they would have. Per question seeds do not change. This falls under the statement above: the answers after a restart are not promised to be identical to those of an uninterrupted run. Every start is logged with its time, and the paper will report any restart.

**Hardware.** Hugging Face Jobs, flavor `rtx-pro-6000x4` (4 x NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB each, driver 620.73.04 in the dry run), image `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime` (torch 2.11.0), transformers 5.26.0, tokenizers 0.23.3, numpy 2.5.5, accelerate 1.16.0, datasets 5.2.0, Python 3.12.3. The job stops if torch, transformers, tokenizers or numpy differ from these. The job saves the card model, driver version, image name and a full list of installed packages with the results. Earlier runs in this study were on one PC (RTX 3090 and RTX 5080, Windows) with the same library versions. If Hugging Face Jobs cannot be used, the same script runs on that PC with batches of 5 (`run_update8.ps1`), and the paper will say so.

**Scoring.** The thinking block is removed and the rest is graded by the step 1 grader (the number after the last "Final answer:", against MedCalc's limits). An answer that is cut off at 16,384 tokens, or that has no readable final answer outside the thinking block, counts as wrong. We report how many of each, and the median number of new tokens per question, for every run.

### H5 (confirmatory)

MedGemma 2 is more accurate than Gemma 4 on the plain run.

Outcome: accuracy of MedGemma 2 minus accuracy of Gemma 4, in points, on the 300 questions. 95% interval from 10,000 resamples of whole calculators. H5 is supported if the interval is above zero.

### H6 (confirmatory)

Gemma 4 is more accurate with MedGemma 2's formulas than with its own.

Outcome: accuracy of Gemma 4 with MedGemma's formulas minus accuracy of Gemma 4 with its own, in points, on the 300 questions. Same interval. H6 is supported if the interval is above zero.

No correction is made for testing two hypotheses. Both intervals are reported whatever they show.

### Descriptive, not a test

- **Loops.** The registered definition is the one in Toksöz and Işık (arXiv 2612.12130): an answer that reached the token limit, where the last 100 characters occur at least four times in its last 4,000 characters, thinking included. We report this count and the plain count of cut off answers for every run.
- **Accuracy within a token budget.** For both models on the plain run: accuracy when only answers that finished within 2,048, within 4,096 and within 8,192 new tokens count as right. This shows how much of each model's score depends on long thinking.

### Exploratory

Greedy decoding with thinking on, for both models, on the first 20 of the 300 questions in step 1 order (the same 20 for both), with a limit of 8,192 new tokens, the limit the audit used for its greedy runs. We report accuracy, cut off answers and loops, next to the sampled results on the same 20 questions. This asks whether the collapse the audit found on MedQA shows on MedCalc. It is not a test.

## Part 2. Component patching (thinking off, on the PC)

**Items and score.** As in update 4's layer swap and update 6: the formula prompts (a question with no patient), with MedGemma's own formula as the answer text, scored by the mean log probability of the answer tokens under teacher forcing. Nothing is generated. Two sets, from Karl's blinded marks: the 7 calculators where only MedGemma wrote a right formula (main), and the 11 where both did.

**Components.** One layer's MLP block or one layer's attention block: 42 layers, 84 components. A component is patched by replacing its output in Gemma 4 with MedGemma 2's output for the same text, at every position. The outputs come from MedGemma's own unpatched run.

A component's output is taken where the block returns it, before the layer's post normalization (`post_attention_layernorm` for attention, `post_feedforward_layernorm` for the MLP). So Gemma's own post normalization is applied to the patched output before it is added to Gemma's residual stream. MedGemma's post normalization weights are not moved.

Both models have `enable_moe_block` set to false in their configuration, so the layers have no expert path. The MLP component is the whole feed forward part of a layer.

**Recovery.** (patched score minus Gemma's score) divided by (MedGemma's score minus Gemma's score), per calculator. The denominator is the advantage.

**Single components.** Each of the 84 alone, on both sets. Control: Gemma's own output at that component plus a random direction, with the same length at each position as the real change there. Reported per component with 95% intervals from 10,000 resamples of calculators, next to the control.

**Top k.** For each calculator in a set, the 84 components are ranked by their mean recovery on the other calculators of that set. The top 1, 5, 10 and 20 are then patched together on the calculator that was left out. The result for each k is the mean over calculators. Control: 20 random sets of k components, drawn once with fixed seeds from all 84 and used for every calculator, each patched the same way.

### H7 (confirmatory)

A few components carry most of MedGemma's advantage on the formulas only it knew.

H7 is supported if both hold on the main set: the top 5 components, chosen without the left out calculator, recover at least 50% of the advantage on average over the 7 calculators; and that average is higher than the average of every one of the 20 random sets of 5. The result is reported either way. The same numbers for k of 1, 10 and 20, and for the 11 calculators both models knew, are descriptive.

## Limits known in advance

- One sampled answer per question. Sampling noise adds to the noise from the choice of questions, and the intervals cover only the second.
- The run is on rented cards of a different model than the PC used so far. Thinking off results from the PC and thinking on results from the rented cards differ in hardware as well as in settings.
- The per question random streams are our code, not the library's sampler. The distribution is the same, the draws are not.
- H6 reuses formulas written with thinking off. A model that thinks might write a different formula.
- A cut off answer counts as wrong, so a model that thinks longer is penalized by the limit. The token budget table shows how much.
- The loop rule comes from one preprint and was not checked against human labels. In our dry runs it missed some answers that a reader would call loops.
- Part 2 scores MedGemma's own wording of each formula, so part of any recovery may be wording, not knowledge. The 11 calculators both models knew are there to show how much.
- A patched component's output was computed inside MedGemma, on MedGemma's residual stream. Putting it into Gemma mixes the two models' states, and several patches together can interact.
- Layers 24 to 41 reuse keys and values from layers 22 and 23. Patching an attention block there still replaces its whole output.
- Seven calculators is a small set for a leave one out ranking. H7 can fail from noise in the ranking alone.

## Code

SHA-256 of the files as they will be run:

| File | SHA-256 |
| --- | --- |
| `scripts/thinking_rerun.py` | `a0018e4ff9a7e9985a425c908bfaf9414d5d5ac04464b8d2409f829ba3878da6` |
| `tests/test_thinking_rerun.py` | `4ca9ae9118da1560468400544619a27c3f1006337fcdf6d8c4a2056aa9d7e18b` |
| `job_update8.sh` | `bf77937570c401327b8253b07af06c1f0ce449cf291ae03e705f99665290d579` |
| `run_update8.ps1` | `ff37d619e974c88e2506b6975db2f626b7d03c3472aed34ed5e9af1125d436f8` |
| `scripts/component_patch.py` | `08da2df896b9f086389e090c807f3bf4b0c5de148a6008ded09fb84ae283ecaa` |
| `tests/test_component_patch.py` | `d2969a2d1ae1c22743309963d6beec5276dadf09a8ff5861523aef5a2f0390d1` |
| `run_update8_part2.ps1` | `7170be2e5c83c96f4daec7fd96ee65ea7ff5b5c61fa3e8c50bed320fd89521d3` |
| `data/update8/ids.json` | `71d82a15211f4ac20d36a2a1501d12d69a013acdb0588db048c369d97b421c4f` |
| `data/update8/gemma_formulas.json` | `cb1b8d8b674f41fe35ae57eeb20ee845366fa3cb2977fd4b2c5e16f7729d6f72` |
| `data/update8/medgemma_formulas.json` | `abd4c50707c6d288ac255e880ceebd02d3b2e51b40a9a105a0b51f45e97bb8b2` |

The scripts also call, without changing them, `scripts/formula_check.py`, `scripts/swap_test.py` and `scripts/knowledge_loc.py` and the `mgi` package from earlier updates. The files copied to the job are listed with their hashes in `docs/update8_bundle.txt` (20 files). The hashes were taken after the last test run (84 of 84 pass) and after the Hugging Face dry run, which ran these same files.

## Time and cost

**Part 1.** In the dry run the cards made 19 to 24 steps per second at 20 questions per batch, one token per question per step. A batch runs until its longest answer ends. MedGemma 2 has 8 plain batches per card and one greedy batch; if every plain batch runs to the 16,384 limit that is about 139,000 steps, close to 2 hours. Gemma 4 has 24 batches per card and shorter answers; we expect it to finish sooner, but if its batches often reach the limit it could take up to 5.5 hours. Setup (install, tests, downloads) took 6 minutes in the dry run. Estimate: about 2.5 hours. The job is launched with a 4 hour timeout. `rtx-pro-6000x4` costs $11.00 per hour, so the estimate is about $28 and the most the job can cost is $44.00. If the timeout is reached, the restart rule applies.

Launch command:

```
hf jobs run --detach --flavor rtx-pro-6000x4 --timeout 4h --secrets HF_TOKEN -e MGI_IMAGE=pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime -e MGI_FLAVOR=rtx-pro-6000x4 -v hf://buckets/kswanjitsu/medgemma-interp-update8:/mnt --name update8-run pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime bash /mnt/code/job_update8.sh run 20 20
```

**Part 2.** The dry run took about 45 seconds per calculator on the PC, so the 18 calculators should take about 20 minutes. No cost.

## What was run before this update

Dry runs of 5 questions per run were made and read before this update was submitted, on the PC and on Hugging Face. All of their output is kept in `dry_run` folders. The scoring code refuses to read a `dry_run` folder, and none of it will be scored or reported as a result.

- **PC, one question at a time** (December 11). 5 questions per run for both models, with a 16,384 limit on the greedy part. Its report was printed and read before the rule that dry runs are never scored: Gemma plain 2 of 5, MedGemma plain 3 of 5, Gemma with its own formulas 2 of 5, with MedGemma's 5 of 5. MedGemma's greedy answers were all cut off. After this run we moved to batches, lowered the greedy limit to 8,192 and set the greedy part to 20 questions.
- **PC, batches of 5** (December 11). Same questions. Only speed, token counts and memory were read.
- **PC, component patching** (December 11). 2 calculators per set. Only the row counts and the time were read; the report was not run.
- **Hugging Face, `rtx-pro-6000x4`, batches of 20** (December 11, job `6b1c80decc12545d65635051`, 15 minutes). 5 questions per run, each batch filled to 20 with repeats. Only the batch logs were read: 19 to 24 steps per second, peak memory 12.7 to 14.4 GB per card, no out of memory splits. The longest batch was 10,780 steps at a 13.2 GB peak; scaling that whole peak to 16,384 steps gives about 20 GB, well under the 80 GB we allow on a 96 GB card. The answers were not graded.
- Two earlier Hugging Face jobs produced nothing: one on `l40sx4` was cancelled after 38 minutes waiting for hardware, and one on `rtx-pro-6000x4` failed in 8 seconds at the install step.

The job's `huggingface_hub` is 2.7.0; the PC has 2.6.0. It is used only for downloads.

Times are in `docs/STUDY_LOG.md`.
