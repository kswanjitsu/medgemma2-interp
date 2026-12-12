# Study log

Dated record of when each registered run started, against when its OSF update was approved. The OSF page shows only dates, so the times here come from the OSF approval emails and from the run's own log files.

All times are on December 10, 2026. Eastern time is UTC minus 5. The PC clock last synced with time.windows.com at 9:17:35 AM Eastern that day.

## Update 8

Not yet submitted. All times below are December 11, 2026, Eastern.

### Before the approval

Dry runs, all kept in `D:\medgemma-interp\results\update8\dry_run\` and never scored as results. The report stage now refuses to read a `dry_run` folder.

| Time | What ran | Result |
| --- | --- | --- |
| 10:42 AM to 2:41 PM | `thinking_rerun.py`, first version, one question at a time, 5 questions per run (first 5 in step 1 order). Gemma on the 3090 (done 11:54 AM), MedGemma on the 5080. Greedy part with a 16,384 token limit. Kept in `pc_one_at_a_time`. | About 6 tokens per second per question on both cards. Gemma 470 to 2,850 tokens per answer, MedGemma 720 to 11,140 when sampled. MedGemma greedy: 5 of 5 cut off at 16,384 tokens, 3 flagged by the loop rule. Gemma greedy: 5 of 5 finished. |
| 2:41 PM | The report stage ran on that dry run. This was before the rule that dry runs are never scored. | It printed, on 5 questions per run: Gemma plain 2 of 5, MedGemma plain 3 of 5, Gemma with its own formulas 2 of 5, with MedGemma's 5 of 5; an H5 line of +20 [0, +60] and an H6 line of +60 [+20, +100]. These were read. They are in `pc_one_at_a_time\report.txt`. |
| about 2:08 PM | A profile of 100 generated tokens on the idle 3090 (scratch script, nothing saved) | About 180 ms per step spread over thousands of small operations, with the card about 25% busy. So speed is set per step, not per token, and batches are nearly free. |
| 2:11 to 3:23 PM | Second version, batches of up to 6 with a random stream per question, 5 questions per run. MedGemma on the 3090, Gemma on the 5080 (2:42 to 3:07 PM). Kept in `pc_batched`. | Gemma: 5 answers in 7 minutes per run, 5.9 steps per second, 9.7 to 10.1 GB peak. MedGemma plain: 5 answers in 27.5 minutes (longest 11,113 tokens), 6.7 steps per second. MedGemma greedy at 16,384: 5 of 5 cut off, 43 minutes, 6.3 steps per second. MedGemma's peak memory did not record (the printout read the wrong card, fixed after). |
| 3:23 to 3:27 PM | `component_patch.py --limit 2`: 2 calculators per set, single components and top k. Kept in `pc_components`. | Ran end to end in 4 minutes with loading. 168 single scores and 84 top k scores per calculator, all finite. The report stage was not run on it. |

What changed after these dry runs, and why:

- One question at a time became batches, because of speed. The seed per question stayed, and each question got its own random stream so batching does not change its draws.
- The run moved from the PC to Hugging Face Jobs, because the PC would take one to two days.
- The greedy part went from 50 questions at 16,384 tokens to 20 questions at 8,192, the limit the audit used. This came after seeing MedGemma loop on all 5 greedy dry run questions.
- The token budget table (accuracy within 2,048, 4,096 and 8,192 tokens) was added after seeing how much longer MedGemma thinks.
- Model and dataset revisions are now fixed in the script. They are the revisions in the PC's cache, which every earlier run used.

The Hugging Face command line tool (huggingface_hub 2.7.0) was installed in its own environment, `.venv-hf`. The study environment was not changed.

The private Hugging Face bucket for update 8 was created at 2:59 PM (19:59 UTC) and holds only code, the saved H1 formulas and the 300 question ids.

**Hugging Face dry runs, December 11.** Karl launched each job himself.

| Event | UTC | Eastern | Notes |
| --- | --- | --- | --- |
| Dry run launched on `l40sx4`, batches of 12 | 22:18:45 | 5:18:45 PM | Job `6b1c76c583f78225c49ec7e3`. Never left scheduling. Cancelled by Karl about 38 minutes later. No cost. |
| Review edits made while that job waited | about 22:44 | about 5:44 PM | Per batch memory peak reset in `thinking_rerun.py`; restart support, start log and tokenizers and numpy pins in `job_update8.sh`; restart rule, post normalization and expert path statements in the update. `enable_moe_block` is false in both models' `config.json`. |
| Dry run launched on `rtx-pro-6000x4`, batches of 20 | 22:57:06 | 5:57:06 PM | Job `6b1c7fc283f78225c49ef47d`. Failed after 8 seconds: the image refused `pip install` (externally managed Python). Fixed in `job_update8.sh` with `PIP_BREAK_SYSTEM_PACKAGES=1`. |
| Dry run launched again | 23:01:50 | 6:01:50 PM | Job `6b1c80decc12545d65635051`. Completed in 15 minutes 28 seconds. Work on the cards started 23:06:33 and the last file was written 23:21:25. |
| Output synced to `D:\medgemma-interp\results\update8\dry_run\hf_rtxpro6000x4` | December 12, about 01:28 | 8:28 PM | 32 files, the same count and sizes as the bucket listing. The bucket lists its own hash type, not SHA-256, so the check was a second separate download: all 32 SHA-256 hashes matched. |

What was read from the Hugging Face dry run: the batch logs and machine record only. Nothing was graded.

- Card: NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 620.73.04, Python 3.12.3, torch 2.11.0+cu128, transformers 5.26.0, tokenizers 0.23.3, numpy 2.5.5.
- Speed at 20 rows per batch: 18.6 to 24.5 steps per second. The 3090 made 6.7 at 5 rows. Speed did not drop with the larger batch.
- Peak memory per batch: 12.7 to 14.4 GB, with no clear growth with length (12.8 GB at 3,408 steps, 12.8 GB at 8,553 steps, 13.2 GB at 10,780 steps). The peak seems set by the first step over the full prompts, not by the cache.
- Extrapolation for the MedGemma batch size: scaling the whole 13.2 GB peak from 10,780 to 16,384 steps, as if all of it grew with length, gives 20.1 GB for 20 rows. The allowance on a 96 GB card is 80 GB (the same share as 40 GB of 48 GB). So MedGemma runs at 20 rows per batch, the size that was tested. Gemma also runs at 20.
- The 20.3 GB seen on the 3090 for 5 rows was the nvidia-smi figure, which includes memory the library holds but is not using.
- No out of memory splits.

**Before filing.** All tests were run after the last code change (84 of 84 pass, December 12 about 01:30 UTC). The 20 files in the bucket's `code` folder were downloaded and matched the repo files by SHA-256. Hashes in `docs\osf_update8.md` and `docs\update8_bundle.txt` were taken after that. The last dry run ran the same files.

Estimates: part 1 about 2.5 hours on `rtx-pro-6000x4` with a 4 hour timeout ($44.00 at most); part 2 about 20 minutes on the PC.

**The registered runs.**

| Event | UTC | Eastern | Source |
| --- | --- | --- | --- |
| Update submitted for approval | December 12, 01:39:37 | December 11, 8:39:37 PM | OSF email "Updates for registration ... are pending Admin approval" |
| Update approved | December 12, 01:39:39 | December 11, 8:39:39 PM | OSF email "The updates for registration ... have been approved" |
| Part 1 launched by Karl | December 12, 01:41:36 | December 11, 8:41:36 PM | Hugging Face job `6b1ca65083f78225c49f7f06` (`update8-run`), `rtx-pro-6000x4`, 20 per batch, 4 hour timeout. Creation time from `hf jobs ps`. |
| Hashes checked before part 2 | December 12, 01:41:59 | December 11, 8:41:59 PM | `component_patch.py`, `test_component_patch.py`, `run_update8_part2.ps1`, `thinking_rerun.py` and `job_update8.sh` matched `docs\osf_update8.md`. `results\components` did not exist. |
| Part 2 started | December 12, 01:42:26 | December 11, 8:42:26 PM | `.\run_update8_part2.ps1 -UpdateIsOnOSF`. The time is the line the command printed. |
| Part 1 finished | December 12, 03:03:02 | December 11, 10:03:02 PM | Job completed, runtime 1 hour 21 minutes (about $15 at $11.00 per hour). One start (`logs\starts.txt`: 01:42:14 UTC), no restart. 68 batches, no out of memory splits. The time is the last file written in the bucket. |
| Part 1 output synced to `D:\medgemma-interp\results\update8` | December 12, about 03:03 | December 11, about 10:03 PM | 32 files, the same count and sizes as the bucket listing. All 32 SHA-256 hashes matched a second separate download; they are saved in `sha256.txt` in that folder. 300 rows per run and 20 greedy rows per model. |
| Part 1 report run | December 12, about 03:03 | December 11, about 10:03 PM | `thinking_rerun.py --stage report`, hash unchanged. H5: +16.7 points [+7.5, +26.1], supported. H6: +17.7 points [+8.1, +27.8], supported. Printout saved in `results\logs\update8_report.log`. |
| Bucket deleted | December 12, 03:03:57 | December 11, 10:03:57 PM | The update 8 bucket was deleted after the sync was verified. A listing afterwards returned "not found". No jobs running. |
| Part 2 finished | December 12, about 01:56 | December 11, about 8:56 PM | 18 calculators, no restart. Output in `results\components` (`single.jsonl`, `topk.jsonl`, `report.txt`). H7 supported: top 5 recover 0.80 of the advantage on left out calculators, largest of the 20 random sets 0.74. |
| Part 2 output copied to `D:\medgemma-interp\results\update8\components` | December 12, 05:31:06 | December 12, 12:31:06 AM | Copy of `results\components` (`single.jsonl`, `topk.jsonl`, `report.txt`), at Karl's request. All three SHA-256 hashes matched the originals, which stay in the repo. SHA-256: `single.jsonl` `dcf28705a915c2697f182eb6e78ff6c3a18b87798130f473292b1de60d5ad361`, `topk.jsonl` `3f74f2d87305d87924db08bee37df53623e4a339330e4a09fe7e0b2dbae722e4`, `report.txt` `d31cb7ffb0c6a0720ee57d0c3afee1a7a83d16ed3d7f4f2d3ad541fbde1d197f`. |

**Exploratory differences, not registered (December 12, 05:40 UTC, 12:40 AM Eastern).** Karl asked for three more paired differences after the registered results were seen. A new script, `scripts\update8_extra.py` (SHA-256 `73c32dffc2c5669ad893b6a9e84dc707c5d57f05f76a47b986fc43d27e5ae7c7`), reads the saved answers in `D:\medgemma-interp\results\update8` and calls the registered report's `gap` function unchanged (95% interval, 10,000 resamples of calculators). No model was run and no hashed file was edited (`thinking_rerun.py` still `a0018e4f...`). Output: `exploratory_gaps.txt` in that folder.

| Difference, in points | Result | 95% interval |
| --- | --- | --- |
| (a) Gemma with MedGemma's formulas minus Gemma plain | +9.7 | +0.7 to +18.8 |
| (b) MedGemma plain minus Gemma with MedGemma's formulas | +7.0 | +0.0 to +14.9 |
| (c) Gemma with its own formulas minus Gemma plain | -8.0 | -14.3 to -2.0 |

**Note on update numbers, found December 12.** The OSF record (`api.osf.io/v2/registrations/e9zcf/schema_responses/`) lists nine approved updates, not eight. The approval email for update 4 (approved December 9, 16:29:11 UTC) is not in Karl's mailbox, so counting approval emails, as the update 6 entry below does, is off by one from that point: update 6 is the seventh approved update, not the sixth. The times in this log are not affected, since each was matched to its run by time. Three updates on formula marking were approved on December 9 at 04:02, 04:16 and 04:28 UTC, between update 1 and update 4; their texts carry no number.

## Update 7

| Event | UTC | Eastern | Source |
| --- | --- | --- | --- |
| Update submitted for approval | December 11, 02:05:03 | December 10, 9:05:03 PM | OSF email "Updates for registration ... are pending Admin approval" |
| Update approved | December 11, 02:05:05 | December 10, 9:05:05 PM | OSF email "The updates for registration ... have been approved" |
| Hashes of the seven files checked against `docs\osf_update7.md` | December 11, 02:28:04 | December 10, 9:28:04 PM | All seven matched. `results\crosscoder` and the weights folder were empty. |
| Run started | December 11, 02:28:12 | December 10, 9:28:12 PM | `.\run_update7.ps1 -UpdateIsOnOSF`. Creation time of `results\logs\update7_tests.log`, the first file it writes. |
| Training started | December 11, 02:28:23 | December 10, 9:28:23 PM | Creation time of `results\logs\crosscoder_train.log` |

| Training stopped | December 11, 05:25:57 | December 11, 12:25:57 AM | Out of memory error on a graphics card at 43.2 of 50 million tokens (step 10,550). Last write time of `results\logs\crosscoder_train.err.log`. Nothing had been saved: both crosscoders are written only at the end. |
| Run restarted from the beginning | December 11, 05:27:27 | December 11, 12:27:27 AM | Same command, code, seeds and settings, as the update says. The three hashes checked again and matched. The time is the "start" line the command printed. The log files were overwritten in place, so their creation times still show the first attempt. |

The approval came about 23 minutes before the run started.

| Restart stopped while loading the models | December 11, 05:28:36 | December 11, 12:28:36 AM | "The paging file is too small for this operation to complete." No training step ran. |
| Third start | December 11, 06:34:13 | December 11, 1:34:13 AM | Same command, code, seeds and settings. The stray processes were gone (113 GB of RAM free) and all seven hashes matched again. The exact time is the "start" line the command printed. |
| Training finished | December 11, 09:40:01 | December 11, 4:40:01 AM | Write time of `results\crosscoder\main_meta.json`. 2.96 hours of training, 12,207 steps. |
| Run finished | December 11, 09:59:37 | December 11, 4:59:37 AM | Write time of `results\update7_summary.txt`. Analysis ran 4:40 to 4:52 AM, steering 4:52 to 4:59 AM. |

All results in `results\crosscoder` and `results\update7_summary.txt` come from the third start. It ran start to finish without a stop.

**Why both stopped.** The PC ran out of memory, and the cause was outside this project. Between 12:24 and 12:27 AM a development server for another project (`ks_pers_website`, `next dev`) started 3,848 `node` processes that together held about 175 GB. At 12:29 AM the system had 225.6 GB committed of a 242.8 GB limit. The first attempt's error message said out of memory on a graphics card, which Windows also reports when the system as a whole cannot commit more memory. An earlier guess here blamed Chrome and a game on the RTX 5080. The process list does not support that. The attempt's logs are kept as `results\logs\crosscoder_train_attempt1.log`, `crosscoder_train_attempt1.err.log` and `main_train_attempt1.log`. No analysis or steering ran on it and no result was seen beyond the training error lines, which were at 0.29 to 0.30 when it stopped. The OSF emails do not name the update number. This one is taken as update 7 because it is the third approval email on December 10 Eastern time, after those for updates 5 and 6.

### Before the approval

Dry runs of `scripts\crosscoder.py` on December 10, 2026, before update 7 was submitted. Times are Eastern, from the run logs. All of it used the tag `dry`, 1 million training tokens and 40 held out sequences.

| Time | What ran | Result |
| --- | --- | --- |
| 6:33 to 6:44 PM | Train, first dry run | 4,650 tokens per second. 21.1 GB peak on the 3090, 8.7 GB on the 5080. Variance unexplained 0.72 at the end, above 1 at the start. 80% of features silent over the last 200,000 tokens. |
| 6:45 to 6:53 PM | Train, second dry run, after three changes | 5,560 tokens per second. 19.1 GB peak on the 3090. Variance unexplained 0.41. Under 0.01% of features silent. |
| 6:53 to 6:58 PM | Analyze | Crashed when drawing the control feature, because no group had enough features. Fixed. |
| about 7:00 to 7:06 PM | Analyze, then steer for both models (40 new tokens), thresholds loosened in a scratch script | Ran. All counted features were "shared", so H4 printed "not testable". |
| about 7:08 to 7:18 PM | Analyze twice more with share cutoffs of 0.495 and 0.505 and the refit check off, in the scratch script | Ran. Printed an H4 line for these arbitrary groups: difference +0.014 [+0.009, +0.020]. This is not the registered test and no choice was made from it. |

| 8:12 to 8:25 PM | Train twice more, 200,000 tokens each, identical settings (tags `dry` and `dry2`), after the quality bar was added to the code | Every weight of both seeds identical between the two runs. So a rerun after a crash should repeat exactly. |
| 8:25 to 8:30 PM | Analyze on the first of these, loosened thresholds as before | Ran. Quality bar printed "NOT met" and H4 printed "not tested", as it should on a 48 step crosscoder. |

The three changes between the first two training runs: decoder biases start at the average activation, training batches move to the card one at a time, and warmup shortens on small runs.

In both training runs: 0 tokens dropped for extreme norms, and 2 PubMed abstracts left out for sharing 12 words in a row with a benchmark text. Startup (loading both models, building the exclusion list, opening the streams) took about 5 minutes.

The loosened thresholds lived only in a scratch script outside the repo. `scripts\crosscoder.py` kept the registered values throughout. Between the last two analyze runs came one more edit (the examples file no longer lists tokens where a feature did not fire). The full test suite passed after it, 70 of 70, and the last analyze run used the final code.

After a review of the draft, two things changed in the code before the 8:12 PM runs: a quality bar for H4 (variance unexplained under 0.30 for both models, silent features under 10% in both seeds), and `run_update7.ps1` now skips training if it already finished. The bar's values were chosen before any full training run.

All dry run output was deleted after each round: files tagged `dry` and `dry2` in `results\crosscoder` and the weight files in `D:\medgemma-interp\activations\crosscoder`. Both folders are empty. The hashes in `docs\osf_update7.md` are of the code after the last edit.

## Update 6

| Event | UTC | Eastern | Source |
| --- | --- | --- | --- |
| Update submitted for approval | 14:34:08 | 9:34:08 AM | OSF email "Updates for registration ... are pending Admin approval" |
| Update approved | 14:34:10 | 9:34:10 AM | OSF email "The updates for registration ... have been approved" |
| Run started | 14:34:26 | 9:34:26 AM | Creation time of `results\logs\update6_tests.log`, the first file `run_update6.ps1` writes |
| First model run started | 14:34:34 | 9:34:34 AM | Creation time of `results\logs\knowledge.log` |
| Run finished | 16:38:26 | 11:38:26 AM | Creation time of `results\update6_summary.txt` |

The approval came 16 seconds before the run started.

`update6_tests.log` holds only the pytest output and has no timestamp inside it, so the start time is the file's creation time. The console output of `run_update6.ps1` agrees: it printed "9:34 AM update6_tests".

The OSF emails do not name the update number. This one is taken as update 6 because it is the sixth approval email for the registration and the only one after update 5's.

### Before the approval

Two dry runs of `scripts\knowledge_loc.py --stage run --limit 1` ran before the update was approved, as the handoff asked. Each used 1 item per set, 4 of the 48 items.

- The first crashed on the patient item with an out of memory error on the 3090. The cause was the weight backup being kept on the GPU.
- One line of `knowledge_loc.py` was changed to keep the backup on CPU. Scores on formula-2 were identical to six decimals before and after. The SHA-256 changed from `ded603db...13dd` to `bd3b1630...0397`, and the new hash is the one in HANDOFF.md.
- The second dry run finished all 4 items, and the report stage was run on them to check it worked.

All dry run output in `results\knowledge` was deleted before the real run, which then scored all 48 items from scratch.

## Update 5

| Event | UTC | Eastern | Source |
| --- | --- | --- | --- |
| Update approved | 06:40:32 | 1:40:32 AM | OSF approval email |
| Run started | 06:41:42 | 1:41:42 AM | Creation time of `results\logs\free2048_gemma.log` |

The approval came 70 seconds before the run started.
