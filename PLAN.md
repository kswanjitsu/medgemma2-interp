# Plan

**Question:** on the tasks where MedGemma 2 improved most over Gemma 4, what changed inside the model?

**Hypothesis:** tuning mostly changed when the model uses abilities Gemma 4 already had. Adding a few activation directions to Gemma 4 should then recover much of the gain.

**What would count against it:** the gap closes once Gemma 4 is shown the formula (points to formula recall), or steering does no better than random directions.

Google's own E4B numbers: MedCalc 37.9 to 59.1, grounded QA 85.2 to 94.8, MedQA 74.0 to 82.3. The grounded QA set is internal, so we need our own.

## Three benchmarks (added December 7, 2026, before any step 1 run)

| Benchmark | Role | Question |
|---|---|---|
| MedCalc-Bench Verified | **Primary.** The gate and the steering test stay here | Which step of a calculation did tuning improve? |
| NOHARM, 30 open cases | Secondary | When a plan leaves out a needed action, did the model know it? |
| Fact framework on PriMock57 and ACI-Bench visits | Secondary, starting as a 10 visit pilot | Do MedGemma's notes have fewer omissions and commissions? |

- **NOHARM know** (`noharm.py`): a Yes or No on each of 720 actions that specialists clearly rated (198 appropriate, 522 harmful). Outcome: share right, resampling the 30 cases.
- **NOHARM plan** (`noharm.py`): free text plans, scored by the official NOHARM judge. Needs a Gemini key and a few dollars. Then join the two: for each appropriate action the plan missed, did the model say Yes to it when asked? Saying Yes to a direct question is easier than thinking of it, so compare against how often it says Yes to harmful actions.
- **Notes** (`visit_notes.py`): Karl grades blinded. One rater is a limit. Get a second rater on a subset before claiming a difference.
- Recovery threshold for steering, agreed by Karl: at least 50% of the gap, and above all 20 random directions.

## Step 1. Reproduce the gap (code ready)
300 items per task, both models, greedy decoding, thinking off. Google sampled at temperature 1.0 and its page does not say whether MedCalc code was run, so expect different absolute numbers. Date and gestational age calculators are excluded.

| Task | Tests |
|---|---|
| medcalc_direct | recall the formula, pull values, do the arithmetic |
| medcalc_worked_example | same, after seeing a solved case from another patient |
| medcalc_calculator | model writes the formula, our calculator does the arithmetic |
| gsm8k | control: general math |
| medqa | medical knowledge. MedQA is in MedGemma's training data, so treat as weak evidence |

**Gate, fixed December 7, 2026 before any run:** continue if the lower end of the 97.5% interval for MedGemma minus Gemma is above 5 points on medcalc_direct or medcalc_calculator. Two chances, so 97.5% for each.

**If it fails:** rerun once with `--thinking --max-new-tokens 8192 --tag step1_thinking`. Still no gap means stop and write that up. Report both runs either way.

**Reading the pattern:**
- Gap shrinks with a worked example: formula recall or answer format.
- Gap shrinks with the calculator: arithmetic.
- Gap stays in both: pulling the right values and setting up the problem.
- GSM8K rises too: general math improved, so "medical" is the wrong label.

These are pointers. Scores near the top or bottom can shrink a gap for no interesting reason.

## Step 1 result, December 8, 2026
Plain MedCalc: Gemma 35.3, MedGemma 50.3, gap 15.0 (97.5% interval 5.3 to 25.3). The gate passes narrowly. With a worked example the gap is gone (82.7 and 79.7). The calculator row is over the 10% unreadable limit even after regrading (MedGemma 31 of 300), so it does not count.

## Step 1b. Formula check (H1 in the OSF registration, written December 8 after seeing step 1 and before running this)
Each model writes the formula for all 52 calculators with no patient. Both models then redo the same 300 patients with Gemma's formulas and with MedGemma's. Karl marks every formula right or wrong without knowing who wrote it.

**Main comparison:** Gemma using MedGemma's formulas minus Gemma using its own, 95% interval.

**Reading it:**
- Interval above zero: the formula text carries part of the gain.
- Interval includes zero: no clear evidence that it does.
- Karl marks Gemma's formula right, but Gemma gets those patients wrong: it can state the formula and does not use it. Points to unlocking.
- Karl marks Gemma's formula wrong and MedGemma's right: Gemma could not state it when asked this way. Points to added knowledge, though another prompt or steering might still bring it out.

## Step 2. Where the weights and activations moved
- `weight_diff.py` against the instruct and base checkpoints. The closer one is the likely starting point.
- Compare activations on MedCalc, GSM8K and ordinary text.

## Step 3. Which layers cause the gain
- Put MedGemma's activations into Gemma 4 layer by layer, and the reverse.
- Controls: activations from a different patient, and random changes of equal size.
- **Only layers 0 to 22 are informative for tokens before the last one.** Layers 24 to 41 reuse keys and values from layers 22 and 23. `hooks.py` explains it and a test proves it.
- The per layer embedding signal is not swapped. If results look odd, test it separately.

## Step 4. Crosscoder on those layers only
BatchTopK, trained on both models together, with latent scaling. Two seeds. Keep features that appear in both.

## Step 5. Steer Gemma 4
- Find directions on the search half of the calculators. Test once on the test half, using only questions that were not in the step 1 set of 300 (about 370). The halves were balanced on the step 1 gap and drawn once with seed 0.
  - Search: 4, 5, 8, 9, 10, 11, 17, 18, 20, 22, 23, 27, 30, 31, 32, 36, 40, 43, 44, 48, 51, 56, 58, 61, 62, 64
  - Test: 2, 3, 6, 7, 15, 16, 19, 21, 24, 25, 26, 28, 29, 33, 38, 39, 45, 46, 49, 57, 59, 60, 63, 65, 66, 67
- Add the exact method to the OSF registration before any steering run on benchmark items. The method is fixed in `scripts/steer_test.py` and described in `docs/STEERING_METHOD.md`.
- Compare with at least 20 random directions of the same length.
- Check GSM8K for damage, on 300 unused questions.
- Success: at least 50% of the gap, above all 20 random directions, and no more than 5 points lost on GSM8K.

## Step 6. 26B
Repeat steps 1 and 3 one model at a time. Google's 26B MedCalc gap is smaller (66.2 to 72.8), so 300 items is too few. New question: did tuning change which experts get picked? `capture_experts` is ready. Generation is very slow until the second 3090 is in.

## Alongside: Karl
- Review `prompts/seed_prompts.jsonl`.
- Write about 50 new calculation cases that cannot be in anyone's training data.
- Write about 100 grounded QA pairs, with the fact present or missing.
