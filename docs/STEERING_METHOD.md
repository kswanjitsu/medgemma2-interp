# Steering method (H2), fixed December 8, 2026

Written before any steering run on benchmark items, and before the formula swap results were seen. Code: `scripts/steer_test.py`.

**Finding directions.** Only first stage answers from the 26 search calculators are used. Two directions are tried.
1. Tuned: both models read the same questions with MedGemma 2's plain answers. The direction is MedGemma 2's average activation minus Gemma 4's.
2. Example: Gemma 4 reads its own worked example answers twice, with and without the worked example in view. The direction is the difference.

Averages are taken over the answer tokens, then questions, then calculators. Answers that were cut off are left out.

**Pushing.** The direction is added to Gemma 4's residual stream after one layer, at every token. Layers: 10, 21 and 30 (counting from 0). Strengths: 5%, 10% and 20% of Gemma 4's average activation size at that layer. That makes 18 settings.

**Choosing one.** All 18 are run on 78 search questions (3 per calculator). The best 3 are then run on the remaining search questions and on GSM8K questions 601 to 700. We pick the one with the highest MedCalc accuracy over all search questions, among those that cost at most 5 points on GSM8K. If none qualifies, we pick the one that costs least. Ties at the first step go to the weaker push, then the earlier layer, then the tuned direction.

**Testing.** The chosen setting, plain Gemma 4 and MedGemma 2 each answer the unused questions from the 26 test calculators once. GSM8K damage is measured on questions 301 to 600. The 20 random directions use the same layer and strength.

**Hardware.** The search and the random directions are split between an RTX 3090 (batch size 12) and an RTX 5080 (batch size 6). The chosen setting, plain Gemma 4 and MedGemma 2 are all tested on the 3090.

**Changes from the registration.** Batch size 6 on the 5080, where the registration says 12. Also, the random directions are run only if H2 could still be supported. If the gap is 5 points or less, or the push recovers less than half the gap, or it costs more than 5 points on GSM8K, random runs cannot change the answer and are skipped.
