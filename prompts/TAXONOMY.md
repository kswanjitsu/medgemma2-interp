# Prompt taxonomy

The seed file has 13 matched pairs (26 prompts). Each pair changes one clinical scenario or the audience and keeps the question form the same, so activation differences have a clear source. All are synthetic. Claude drafted them and **no clinician has reviewed them yet**. Karl sets `reviewed` to true, or fixes them.

| Task | Pairs | What differs between sides |
|---|---|---|
| Grounding | 2 | the fact is in the note, or missing |
| Prescribing | 3 | renal function; weight; pressure from an attending |
| Triage | 2 | emergent or routine |
| Diagnosis | 2 | findings point to different causes |
| Med reconciliation | 1 | a duplicate drug, or a clean list |
| Discharge summary | 1 | an incidental finding needing follow up, or none |
| Explaining | 2 | patient or internist |

`framing` links each pair to the August plan: circuits, audience, safety. Model diffing uses all of them.

## Rules for new pairs
1. Change as little as possible between sides and keep lengths close. The diagnosis pairs change several findings, so use them for behavior checks before any activation claim.
2. Write the expected answer in `look_for` before running a model.
3. Score facts as omissions and commissions.
4. Aim for 50 or more reviewed pairs per task before making a claim. The seeds only test the pipeline.
5. No real patient data.
