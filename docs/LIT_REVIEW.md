# Prior work

Checked December 7, 2026. This was a targeted search. Papers were read through page summaries or abstracts, so open the original before citing a number. "Not found" means not found in this search.

## Closest to this study
**Beyond Endpoint Gains: A Weight-Delta Audit of Medical Specialization** (arXiv 2608.20768). Scales the weight difference between Gemma 3 4B and MedGemma 4B up and down.
- Medical multiple choice rose from 0.498 to 0.582.
- MLP weights carried the most, but random MLP subsets of matched size did as well (0.814 vs 0.699 retention).
- No component family uniquely explained the gain. It did not test knowledge against better use of existing ability.
- For us: matched random controls are required, and a clean localized answer may not exist.

**Clinical Concept Centers in LLMs** (arXiv 2610.02829). Eleven models, including Gemma 3 and MedGemma at 4B and 27B.
- Steering along a disease chapter direction raised the right answer's probability in all 11.
- MedGemma 4B showed a smaller effect than Gemma 3 4B, but its feature dictionary was borrowed from Gemma.
- For us: never read MedGemma only through a dictionary trained on Gemma.

**Understanding Clinical Reasoning Variability in Medical LLMs** (medRxiv 2026.01.26.26344845). Sparse autoencoder on MedGemma 27B, layer 52, about 1 billion MIMIC-IV tokens. Ablation measured next token loss, and we saw no comparison with Gemma 3.

## Evidence against expecting easy wins
**Interpretability without actionability** (arXiv 2603.18353). On 400 triage vignettes, probes separated hazardous cases at 98.2% AUROC while the model's output caught 45.1%. SAE steering had no effect. Another method did no better than random changes.

## Methods we use
- **Base Models Know How to Reason, Thinking Models Learn When** (arXiv 2510.07364). Steering 12% of tokens recovered up to 91% of the gap to thinking models. This is the template for our hypothesis.
- **Overcoming Sparsity Artifacts in Crosscoders** (arXiv 2504.02922). L1 crosscoders wrongly label shared features as new. Use BatchTopK and latent scaling.
- **Narrow Finetuning Leaves Clearly Readable Traces** (arXiv 2510.13900). Cheap check using activation differences on unrelated text. Mixing in pretraining data can remove the trace, so a null is weak evidence.
- **A Mechanistic Investigation of Supervised Fine Tuning** (arXiv 2605.11426). Gemma 3 1B. Raw activations stayed over 0.96 similar while SAE features shifted a lot, with no control for dictionary mismatch.

## The benchmark
**MedCalc-Bench Doesn't Measure What You Think** (arXiv 2603.02222). Found over 20 errors in the calculator code. Giving models the formula raised accuracy from about 52% to 81 to 85%. The author argues it mostly measures formula recall and arithmetic. This is why step 1 has three MedCalc conditions.

## Tooling
- Gemma Scope 2 covers Gemma 3. No official set for Gemma 4 was found.
- `575-lab/kiji-inspector-google-gemma-4-E4B-it` has SAEs for some E4B layers. Layers 17, 23 and 29 reconstruct well, but at layer 17 only 3.8% of features are listed as alive. Not a foundation for claims.

## Gap
We found no published model diffing on MedGemma 2, and none that tests new knowledge against better use of existing ability for a medical fine tune. MedGemma 2 came out December 3, so search again before writing anything up.
