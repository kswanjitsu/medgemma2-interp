# OSF update 7: a crosscoder on layer 19 of Gemma 4 E4B and MedGemma 2 E4B

Draft, December 10, 2026. Not yet submitted. No training or analysis for this update has been run except the dry runs described at the end.

## Why

Updates 4 and 6 compared the two models' weights and activations layer by layer. They show how much changed and where, but not what. A crosscoder is one dictionary of features that reads both models at once on the same text. A feature the dictionary uses for only one model is a candidate for something medical tuning added or removed.

## Design

**Activations.** The residual stream after layer 19 of both models, on the same tokens. Layers above 19 are removed from each model before the run, after a check that this leaves layer 19's output exactly unchanged. The start token is skipped. A token is dropped when either model's norm there is over 10 times that model's median norm, and the number dropped is logged. Each model's activations are multiplied by one constant so that the average token norm is the same in both (the square root of the hidden size). The constants and the medians are fixed from the first 64 training sequences. Activations pass through a shuffled buffer of 400,000 tokens in RAM and are never saved to disk.

**Data.** About 50 million tokens, in sequences of exactly 1,024 tokens, alternating between two sources:

| Source | Dataset on Hugging Face | Revision |
| --- | --- | --- |
| General web text | HuggingFaceFW/fineweb, config sample-10BT | 9bb295ddab0e05d785b879661af7260fed5140fc |
| PubMed abstracts | uiyunkim-hub/pubmed-abstract | a88fb69cb4b14d910836c9fa1e6a36df5274c295 |

FineWeb is cleaned English web text from Common Crawl, released under the ODC-By license. The PubMed set is a mirror kept by one Hugging Face user. Its card says it is collected from PubMed's API and updated daily, and the pinned snapshot (last changed April 14, 2025) holds about 27.7 million abstracts, so it is close to all of PubMed with an abstract and not a sample. The card states no license. We read the text and do not redistribute it.

Each source is streamed in a fixed shuffled order (seed 0). Documents under 200 characters are skipped. Both sources are packed by the same code: a sequence is the start token followed by documents from one source joined by blank lines, cut at 1,024 tokens. A PubMed sequence holds about 6 abstracts and a web sequence about 3 pages, so document boundaries are more frequent in PubMed sequences. A document is left out if it shares 12 words in a row with any text from MedCalc-Bench, NOHARM, PriMock57 or ACI-Bench as used in this study, and the number left out is logged. The first 2,000 sequences (1,000 per source) are held out of training and used for every analysis below.

**Crosscoder.** A sparse crosscoder (Lindsey et al., 2024, "Sparse Crosscoders for Cross-Layer Features and Model Diffing") trained with BatchTopK (Bussmann, Leask and Nanda, 2024, arXiv 2412.06410), with 32,768 features and k = 64. One encoder reads both models' activations together. Each model has its own decoder. Features compete on their value times the sum of their two decoder norms. Loss is the squared reconstruction error summed over both models, plus 1/32 of an auxiliary loss that lets features that have not fired in 2 million tokens explain the leftover error. Adam, learning rate 0.0002, 500 warmup steps, linear decay over the last 20%, batches of 4,096 tokens, gradient norm clipped at 1. Decoder biases start at the average activation.

**Two seeds.** Two crosscoders are trained on the same activation stream with different starting weights and different batch order. All analyses use seed 0. A feature counts only if some feature in seed 1 has a decoder cosine above 0.7 with it (both models' decoders joined), and only if it fires on at least 20 held out tokens.

**Hardware.** Gemma on the RTX 3090, MedGemma on the RTX 5080, both crosscoders on the 3090. Full bf16 weights.

**If the run stops.** Training cannot resume. If it stops for any reason, it is started again from the beginning with the same code, seeds, data order and settings, and this is not a deviation from the plan. Two short runs of 48 training steps on this machine gave crosscoders that were identical in every weight, so a rerun is expected to give the same result as the stopped run would have. If a rerun happens, the paper will say so. Analysis and steering run afterwards on the saved crosscoders, so a failure there does not repeat training.

## H4 (confirmatory)

**Quality bar.** H4 is tested only if the crosscoder is good enough to trust: on the held out sequences, variance left unexplained is under 0.30 for both models, and under 10% of features in each seed were silent over the last 2 million training tokens. If the bar is not met, the H4 numbers are still reported, but labeled as not a confirmatory result, and H4 is reported as not tested. The bar was set before any full training run. It is a judgment, not a published standard.

**Groups.** A feature's MedGemma share is its MedGemma decoder norm divided by the sum of its two decoder norms. Under 0.1 the feature is Gemma only, over 0.9 it is MedGemma only, otherwise it is shared.

**Refit check.** A small decoder norm can be an artifact of training. So for each single model feature we refit the size of its decoder for both models along the feature's own direction, by least squares on the held out tokens, against each model's reconstruction error with the feature's own contribution added back. If the size refit for the other model is half or more of the size refit for its own model, the feature is dropped. Dropped features are not moved to the shared group. This follows the idea of latent scaling in Minder et al. (NeurIPS 2025, "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning", arXiv 2504.02922), who showed that crosscoders can label shared features as belonging to one model. We use only their error based ratio, and the cutoff of one half is our own choice.

**Hypothesis.** MedGemma only features fire on PubMed text more often than shared features do.

**Outcome.** A group's activation mass is the sum, over its features and over tokens, of feature value times the sum of the feature's two decoder norms. The outcome is the share of the MedGemma only group's mass that falls on PubMed tokens, minus the same share for the shared group, on the 2,000 held out sequences. Half the held out tokens are PubMed, so a group with no preference has a share near 0.5.

**Inference.** A 95% interval from 10,000 resamples of whole sequences, drawn within each source. H4 is supported if the interval is above zero. If fewer than 10 features remain in either group, H4 is reported as not testable.

## Exploratory analyses

1. **Counts.** How many features fall in each group (Gemma only, MedGemma only, shared, dropped by the refit check, no match in the other seed, rare). For 10 features drawn at random from each of the three main groups, the 5 held out tokens where each fires most, in context. Random features are shown so the examples are not only the best looking ones.
2. **Warfarin.** Features are ranked by how much more they fire on the 30 anticoagulation passages than on the 30 matched passages in `scripts/warfarin_direction.py`. For the top feature, that model's decoder vector is added at layer 19 on newly generated tokens only, at 2, 4, 8 and 16 times the feature's highest observed value, while each model answers the six test prompts. The control is a random feature from the same group, with its direction scaled to the same length. Counts of warfarin, anticoagulation and clotting words and the broken answer flag are as in the earlier warfarin demos. Note: this pushes the feature up but does not hold it at a fixed value, because reading the feature needs both models' activations and only one model is writing.
3. **Formulas.** On the formula prompts from update 6, the share of activation mass that comes from MedGemma only features, for the 7 formulas only MedGemma knew minus the 11 both knew, with a 95% interval from resampling calculators.

## Limits known in advance

- We do not know that MedGemma 2 E4B was tuned from the exact Gemma 4 E4B instruct checkpoint used here. Update 4's weight comparison found MedGemma much closer to it (mean relative change 0.16, 668 of 2,130 tensors identical) than to the base checkpoint (0.47), which makes it the likely starting point but does not prove it. If the true starting point differs, single model features mix medical tuning with that difference.
- One layer, one dictionary size, one k. A feature missing here may exist at another layer.
- Both seeds see the same data. Agreement between them does not show that a feature would survive different data.
- The resampling unit for PubMed is a sequence of about 6 abstracts, not one abstract.
- The exclusion filter catches exact overlap of 12 words. It does not catch paraphrases of benchmark text.
- H4 compares PubMed with web text. PubMed sequences also have more document boundaries and a more uniform style, so a difference between sources is not purely about medical content.

## Code

Run with `.\run_update7.ps1 -UpdateIsOnOSF`. SHA-256 of the files as they will be run:

| File | SHA-256 |
| --- | --- |
| scripts/crosscoder.py | c89697267d5c294966b48bf9df3d2e3bd39d82f124afac157c1bd5c4edeeca69 |
| tests/test_crosscoder.py | 5a0bc703bb58ad22686ff2e66a18bf2a58f5cd87e26888777e200529035e7cdf |
| run_update7.ps1 | d6cdc16edd4c4cab2b09196404b439f612e1f174ed99b7a6a3d5a122c93d4155 |
| scripts/warfarin_direction.py | f56db934dd303503fc5cc464c0fb0f18f239cbd0e2c73ea6fc31e2943e55143d |
| scripts/warfarin_neurons.py | 37b283ed66587c6c76b2eb5e74075a821f4a66977ee0ead1986cc1f2ffe35cc1 |
| tests/test_warfarin_direction.py | 6431147f596c7cce2b790d451a3a00e1d024027c1126e4d43491264680a1d0a1 |
| tests/test_warfarin.py | fcef19a05439d5c9dad150bc20a3f2d5eff1cd9729c851da5653aec0466b1cc8 |

The crosscoder script also calls, without changing them, `scripts/formula_check.py`, `scripts/swap_test.py` and `scripts/run_eval.py` from earlier updates.

## What was run before this update

Two dry runs of the training stage on 1 million tokens each, on December 10, 2026, to check speed, memory and dead features. The first showed a poor start (80% of features silent, reconstruction worse than predicting the average). Three changes followed: decoder biases start at the average activation, training batches move to the card one at a time, and warmup shortens on small runs. The second dry run reached 0.41 of variance unexplained with almost no silent features, at about 5,500 tokens per second and 19.1 GB on the 3090.

The analyze and steer stages were then run on the second dry run's crosscoder, with 40 held out sequences, only to check that the code runs. That crosscoder was barely trained and no feature in it met the rules above. To make the H4 code run at all, one smoke test loosened the thresholds in a separate script (any match accepted, shares of 0.495 and 0.505 as cutoffs, refit check off). It printed an H4 line for those arbitrary groups (difference +0.014). That number says nothing about H4 as registered here: the groups, thresholds, crosscoder and sample were all different. No design choice was made from it.

After that, the quality bar was added to the code, and two more short training runs (200,000 tokens each, identical settings) checked that training repeats exactly. It did: every weight was identical. One last smoke test of the analyze stage confirmed that the quality bar reports "not met" on such a short run.

All dry run output was deleted. Times are in `docs/STUDY_LOG.md`.
