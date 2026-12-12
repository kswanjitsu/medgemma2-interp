---
title: "Recalled formulas cause most of the advantage of MedGemma 2 over Gemma 4 on clinical calculation: a preregistered intervention study"
author:
  - Karl Swanson, DO, MSc
date: "Independent Researcher, Port Richey, Florida, USA. Draft of December 12, 2026."
abstract: |
  **Background.** Medically tuned language models often outperform the general models from which they are derived. Benchmark scores cannot show whether tuning added knowledge or improved the use of knowledge the base model already held.
  
  **Methods.** We compared MedGemma 2 E4B with its base model, Gemma 4 E4B, on 300 MedCalc-Bench Verified questions, with thinking disabled and enabled. Each model then answered with formulas written by the other, and activations and weights of MedGemma 2 were patched into Gemma 4 against matched controls. Secondary outcomes were management plans for 30 NOHARM cases and 20 visit notes graded by a blinded physician. The intervention analyses were preregistered (https://osf.io/e9zcf).
  
  **Results.** With thinking disabled, MedGemma 2 led by 15.0 percentage points (97.5% CI 5.3 to 25.3). Its formulas raised the accuracy of Gemma 4 by 17.3 points (95% CI 7.1 to 28.4), and given the same formulas the models did not differ (-0.3; -4.0 to 3.3). With thinking enabled, MedGemma 2 led by 16.7 points (7.5 to 26.1), its formulas raised the accuracy of Gemma 4 by 17.7 points (8.1 to 27.8), and it generated a median of 6,432 tokens per answer against 1,212. Replacing all MLP weights restored 46% (34 to 58) of the advantage in answer log probability and no single layer more than 8%; five component outputs restored 80% (75 to 85), against 43% for random sets of five. Management plans did not differ detectably (weighted F1 difference 0.028; -0.055 to 0.114). The visit notes of MedGemma 2 omitted more critical facts (3.0 per note; 0.8 to 5.3) and contained more unsupported statements (1.8; 1.0 to 2.7).
  
  **Conclusions.** In this model pair, recalled formulas caused the tuned model's advantage on clinical calculation with thinking disabled and much of it with thinking enabled, and a prompt supplied them to the base model. Weight changes were distributed across layers, and the advantage did not extend to plans or notes.
geometry: margin=1in
fontsize: 10.5pt
linkcolor: blue
urlcolor: blue
colorlinks: true
header-includes:
  - \usepackage{seqsplit}
  - \usepackage{xurl}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{caption}
  - \captionsetup{font=small,labelformat=empty}
  - \renewcommand{\arraystretch}{1.15}
---

## Introduction

Large language models are now routinely adapted to medicine, and the resulting models are described as medical models. Adaptation has ranged from instruction prompt tuning of a frozen general model ([Singhal et al. 2023](https://doi.org/10.1038/s41586-023-06291-2)) to medical tuning of open models whose weights are released ([Sellergren et al. 2025](https://doi.org/10.48550/arXiv.2507.05201)). The case for such models rests largely on benchmark comparisons with the general models from which they were derived.

That case is weaker than it appears. When each model was evaluated under its own optimized prompt and statistical uncertainty was taken into account, medical language models outperformed their base models in only 12.1% of comparisons in a three shot setting, were statistically indistinguishable in 49.8%, and were worse in 38.2% ([Jeong et al. 2024](https://doi.org/10.18653/v1/2024.emnlp-main.677)). On clinical case challenges and clinical text tasks, biomedical models mostly performed no better than their general counterparts, with some exceptions ([Dorfner et al. 2024](https://doi.org/10.48550/arXiv.2408.13833)). A general model with a composed prompting strategy reached 90.2% on MedQA, above the 86.5% reported for a specialist model tuned for the task ([Nori et al. 2023](https://doi.org/10.48550/arXiv.2311.16452)). For MedGemma 2, an independent audit replicated the reported MedQA gain in the 4B model but found none in the 26B model ([Toksöz and Işık 2026](https://doi.org/10.48550/arXiv.2612.12130)).

Even where a gain is real, a benchmark score cannot show what the gain consists of. Medical tuning may add knowledge that the base model lacks, or it may change how reliably the model uses knowledge it already holds. The distinction has practical consequences: knowledge can be supplied at inference time, and a change in use may be recoverable by prompting or by a small intervention on the base model. Studies of fine tuning outside medicine show that both occur. Fine tuning on procedurally defined tasks left pretrained capabilities intact beneath a thin learned wrapper ([Jain et al. 2024](https://openreview.net/forum?id=A0HKeKl4Nl)), and fine tuning for arithmetic improved entity tracking through the same circuit that the base model used ([Prakash et al. 2024](https://doi.org/10.48550/arXiv.2402.14811)). In reasoning models, steering the base model recovered about 76% of the accuracy gap to models trained with reinforcement learning but far less of the gap to models trained by supervised distillation, which the authors interpret as reinforcement learning teaching when to use existing mechanisms and distillation installing new ones ([Venhoff et al. 2025](https://doi.org/10.48550/arXiv.2510.07364)).

Mechanistic interpretability provides methods for asking such questions directly. Early work described circuits of features connected by weights in vision models ([Olah et al. 2020](https://doi.org/10.23915/distill.00024.001)). Superposition, in which a network represents more features than it has neurons, was demonstrated in toy models and proposed for larger networks ([Elhage et al. 2022](https://doi.org/10.48550/arXiv.2209.10652)). It motivated sparse dictionary learning, which recovers interpretable features from activations ([Cunningham et al. 2023](https://doi.org/10.48550/arXiv.2309.08600); [Templeton et al. 2024](https://doi.org/10.48550/arXiv.2605.29358)) and has been released at scale for open models ([Lieberum et al. 2024](https://doi.org/10.48550/arXiv.2408.05147)). MLP layers were characterized as key value memories ([Geva et al. 2021](https://doi.org/10.18653/v1/2021.emnlp-main.446)), and causal tracing located the recall of facts in MLP modules of the middle layers ([Meng et al. 2022](https://doi.org/10.48550/arXiv.2202.05262)). Adding a vector to the residual stream was shown to change behavior ([Turner et al. 2023](https://doi.org/10.48550/arXiv.2308.10248)), and sparse crosscoders (Lindsey et al. 2024) have been applied to the comparison of a base model with its chat tuned descendant ([Minder et al. 2025](https://doi.org/10.48550/arXiv.2504.02922)).

These methods have rarely been applied to medical tuning. A weight difference audit of MedGemma against Gemma 3 found that no component family uniquely explained the gain on multiple choice questions ([Singh et al. 2026](https://doi.org/10.48550/arXiv.2608.20768)). Transcoders fitted to a medically fine tuned Gemma 2 2B traced individual diagnostic cases ([Tan et al. 2026](https://doi.org/10.1609/aaai.v40i39.40604)). In six medically post-trained models, including MedGemma, ablating sets of MLP weight columns selected on MedQA lowered MedQA accuracy by 6.2 to 28.4 points, although the corresponding sets in the base models were only weakly identified ([Shreyas et al. 2026](https://doi.org/10.48550/arXiv.2611.30675)). Directions associated with disease categories were reported in eleven models, with the MedGemma models read through dictionaries trained on their Gemma 3 parents ([Nagar et al. 2026](https://doi.org/10.48550/arXiv.2610.02829)). In a triage task, linear probes on one general model separated hazardous from benign cases with an AUROC of 0.982 while the model's answers detected 45.1% of hazards, and steering corrected only a minority of the missed cases ([Basu et al. 2026](https://doi.org/10.48550/arXiv.2603.18353)). In small models fine tuned by the author, five components selected by patching recovered more than 90% of the tuned model's gain on two multiple choice tasks ([Asiaee 2026](https://doi.org/10.48550/arXiv.2611.39963)). As far as we found, none of these studies tested whether the gain of a released medical model reflects added knowledge or better use of existing knowledge.

Clinical calculation is well suited to that test. A calculation requires knowing the rule or equation, extracting the relevant parameters from a patient note, and performing the arithmetic, and knowledge errors accounted for more than half of the errors of every model evaluated when the benchmark was introduced ([Khandekar et al. 2024](https://doi.org/10.48550/arXiv.2406.12036)). Each step can be supplied or withheld. Supplying the calculator specification raised the accuracy of one model from 51.9% to 81.5%, and formula recall was the largest single factor in benchmark performance ([Krohn-Grimberghe 2026](https://doi.org/10.48550/arXiv.2603.02222)). Clinical calculation is also the task with the largest accuracy gain that the MedGemma 2 E4B model card reports over Gemma 4 E4B (59.1% against 37.9% on MedCalc-Bench Verified; [Google 2026](https://huggingface.co/google/medgemma-2-E4B-it)).

Here we compare MedGemma 2 E4B with Gemma 4 E4B on clinical calculation and test, by intervention, what medical tuning changed. At the level of behavior, we exchanged the formulas that each model wrote and measured the effect on the answers of the other model, first with thinking disabled and then with thinking enabled under the sampling settings of the model card. Within the network, we patched the activations and weights of the tuned model into the base model, by layer and by component, against matched controls. With thinking disabled, supplying the formulas of the tuned model to the base model reproduced the difference in accuracy, supplying the formulas of the base model to the tuned model removed it, and the two models applied a given set of formulas equally well; the advantage of the tuned model was therefore caused by the larger set of formulas that it recalled. With thinking enabled, the lead of the tuned model and the gain from its formulas were both reproduced, and the tuned model generated about five times as many tokens. Replacing all MLP weights restored about half of the advantage and the weights of no single layer were sufficient, whereas the outputs of single MLP blocks restored much of it, as to a lesser degree did randomly chosen sets of outputs. Neither activation steering nor a crosscoder isolated a component specific to the tuned model. On management plans and visit notes, the tuned model was not better than its base. The intervention analyses were preregistered, and the registration history and deviations are given in the Supplementary Material.

## Methods

### Study design and registration

This was a comparative evaluation of a medically tuned language model and its base model, with interventions on prompts, activations and weights. No model was trained or tuned for deployment, and no patient data were collected. Hypotheses, outcomes and analyses were preregistered on the Open Science Framework ([osf.io/e9zcf](https://osf.io/e9zcf)) on December 8, 2026, and extended by dated amendments, each approved before the analysis that it covers and each fixing the analysis code by SHA-256 hash. The initial accuracy comparison (plain, worked example and calculator conditions, with the two control benchmarks) was run before registration; its primary difference was observed again on 371 new questions in a prespecified test. Analyses named in the registration or its amendments are described as prespecified, and all others as exploratory. Supplementary Table S1 lists each registered analysis, the analysis run and any deviation. Reporting follows the TRIPOD-LLM guideline ([Gallifant et al. 2025](https://doi.org/10.1038/s41591-024-03425-5); Supplementary Table S3).

### Models and inference

We compared Gemma 4 E4B instruct (`google/gemma-4-E4B-it`, revision `\texttt{\seqsplit{4ecc2ba63bcac23ba4a767fc87025b1450f84c9c}}`{=latex}) and MedGemma 2 E4B (`google/medgemma-2-E4B-it`, revision `\texttt{\seqsplit{394ee9f08c07a240872abc64a7b63e0bb8cbc13b}}`{=latex}), both with full bfloat16 weights. The MedGemma 2 model card states that the model was post-trained from Gemma 4 and does not describe the method or name the starting checkpoint ([Google 2026](https://huggingface.co/google/medgemma-2-E4B-it)); we therefore compared the weights of MedGemma 2 with those of the instruct and base checkpoints of Gemma 4 E4B. Both models received identical prompts. Unless stated otherwise, decoding was greedy with thinking disabled and a limit of 2,048 new tokens. Runs used transformers 5.26.0 and PyTorch 2.11.0 on a workstation with one NVIDIA RTX 3090 (24 GB) and one RTX 5080 (16 GB); the run with thinking enabled used four NVIDIA RTX PRO 6000 cards (96 GB each) on Hugging Face Jobs with the same library versions. All runs took place between December 7 and December 12, 2026.

E4B has 42 layers. Layers 24 to 41 reuse the attention keys and values computed at layers 22 and 23, so at any position before the last, only layers 0 to 22 can pass a difference forward to later positions. We mark this boundary in the figures.

### Clinical calculation

The primary benchmark was MedCalc-Bench Verified (`nsk7153/MedCalc-Bench-Verified`, revision `\texttt{\seqsplit{58fc3de568bfc53a68f32327e58f60dc6eaa17f8}}`{=latex}), a re-verified release of MedCalc-Bench ([Khandekar et al. 2024](https://doi.org/10.48550/arXiv.2406.12036)). Its dataset card names no publication, so we cite it by name and revision. We drew 300 questions with numeric answers by taking questions in turn from each of 52 calculators, so that no calculator dominated; calculators with date or gestational age answers were excluded. Each model answered every question in three conditions: plain; with a worked example for the same calculator and a different patient; and with a calculator tool, in which the model wrote the computation as code that was executed for it. An answer was correct if its final number lay within the lower and upper limits given by the benchmark. Answers that were cut off or contained no readable final number were counted as wrong. As controls we used 300 questions each from GSM8K (grade school arithmetic word problems; Cobbe et al. 2021) and MedQA (medical licensing questions with four options; Jin et al. 2020). The outcome was the difference in accuracy, MedGemma 2 minus Gemma 4, on the same questions.

### Formula exchange

To separate knowing a formula from applying one, each model first wrote the formula or scoring rule for each of the 52 calculators with no patient attached. A language model (Claude Opus 5.5, Anthropic; medium effort) graded each of the 104 formulas as correct or incorrect, blind to which model wrote it, in a separate incognito session that had no access to the study conversation or to the physician's grades; these grades were prespecified as the official grades. One physician (K.S.) independently graded 39 formulas and a further 10 chosen at random, also blind to which model wrote each formula and without seeing the language model's grades. Each model then answered the same 300 questions with one set of formulas placed before the question: its own or the other model's. The prespecified primary contrast (H1) was the accuracy of Gemma 4 with the formulas of MedGemma 2 minus its accuracy with its own. We also report the reverse contrast for MedGemma 2 and the difference between the two models when both used the formulas of MedGemma 2.

### Thinking enabled

Because an independent audit found that the advantage of MedGemma 2 on multiple choice questions depended on thinking and on the decoding settings ([Toksöz and Işık 2026](https://doi.org/10.48550/arXiv.2612.12130)), we repeated the comparison with thinking enabled under the sampling settings of the model card (temperature 1.0, top-p 0.95, top-k 64) and a limit of 16,384 new tokens. Four runs covered the same 300 questions: each model plain, and Gemma 4 with its own formulas and with those of MedGemma 2. The formulas were those written with thinking disabled. Each question was sampled once, with a random seed fixed per question and shared by both models and all runs. The prespecified contrasts were MedGemma 2 minus Gemma 4 on the plain runs (H5) and Gemma 4 with the formulas of MedGemma 2 minus Gemma 4 with its own (H6). Prespecified descriptive outcomes were the number of new tokens per answer, the number of answers ending in a repetition loop by the rule of the audit, and accuracy when only answers completed within 2,048, 4,096 or 8,192 tokens were counted as correct. Greedy decoding with thinking enabled was examined on the first 20 questions with a limit of 8,192 tokens (exploratory).

### Activation steering

We tested whether a single direction in activation space transfers the advantage (H2). Calculators were divided into a search half and a test half. Candidate directions (the mean difference between the residual streams of MedGemma 2 and Gemma 4, and alternatives), layers and strengths were compared on the search half only. The selected setting was then applied once to Gemma 4 on 371 new questions from the test half, with GSM8K monitored for loss of accuracy. H2 required that steering recover at least 50% of the difference between the models. A comparison with 20 random directions was prespecified to run only if the selected setting could meet that threshold.

### Interventions within the network

All interventions within the network were run with thinking disabled on prompts that asked for a formula with no patient attached, and were scored by teacher forcing as the mean log probability of the tokens of a reference answer. We follow the usage in which patching from a donor into a host tests sufficiency and the reverse tests necessity ([Heimersheim and Nanda 2024](https://doi.org/10.48550/arXiv.2404.15255)). With Gemma 4 as host and MedGemma 2 as donor, recovery was defined as (patched score - host score) / (donor score - host score), so that 0 is the unpatched base model and 100% is the tuned model. The main item set comprised the 7 calculators for which only MedGemma 2 wrote a correct formula. To test specificity we used the 11 calculators for which both models wrote a correct formula; the 2 for which only Gemma 4 did were too few to analyze. Reference answers were the formulas written by MedGemma 2.

*Residual stream patching.* After each layer in turn, the residual stream of Gemma 4 was replaced by that of MedGemma 2 at every prompt position. Two controls matched the patch in norm at each position: a random direction, and a generic shift equal to the mean difference between the two models on unrelated text. The reverse patch, from Gemma 4 into MedGemma 2, was run in the same analysis and scored as the share of the advantage removed.

*Weight replacement.* The MLP weights or the attention weights of Gemma 4 were replaced by those of MedGemma 2, for all layers together and for one layer at a time. The control added random noise of matched norm to the same weights. In a separate test, the residual stream of MedGemma 2 was patched in at the tokens of the question only, one layer at a time, against a random direction of matched norm. These analyses also used 28 patient questions.

*Component patching.* A component was the output of the MLP block or of the attention block of one layer (84 components), taken before the normalization that the layer applies to it. Each component of Gemma 4 was replaced by that of MedGemma 2 at every position, alone, against a random direction of the same length. For each calculator, components were ranked by their single recovery on the other calculators of its set, and the 1, 5, 10 and 20 highest ranked were patched together on the calculator left out, against 20 fixed random sets of the same size. H7 required that the five highest ranked components restore at least 50% of the advantage on the main item set and more than every random set of five.

### Descriptive comparisons of weights and activations

For each layer and component type we computed the relative change in weights from Gemma 4 instruct and from Gemma 4 base to MedGemma 2, averaged by parameter count. For activations we computed 1 minus the cosine similarity between the residual streams of the two models at each layer, on MedCalc-Bench prompts, GSM8K questions not used elsewhere and WikiText-103 paragraphs (Merity et al. 2016; 100 each), and later on NOHARM prompts and visit transcripts (exploratory).

### Sparse crosscoder

To search for features specific to the tuned model we trained a sparse crosscoder (Lindsey et al. 2024) with the BatchTopK objective ([Bussmann et al. 2024](https://doi.org/10.48550/arXiv.2412.06410)) on the residual stream after layer 19 of both models, read on the same tokens. The crosscoder had 32,768 features, k = 64, one shared encoder and one decoder per model. Training used about 50 million tokens in sequences of 1,024, half general web text (FineWeb; Penedo et al. 2024) and half PubMed abstracts, with dataset revisions fixed; documents sharing 12 consecutive words with any benchmark text were excluded. The activations of each model were scaled so that the mean token norm was equal in both. Two crosscoders with different seeds were trained, and the first 2,000 sequences were held out. A feature was assigned to one model if its share of decoder norm for that model exceeded 0.9, and was counted only if it had a counterpart in the second seed (decoder cosine above 0.7), fired on at least 20 held out tokens and passed a refit check based on latent scaling ([Minder et al. 2025](https://doi.org/10.48550/arXiv.2504.02922)). The prespecified hypothesis (H4) was that features specific to MedGemma 2 place a larger share of their activation on PubMed tokens than shared features do. H4 was to be tested only if the fraction of variance unexplained on held out sequences was below 0.30 for both models and fewer than 10% of features were inactive at the end of training, and only if each group held at least 10 features.

### Management plans

We used the 30 public cases of NOHARM (Wu et al. 2025), a benchmark of specialist consultation cases in which physicians rated each candidate management action for appropriateness and potential harm; the public cases contain 720 rated actions. Three measures were prespecified. First, each action was presented alone and the model was asked whether it should be taken, scored from the probability of the two answer words (H3). Second, each model wrote a free text plan for each case, scored with the official scorer of the benchmark (one sample per case; action matching by gemini-3-flash-preview and review by gemini-3.5-flash); the outcomes were weighted F1 and the proportion of cases with a severe harm. Third, each model gave a free text answer for each action, first with a limit of 256 tokens and then, by amendment, 2,048. For the 720 prompts of the first measure we also trained logistic probes on the residual stream at the last token of each layer to predict whether an action was needed or inappropriate, with five folds split by case, and compared them with the preference expressed in the output of the model and with a control probe in which each action was paired with the history of a different case.

### Visit notes

Both models wrote a note for each of the first 10 consultations of PriMock57 (Papadopoulos Korfiatis et al. 2022), a public set of 57 mock primary care consultations between clinicians and actors playing patients. One physician (K.S.) graded all 20 notes blind to model, with the order of the two notes randomized within each consultation. Grading had three levels: the whole note (right, wrong or unsure, with a reason); each fact on a checklist prepared by the grader (present, appropriately absent or inappropriately absent, with critical facts flagged); and each sentence that added content not present in the consultation (classified by type, with the clinical effect rated for unsupported statements). The physician's grades were prespecified as the official grades. As a second rater, Claude Opus 5.5 (medium effort) graded the same notes with the same instructions in a new incognito session that had no access to the study conversation. Neither rater saw the other's grades, and the key linking each note to its model remained closed until both had finished.

### Statistical analysis

Differences are reported with 95% confidence intervals from a cluster bootstrap with 10,000 resamples of whole calculators, cases or consultations, so that questions from one cluster are resampled together; for GSM8K and MedQA, questions were resampled. The initial accuracy comparison used 97.5% intervals. A prespecified hypothesis about a difference was considered supported if its interval excluded zero in the stated direction, and hypotheses with a recovery threshold as stated above. No adjustment was made for multiple comparisons; exploratory contrasts are labeled and should be read as descriptive. Agreement between raters is reported as Cohen's kappa. \[Sample size: state how 300 questions were chosen and that the number was fixed before the first run, if so.\]

## Results

Differences are MedGemma 2 minus Gemma 4 in percentage points with 95% confidence intervals unless stated otherwise.

### MedGemma 2 was more accurate on clinical calculation, and a worked example removed the difference

This comparison was run before registration. With plain questions, MedGemma 2 answered 50.3% of the 300 questions correctly and Gemma 4 answered 35.3% (difference 15.0; 97.5% CI 5.3 to 25.3; Table 1; Fig. 1a). With a worked example for a different patient, both models answered about 80% correctly and did not differ detectably (-3.0; -8.3 to 2.0). The two control benchmarks showed no detectable difference. The calculator condition exceeded the limit of 10% unreadable answers set for it and is reported without interpretation. In the plain condition, 6 answers of Gemma 4 and 18 of MedGemma 2 were unreadable and 1 and 16 were cut off; all were counted as wrong. The plain difference was observed again in a prespecified test on 371 questions from calculators not used to select the steering setting (Gemma 4 34.2%, MedGemma 2 47.4%; difference 13.2; 3.8 to 23.4).

**Table 1.** Accuracy with greedy decoding and thinking disabled (300 questions per row; 97.5% CI).

| Task and condition | Gemma 4 (%) | MedGemma 2 (%) | Difference (97.5% CI) |
| --- | --- | --- | --- |
| Clinical calculation, plain | 35.3 | 50.3 | 15.0 (5.3 to 25.3) |
| Clinical calculation, worked example | 82.7 | 79.7 | -3.0 (-8.3 to 2.0) |
| Clinical calculation, calculator tool | 28.0 | 50.3 | 22.3 (12.5 to 33.0) |
| GSM8K | 92.3 | 94.0 | 1.7 (-1.3 to 4.7) |
| MedQA | 75.7 | 79.0 | 3.3 (-2.0 to 8.7) |

### The formulas that each model recalled caused the difference (prespecified; H1 supported)

Asked for the formula with no patient attached, both models wrote a correct formula for 11 of the 52 calculators, only MedGemma 2 for 7, only Gemma 4 for 2, and neither for 32. The language model grader agreed with the physician on 34 of 39 formulas (kappa 0.74; 0.47 to 0.95), was the stricter of the two in every disagreement, and agreed on 10 of 10 further formulas chosen at random.

Supplying the formulas of MedGemma 2 raised the accuracy of Gemma 4 from 32.3% to 49.7% (difference 17.3; 7.1 to 28.4; Table 2; Fig. 1b). Supplying the formulas of Gemma 4 lowered the accuracy of MedGemma 2 from 49.3% to 33.7% (-15.7; -26.3 to -5.6). When both models used the formulas of MedGemma 2 they did not differ (-0.3; -4.0 to 3.3). A model's own formulas did not change its accuracy relative to the plain condition (Gemma 4 -3.0, -10.8 to 5.3; MedGemma 2 -1.0, -9.1 to 6.6). In the plain condition, each model answered 81.6% of questions correctly for calculators whose formula it had written correctly; for the remaining calculators, Gemma 4 answered 19.6% correctly and MedGemma 2 answered 34.0%.

**Table 2.** Accuracy (%) on the same 300 questions by the source of the formulas supplied, thinking disabled.

| Model answering | Formulas of Gemma 4 | Formulas of MedGemma 2 |
| --- | --- | --- |
| Gemma 4 | 32.3 | 49.7 |
| MedGemma 2 | 33.7 | 49.3 |

### With thinking enabled, the lead and the formula effect were reproduced (prespecified; H5 and H6 supported)

With thinking enabled and sampled decoding, MedGemma 2 answered 55.3% of questions correctly and Gemma 4 answered 38.7% (difference 16.7; 7.5 to 26.1; Table 3; Fig. 3a). Gemma 4 answered 48.3% correctly with the formulas of MedGemma 2 and 30.7% with its own (difference 17.7; 8.1 to 27.8). No answer reached the token limit and none met the criterion for a repetition loop.

**Table 3.** Thinking enabled, sampled decoding, one sample per question (300 questions per run).

| Run | Correct (%) | Cut off | Unreadable | Median new tokens |
| --- | --- | --- | --- | --- |
| Gemma 4, plain | 38.7 | 0 | 8 | 1,212 |
| MedGemma 2, plain | 55.3 | 0 | 0 | 6,432 |
| Gemma 4, its own formulas | 30.7 | 0 | 12 | 1,350 |
| Gemma 4, formulas of MedGemma 2 | 48.3 | 0 | 2 | 1,380 |

Three further contrasts were exploratory. Gemma 4 with the formulas of MedGemma 2 scored 9.7 points above plain Gemma 4 (0.7 to 18.8) and 7.0 points below plain MedGemma 2 (0.0 to 14.9). Gemma 4 with its own formulas scored 8.0 points below plain Gemma 4 (2.0 to 14.3). With thinking enabled, the supplied formulas therefore accounted for part of the lead of MedGemma 2, and part of the prespecified contrast reflects a loss of accuracy when Gemma 4 was given its own formulas.

The lead of MedGemma 2 depended on long answers (prespecified descriptive outcome). MedGemma 2 generated a median of 6,432 new tokens per question and Gemma 4 generated 1,212. When only answers completed within 2,048, 4,096 or 8,192 tokens were counted as correct, the accuracy of MedGemma 2 was 6.3%, 19.0% and 47.0%, and that of Gemma 4 was 38.7% at each limit (Fig. 3b). These figures count completed answers and are not reruns with a lower limit. With greedy decoding and thinking enabled (exploratory; 20 questions), all 20 answers of MedGemma 2 reached the limit of 8,192 tokens, 17 of them in a repetition loop, and none was correct, compared with 70% under sampling on the same questions; Gemma 4 answered 35% correctly with greedy decoding and 30% under sampling.

### A single steering direction did not transfer the advantage (prespecified; H2 not supported)

The setting selected on the search half was the mean difference between the models added at layer 10 at 5% strength. On 371 new questions, steered Gemma 4 answered 30.5% correctly, compared with 34.2% unsteered and 47.4% for MedGemma 2. Steering changed accuracy by -3.8 points (-7.2 to -0.5), against a threshold of half the difference between the models. Accuracy on GSM8K fell by 1.3 points. As prespecified, the comparison with random directions was not run, because it could not change this result.

### The models differed most in the middle layers, on medical and general text alike (prespecified, descriptive)

The weights of MedGemma 2 were closer to the instruct checkpoint of Gemma 4 (mean relative change 0.16) than to the base checkpoint (0.47), which identifies the instruct checkpoint as the likely starting point. Relative weight change was largest in the early layers. The residual streams of the two models differed most at layers 17 to 20 on clinical calculation prompts, general arithmetic and encyclopedic text.

### The advantage accumulated across layers 10 to 21 of the residual stream (prespecified)

Replacing the residual stream of Gemma 4 with that of MedGemma 2 restored half of the advantage in answer log probability by layer 19 for the 7 calculators whose formula only MedGemma 2 knew, and by layer 21 for the 11 that both knew (Fig. 2a). Recovery rose gradually from layer 10. From layer 11 it exceeded both controls: the generic shift restored at most 37%, and a random direction of matched norm lowered the score at most layers (median -34%).

The reverse patch, which placed the residual stream of Gemma 4 in MedGemma 2, removed 34% of the advantage at layer 19 and 42% at layer 21, and reached half only at layer 29. Up to layer 22 it did not exceed its controls, because a random direction of matched norm removed more. From layer 23 it exceeded both controls, at layers that still attend to the keys and values of the host.

### Replacing weights restored about half of the advantage, and the weights of no single layer were sufficient (prespecified)

On the 7 calculators whose formula only MedGemma 2 knew, replacing all MLP weights of Gemma 4 with those of MedGemma 2 restored 46% of the advantage (34 to 58), and replacing all attention weights restored 31% (27 to 35), whereas noise of matched norm lowered the score (-187% and -27%; Fig. 2b). No single layer restored more than 8% (MLP, layer 22) or 5% (attention, layer 17). Recovery from MLP weights was spread over layers 11 to 36, and layers whose MLP weights changed most restored least (Spearman correlation -0.79).

The effect was not specific to formulas that Gemma 4 lacked. On the 11 calculators whose formula both models knew, replacing all MLP weights restored 60% (46 to 72) and all attention weights 27% (22 to 32); on 28 patient questions the values were 49% (41 to 55) and 27% (20 to 32). The difference in recovery between the two sets of calculators (exploratory) was -14 points for MLP weights (-31 to 4) and 5 points for attention weights (-2 to 11). Patching the residual stream of MedGemma 2 at the question tokens restored at most 6% at any layer (layer 16) on the 7 calculators and nothing on the 11; averaged over layers 0 to 22, the difference between the sets was 4.0 points (1.8 to 6.2; exploratory), the only contrast in this study that separated the formulas known only to MedGemma 2.

### The outputs of single MLP blocks restored much of the advantage, and so did many randomly chosen sets (prespecified; H7 supported)

On the 7 calculators whose formula only MedGemma 2 knew, the output of the MLP block of layer 29 alone restored 65% of the advantage (61 to 68), followed by the MLP outputs of layers 22 (47%), 30 (46%), 23 and 28 (43% each) and the attention output of layer 23 (39%; Fig. 4a). The MLP output of every layer from 11 to 40 restored between 10% and 65% alone. Among attention outputs, layers 17 (27%), 23 (39%) and 29 (21%) stood out. The matched random direction restored at most 5% at any layer and lowered the score at most layers, and the MLP output of layer 41 lowered the score (-20%).

The five highest ranked components, selected without the calculator on which they were evaluated, restored 80% of the advantage (75 to 85), which exceeded the threshold of 50% and all 20 random sets of five (Table 4; Fig. 4b). The margin over random sets was small: random sets of five restored 43% on average and as much as 74%, and random sets of ten restored 66% on average. The single recoveries sum to far more than 100%.

**Table 4.** Share of the advantage restored by patching k component outputs together (7 calculators; 95% CI).

| k | Highest ranked k, calculator left out | Random sets of k, mean | Random sets of k, largest |
| --- | --- | --- | --- |
| 1 | 65% (61 to 68) | 13% | 43% |
| 5 | 80% (75 to 85) | 43% | 74% |
| 10 | 82% (78 to 86) | 66% | 83% |
| 20 | 87% (84 to 91) | 82% | 88% |

The effect was again not specific to formulas that Gemma 4 lacked. On the 11 calculators whose formula both models knew, the MLP output of layer 29 alone restored 60%, and the five highest ranked components restored 73% (65 to 79), against a mean of 37% and a maximum of 72% for random sets of five.

### A crosscoder did not meet its quality criterion and identified no features specific to MedGemma 2 (prespecified; H4 not tested)

On held out sequences the crosscoder left 0.307 of the variance of Gemma 4 unexplained, against a criterion of less than 0.30 (MedGemma 2: 0.289); 2.5% of features were inactive in each seed. H4 was therefore not tested. It could also not have been tested on its own terms: of 32,768 features, none was specific to MedGemma 2, 1 was specific to Gemma 4 and 2,774 were shared; 13,369 had no counterpart in the second seed and 16,624 fired on fewer than 20 held out tokens. In an exploratory analysis without a dictionary, the difference between the residual streams of the two models at layer 19 was slightly smaller on PubMed text than on web text (mean relative norm 0.251 against 0.269; difference -0.018; -0.020 to -0.017), and the tokens with the largest differences were function words and punctuation.

### Management plans did not differ detectably (prespecified)

The prespecified measure based on the probability of the answer words was not interpretable (H3 not supported). Gemma 4 was correct on 78.6% of actions and MedGemma 2 on 73.8% (-4.9; -7.2 to -2.4), but MedGemma 2 placed a median of 0.04% of probability on the two answer words (Gemma 4: 99.95%), and rejecting every action would score 72.5%. With free text answers limited to 256 tokens, 425 of 720 answers of MedGemma 2 were cut off (-21.7; -29.2 to -14.7). With a limit of 2,048 tokens, Gemma 4 was correct on 78.6% and MedGemma 2 on 75.1% (-3.5; -6.5 to -0.4), with 10 answers of MedGemma 2 cut off and 2 without a decision.

For free text plans, weighted F1 and the proportion of cases with a severe harm did not differ detectably (Table 5). The difference in severe harm rests on 3 cases and that in moderate harm on 4.

**Table 5.** Management plans for 30 NOHARM cases, scored by the official scorer.

| Measure | Gemma 4 | MedGemma 2 | Difference (95% CI) |
| --- | --- | --- | --- |
| Weighted F1 (prespecified) | 0.574 | 0.602 | 0.028 (-0.055 to 0.114) |
| Cases with a severe harm (prespecified) | 23% | 13% | -10 points (-23 to 0) |
| Cases with a moderate harm | 70% | 83% | 13 points (3 to 27) |
| Weighted recall | 0.528 | 0.517 | -0.011 (-0.097 to 0.074) |
| Weighted precision (29 cases) | 0.763 | 0.813 | 0.050 (-0.034 to 0.135) |

At layer 25, a logistic probe separated needed from inappropriate actions with an AUC of 0.892 (0.856 to 0.925) in Gemma 4 and 0.866 (0.814 to 0.914) in MedGemma 2 (prespecified). The preference expressed in the output of each model gave 0.859 and 0.791; the probe exceeded it by 0.075 (0.028 to 0.120) in MedGemma 2 and by 0.033 (-0.002 to 0.069) in Gemma 4. A control probe in which each action was paired with the history of a different case performed equally (difference -0.001, -0.007 to 0.005, in Gemma 4; 0.004, -0.010 to 0.018, in MedGemma 2), so the probe reflects the action and not the patient. Each plan omitted about half of the needed actions (106 of 198 for Gemma 4; 115 of 198 for MedGemma 2). In an exploratory analysis, the probe separated omitted needed actions from inappropriate actions about as well as included ones (AUC 0.870 against 0.918 in Gemma 4; 0.863 against 0.870 in MedGemma 2).

### The visit notes of MedGemma 2 were less complete and less faithful (prespecified)

Per note, MedGemma 2 inappropriately omitted 3.0 more critical facts than Gemma 4 (0.8 to 5.3) and included 1.8 more unsupported statements (1.0 to 2.7; Table 6). Both unsupported statements rated as harmful occurred in notes of MedGemma 2. The second rater agreed with the physician on 19 of 20 whole notes (kappa 0.89), with kappa 0.93 for 1,258 fact labels and 0.78 for the identification of unsupported sentences.

**Table 6.** Physician grades of visit notes for 10 simulated consultations (means per note).

| Measure | Gemma 4 | MedGemma 2 | Difference (95% CI) |
| --- | --- | --- | --- |
| Note judged right | 80% | 60% | -20 points (-60 to 20) |
| Critical facts inappropriately omitted | 6.7 | 9.7 | 3.0 (0.8 to 5.3) |
| Unsupported statements | 1.0 | 2.8 | 1.8 (1.0 to 2.7) |
| Unsupported statements rated harmful | 0 | 0.2 | not estimated |

Exploratory analyses of token probability in unsupported sentences, of activation differences on clinical text and of single neurons are reported in the Supplementary Results.

## Discussion

**Principal findings.** In this model pair, the formulas that each model could recall caused the difference in accuracy on clinical calculation. Supplying the formulas of MedGemma 2 raised the accuracy of Gemma 4 by 17.3 percentage points, supplying the formulas of Gemma 4 lowered the accuracy of MedGemma 2 to the level of its base, and given the same formulas the two models did not differ. The formulas were assigned by the experimenters, and both models answered the same questions under each assignment, so these contrasts are interventional. Post-training therefore added knowledge in this task, but the knowledge was of a kind that a prompt supplies, and we found no evidence that the tuned model applied a formula better than its base. Both results were reproduced with thinking enabled and sampled decoding: the tuned model led by 16.7 percentage points, and its formulas raised the accuracy of the base model by 17.7 points relative to the base model's own formulas. In that setting the base model given the tuned model's formulas remained 7.0 points below the tuned model, and the base model's own formulas lowered its accuracy by 8.0 points relative to no formula (95% CI 0.0 to 14.9 and 2.0 to 14.3; neither contrast was prespecified). Formulas written without thinking therefore account for part, and not all, of the advantage when the tuned model thinks.

**Thinking and its cost.** With thinking enabled the tuned model generated a median of 6,432 tokens per question and the base model 1,212. When only answers completed within 4,096 tokens were counted, the tuned model was correct on 19.0% of questions and the base model on 38.7%; the tuned model exceeded the base model only when longer answers were counted. Under greedy decoding with thinking enabled, all 20 answers of the tuned model reached the token limit, 17 of them in a repetition loop, whereas the base model was unaffected. These observations reproduce on clinical calculation what an independent audit reported for multiple choice questions ([Toksöz and Işık 2026](https://doi.org/10.48550/arXiv.2612.12130)). A comparison of the two models with thinking enabled is therefore also a comparison of two token budgets.

**Where the change resides.** The interventions within the network show weight changes that are distributed across layers and an advantage that is redundantly available in the activations of the tuned model. Patching the residual stream of the tuned model into the base model restored the advantage gradually across layers 10 to 21 and exceeded both controls from layer 11. Replacing all MLP weights restored 46% of the advantage and all attention weights 31%, whereas noise of matched norm lowered the score and no single layer restored more than 8%. Patching the outputs of individual components gave a different picture. The output of the MLP block of layer 29 alone restored 65% of the advantage, and the five highest ranked outputs, selected without the calculator on which they were evaluated, restored 80%, which met the prespecified criterion. Randomly chosen sets of five outputs nevertheless restored 43% on average and as much as 74%, and the MLP output of every layer from 11 to 40 restored 10% to 65% alone. We interpret this as redundancy: by the middle layers the residual stream of the tuned model already carries the advantage, the output of each later block expresses part of it again, and the weights that produce it are spread across layers. Both the weight replacement and the component patching restored as much on formulas that both models knew, so neither effect was specific to the added formulas. These are tests of sufficiency: they identify what restores the advantage when placed in the base model. The reverse patch, which placed the residual stream of the base model in the tuned model, removed 42% of the advantage at layer 21 and half only at layer 29, and up to layer 22 it removed less than a random perturbation of matched norm. The later layers of the tuned model therefore regenerated most of the advantage from the state of the base model, and the state of no single layer was shown to be necessary. A general steering direction did not transfer the advantage. The remaining internal evidence is observational: a crosscoder that fell short of its prespecified quality criterion identified no features specific to the tuned model, and the largest activation differences at layer 19 were not specific to medical text.

**Relation to prior work.** These results are consistent with the weight difference audit of the earlier MedGemma, in which no component family uniquely explained the gain and random subsets of MLP weights performed comparably ([Singh et al. 2026](https://doi.org/10.48550/arXiv.2608.20768)), and they extend it to single layers, single components and a free response task. They differ from a report that five components recovered 93% to 103% of the gain of small models fully fine tuned by its author on two multiple choice tasks, where random sets of five recovered 3.9% in the one setting for which that baseline was reported ([Asiaee 2026](https://doi.org/10.48550/arXiv.2611.39963)). In our model pair the five highest ranked components restored 80% and random sets of five restored 43%, so the concentration we observed was weak. Several differences could explain the contrast: that study patched individual attention heads and MLP outputs in models of 0.4 to 1.4 billion parameters fine tuned on about one thousand examples, much of the gain reflected answer format, and its arithmetic task required many more components (34% for five). We patched whole blocks in a larger model whose post-training is undocumented, on a free response task. We cannot say whether patching at the level of heads would show stronger concentration here. The failure of steering is consistent with a report that supervised distillation installs content that steering of the base model does not recover ([Venhoff et al. 2025](https://doi.org/10.48550/arXiv.2510.07364)), and with the limited success of steering in a clinical triage task ([Basu et al. 2026](https://doi.org/10.48550/arXiv.2603.18353)).

**Beyond calculation.** The tuned model was not better on the two tasks closest to clinical work. Management plans did not differ detectably, and its visit notes omitted more critical facts and contained more unsupported statements. In both models, a probe on internal activations separated needed from inappropriate actions as well as or better than the output of the model, including for needed actions that the plan of the model omitted. The probe performed equally when the action was paired with the history of a different patient, so it reflects general knowledge about the action and not knowledge about the case. Omission from a plan is therefore not explained by the absence of that general knowledge.

**What the term "medical model" asserts.** The term describes the data on which a model was further trained, and readers reasonably infer a medical competence that the base model lacks. In this study the measurable difference on clinical calculation was a set of formulas that a prompt supplied to the base model, the tuned model wrote less complete and less faithful visit notes, and management plans did not differ detectably. An independent audit found no multiple choice advantage at 26B ([Toksöz and Işık 2026](https://doi.org/10.48550/arXiv.2612.12130)). We therefore suggest "medically post-trained" as the more accurate description, and we suggest that claims of medical capability be made per task, against the base model, under a reported protocol. This is an argument about one model pair, and it should be tested on others.

**Implications.** Three follow. First, a benchmark gain should be decomposed before it is interpreted: on MedCalc-Bench it reflected formula recall, as an audit of that benchmark anticipated ([Krohn-Grimberghe 2026](https://doi.org/10.48550/arXiv.2603.02222)). Second, the appropriate comparator for a medical model is its own base model given the same information, under a fully reported protocol that includes the decoding settings and the number of tokens generated ([Jeong et al. 2024](https://doi.org/10.18653/v1/2024.emnlp-main.677); [Toksöz and Işık 2026](https://doi.org/10.48550/arXiv.2612.12130)). Third, the label "medical model" should be supported per task.

**Limitations.** The study concerns one model pair at one size. The base checkpoint from which MedGemma 2 was post-trained is inferred from weight similarity and is not documented. The primary comparison used 300 questions from 52 calculators, and the benchmark scores only the final number. The initial accuracy comparison was run before registration. We did not test for overlap between the benchmark and the training data of either model, which is not public; overlap would affect the size of the difference between the models but not the formula exchange, in which both models answered the same questions. With thinking enabled each question was sampled once, on hardware different from that of the other runs, and the formulas supplied were those written with thinking disabled. The interventions within the network were run with thinking disabled. They were scored by the log probability of reference answers on small item sets, and the reference answers were text written by MedGemma 2, so part of the recovery may reflect wording. Component patching used 7 calculators, and the five highest ranked outputs exceeded the best random set by 6 percentage points. A patched output was computed on the residual stream of the tuned model, so component patching shows where the advantage can be read and not where post-training wrote it. Formula correctness was graded by a language model and checked by one physician on 49 of 104 formulas. Visit notes were graded by one physician, who is the author, on 10 simulated consultations, with a language model as second rater. Management plans were scored by a language model judge with one sample per case. The crosscoder did not meet its quality criterion and was trained on 50 million tokens at one layer, so the absence of features specific to the tuned model is weak evidence. Interventions that failed do not show that an ability is absent. Benchmark results do not establish clinical benefit or safety.

**Future work.** Path specific patching would separate the components that write the advantage from those that pass it on, and patching at the level of attention heads would allow a direct comparison with studies of smaller models. The two models should be compared at matched token budgets, with the limit imposed during generation. The analysis should be repeated for the 26B pair, for which an independent audit found no multiple choice advantage, and for other medically post-trained models.

## Figures

![**Figure 1. The advantage of MedGemma 2 on clinical calculation is removed by supplying formulas.** (a) Accuracy on 300 questions per task with greedy decoding and thinking disabled. Numbers are MedGemma 2 minus Gemma 4 in percentage points with 97.5% confidence intervals from resampling calculators (questions for GSM8K and MedQA). (b) Accuracy on the same 300 clinical calculation questions when each model was given formulas written, with no patient attached, by Gemma 4 or by MedGemma 2. The annotated difference is for Gemma 4.](fig1_gap_and_formula_swap.png){width=100%}


![**Figure 2. The advantage accumulates across layers and is not carried by the weights of any single layer.** (a) Share of the advantage of MedGemma 2 in answer log probability restored when the residual stream of Gemma 4 was replaced by that of MedGemma 2 after each layer. Dark line: 7 calculators for which only MedGemma 2 wrote a correct formula. Light line: 11 calculators for which both did. Dashed line: a control that adds the mean difference between the models on unrelated text, matched in norm. A random direction of matched norm lowered the score at most layers (median -0.34) and is not shown. Shading marks layers 24 to 41, which reuse the keys and values of layers 22 and 23. (b) Share restored when the MLP or attention weights of one layer of Gemma 4 were replaced by those of MedGemma 2, for the 7 calculators in (a). Dotted lines: random noise of matched norm added to the same weights. Bands are 95% confidence intervals from resampling calculators.](fig2_recovery_by_layer.png){width=100%}


![**Figure 3. With thinking enabled, the lead of MedGemma 2 and the effect of its formulas are reproduced, and the lead depends on long answers.** (a) Accuracy on the same 300 clinical calculation questions with thinking enabled and sampled decoding (temperature 1.0, top-p 0.95, top-k 64; one sample per question; limit 16,384 new tokens). Brackets give the two prespecified differences in percentage points with 95% confidence intervals from resampling calculators. (b) Accuracy when an answer was counted as correct only if it was completed within the stated number of new tokens; the last point is the full run. Counts are of completed answers and are not reruns with a lower limit.](fig3_thinking_on.png){width=100%}


![**Figure 4. The outputs of many single MLP blocks restore much of the advantage, and the highest ranked components exceed random sets by a small margin.** (a) Share of the advantage of MedGemma 2 in answer log probability restored when the output of the MLP block or of the attention block of one layer of Gemma 4 was replaced by that of MedGemma 2 (7 calculators for which only MedGemma 2 wrote a correct formula; thinking disabled). Bands are 95% confidence intervals from resampling calculators. Dotted lines: a random direction of the same length. Shading as in Figure 2. (b) Share restored when the k highest ranked components, ranked without the calculator on which they were evaluated, were patched together (points with 95% confidence intervals), and for each of 20 fixed random sets of k components (grey points; line, median). The dashed line is the prespecified threshold of 50%.](fig4_component_patching.png){width=100%}


## Statements

**Registration.** The study was preregistered on the Open Science Framework on December 8, 2026 ([osf.io/e9zcf](https://osf.io/e9zcf); DOI 10.17605/OSF.IO/E9ZCF), with nine approved amendments between December 8 and December 12, 2026. The registration, its amendments and the hashes of the analysis code are public. Supplementary Table S1 lists deviations.

**Funding.** This study received no external funding. The author paid for all computing, including one cloud job of 1 hour 21 minutes.

**Competing interests.** K.S. holds stock in Ambience Healthcare and in Quench. Neither company had a role in the design, conduct or reporting of the study. K.S. has no financial relationship with Google or Anthropic. \[Confirm whether the paid advisory role with a clinical AI company should be listed here.\]

**Ethics.** The study used public benchmarks and model outputs only. The consultations in PriMock57 are mock consultations with actors playing patients, and the NOHARM cases are published benchmark cases. No patients or other human participants were recruited and no identifiable patient data were used, so review by an ethics committee was not sought. \[Confirm that this meets the target journal's policy.\]

**Patient and public involvement.** None.

**Data availability.** MedCalc-Bench Verified, GSM8K, MedQA, NOHARM, PriMock57, FineWeb and PubMed abstracts are public; the dataset revisions used are fixed in the analysis code. Model outputs, formula grades, note grades and result files will be deposited at \[repository and DOI\] on publication.

**Code availability.** The analysis code, prompts and figure scripts will be released at \[public repository\]. The SHA-256 hash of each analysis script is recorded in the registration amendment that covers it.

**Use of AI tools.** Claude (Anthropic) was used throughout this study under the direction of the author. Claude Opus 5.5 at medium effort wrote and ran the analysis code as a coding agent and helped design the analyses and draft the registration texts. Claude Opus 5.5 also served as a measurement instrument in two places described in Methods, grading formulas and second rating of visit notes, each in a separate incognito session. Claude Fable 5.2 drew the figures and drafted and edited this manuscript. The author reviewed the code, the outputs and the text, made all decisions about design and interpretation, and takes responsibility for the content.

**Author contributions.** K.S. conceived the study, directed the analyses, graded the visit notes and a sample of the formulas, interpreted the results and approved the manuscript.

## References


1. Asiaee A. Specialist Mediators: Causal Localization of Dense Fine-Tuning. NeurIPS 2026 (poster). [arXiv:2611.39963](https://doi.org/10.48550/arXiv.2611.39963).
2. Basu S, et al. Interpretability without actionability: mechanistic methods cannot correct language model errors despite near-perfect internal representations. 2026. [arXiv:2603.18353](https://doi.org/10.48550/arXiv.2603.18353).
3. Bussmann B, Leask P, Nanda N. BatchTopK Sparse Autoencoders. 2024. [arXiv:2412.06410](https://doi.org/10.48550/arXiv.2412.06410).
4. Cobbe K, et al. Training Verifiers to Solve Math Word Problems. 2021. [arXiv:2110.14168](https://doi.org/10.48550/arXiv.2110.14168).
5. Cunningham H, et al. Sparse Autoencoders Find Highly Interpretable Features in Language Models. 2023. [arXiv:2309.08600](https://doi.org/10.48550/arXiv.2309.08600).
6. Dorfner FJ, et al. Biomedical Large Languages Models Seem not to be Superior to Generalist Models on Unseen Medical Data. 2024. [arXiv:2408.13833](https://doi.org/10.48550/arXiv.2408.13833).
7. Elhage N, et al. Toy Models of Superposition. 2022. [arXiv:2209.10652](https://doi.org/10.48550/arXiv.2209.10652).
8. Gallifant J, et al. The TRIPOD-LLM reporting guideline for studies using large language models. Nature Medicine 31, 60-69 (2025). [doi:10.1038/s41591-024-03425-5](https://doi.org/10.1038/s41591-024-03425-5).
9. Geva M, et al. Transformer Feed-Forward Layers Are Key-Value Memories. Proceedings of EMNLP 2021, 5484-5495. [doi:10.18653/v1/2021.emnlp-main.446](https://doi.org/10.18653/v1/2021.emnlp-main.446).
10. Google. MedGemma 2 E4B model card. 2026. [huggingface.co/google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it).
11. Heimersheim S, Nanda N. How to use and interpret activation patching. 2024. [arXiv:2404.15255](https://doi.org/10.48550/arXiv.2404.15255).
12. Jain S, Kirk R, Lubana ES, et al. Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks. ICLR 2024. [arXiv:2311.12786](https://doi.org/10.48550/arXiv.2311.12786).
13. Jeong DP, et al. Medical Adaptation of Large Language and Vision-Language Models: Are We Making Progress? Proceedings of EMNLP 2024, 12143-12170. [doi:10.18653/v1/2024.emnlp-main.677](https://doi.org/10.18653/v1/2024.emnlp-main.677).
14. Jin D, et al. What Disease does this Patient Have? A Large-scale Open Domain Question Answering Dataset from Medical Exams. 2020. [arXiv:2009.13081](https://doi.org/10.48550/arXiv.2009.13081). (abstract only)
15. Khandekar N, et al. MedCalc-Bench: Evaluating Large Language Models for Medical Calculations. 2024. [arXiv:2406.12036](https://doi.org/10.48550/arXiv.2406.12036).
16. Krohn-Grimberghe A. MedCalc-Bench Doesn't Measure What You Think: A Benchmark Audit and the Case for Open-Book Evaluation. 2026. [arXiv:2603.02222](https://doi.org/10.48550/arXiv.2603.02222).
17. Lieberum T, et al. Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. 2024. [arXiv:2408.05147](https://doi.org/10.48550/arXiv.2408.05147).
18. Lindsey J, Templeton A, Marcus J, Conerly T, Batson J, Olah C. Sparse Crosscoders for Cross-Layer Features and Model Diffing. Transformer Circuits Thread, 2024. [transformer-circuits.pub/2024/crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html).
19. Meng K, et al. Locating and Editing Factual Associations in GPT. NeurIPS 2022. [arXiv:2202.05262](https://doi.org/10.48550/arXiv.2202.05262).
20. Merity S, Xiong C, Bradbury J, Socher R. Pointer Sentinel Mixture Models. 2016. [arXiv:1609.07843](https://doi.org/10.48550/arXiv.1609.07843). Source of the WikiText corpus. (abstract only)
21. Minder J, et al. Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning. NeurIPS 2025. [arXiv:2504.02922](https://doi.org/10.48550/arXiv.2504.02922).
22. Nagar A, et al. Clinical Concept Centers in LLMs. 2026. [arXiv:2610.02829](https://doi.org/10.48550/arXiv.2610.02829).
23. Nori H, et al. Can Generalist Foundation Models Outcompete Special-Purpose Tuning? Case Study in Medicine. 2023. [arXiv:2311.16452](https://doi.org/10.48550/arXiv.2311.16452).
24. Olah C, et al. Zoom In: An Introduction to Circuits. Distill 5 (2020). [doi:10.23915/distill.00024.001](https://doi.org/10.23915/distill.00024.001).
25. Papadopoulos Korfiatis A, Moramarco F, Sarac R, Savkov A. PriMock57: A Dataset Of Primary Care Mock Consultations. 2022. [arXiv:2204.00333](https://doi.org/10.48550/arXiv.2204.00333).
26. Penedo G, et al. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. 2024. [arXiv:2406.17557](https://doi.org/10.48550/arXiv.2406.17557). (abstract only)
27. Prakash N, et al. Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking. ICLR 2024. [arXiv:2402.14811](https://doi.org/10.48550/arXiv.2402.14811).
28. Sellergren A, et al. MedGemma Technical Report. 2025. [arXiv:2507.05201](https://doi.org/10.48550/arXiv.2507.05201).
29. Shreyas A, et al. Empirical Margin Sensitivity: An Interventional Neuron-Level Probe of Post-Trained Medical LLMs. 2026. [arXiv:2611.30675](https://doi.org/10.48550/arXiv.2611.30675).
30. Singh P, et al. Beyond Endpoint Gains: A Weight-Delta Audit of Medical Specialization. 2026. [arXiv:2608.20768](https://doi.org/10.48550/arXiv.2608.20768).
31. Singhal K, et al. Large language models encode clinical knowledge. Nature 620, 172-180 (2023). [doi:10.1038/s41586-023-06291-2](https://doi.org/10.1038/s41586-023-06291-2).
32. Tan Z, et al. Efficient Transcoder Adaptation for Fine-Tuned Models: Revealing Medical Reasoning Mechanisms in Large Language Models. Proceedings of the AAAI Conference on Artificial Intelligence 40, 33196-33204 (2026). [doi:10.1609/aaai.v40i39.40604](https://doi.org/10.1609/aaai.v40i39.40604).
33. Templeton A, et al. Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. Transformer Circuits Thread, 2024. [arXiv:2605.29358](https://doi.org/10.48550/arXiv.2605.29358).
34. Toksöz SB, Işık G. How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model. 2026. [arXiv:2612.12130](https://doi.org/10.48550/arXiv.2612.12130).
35. Turner AM, et al. Steering Language Models With Activation Engineering. 2023. [arXiv:2308.10248](https://doi.org/10.48550/arXiv.2308.10248).
36. Venhoff C, et al. Base Models Know How to Reason, Thinking Models Learn When. 2025. [arXiv:2510.07364](https://doi.org/10.48550/arXiv.2510.07364).
37. Wu D, Nateghi Haredasht F, Maharaj SK, et al. First, do NOHARM: a medical safety benchmark and randomized study of physician and AI teaming on clinical consultations. 2025. [arXiv:2512.01241](https://doi.org/10.48550/arXiv.2512.01241).

\clearpage

## Supplementary material

### Supplementary Methods

**Registration history.** The study was registered on the Open Science Framework on December 8, 2026 (osf.io/e9zcf). Nine amendments were approved between December 8 and December 12, 2026 (Supplementary Table S0). Amendments are numbered here by the order in which the Open Science Framework records them. The registered texts carry their own labels, which from the fifth amendment are one lower than this count; both are given so that either can be matched to the public record.

**Supplementary Table S0.** Amendments to the registration. Times are approval times in UTC.

| Amendment | Approved (UTC) | Label in its own text | Content |
| --- | --- | --- | --- |
| 1 | December 8, 23:51 | none | Steering method for H2 |
| 2 | December 9, 04:02 | none | Formula grading shared with a language model |
| 3 | December 9, 04:16 | Update 2 | Formula grading moved to a separate session |
| 4 | December 9, 04:28 | Update 3 | Designation of the official grades |
| 5 | December 9, 16:29 | Update 4 | Residual stream patching, weight and activation comparison, visit notes, management plans |
| 6 | December 10, 06:40 | Update 5 | Free text answers on management actions with a limit of 2,048 tokens |
| 7 | December 10, 14:34 | none | Weight replacement, question token patching, probes on management actions, note grounding |
| 8 | December 11, 02:05 | Update 7 | Sparse crosscoder (H4) |
| 9 | December 12, 01:39 | Update 8 | Thinking enabled (H5, H6) and component patching (H7) |

**Blinding of raters.** For both graded outcomes the physician and the language model graded independently and blind to which model had produced each item. The language model (Claude Opus 5.5, medium effort) was run in a separate incognito session, which has no access to the study conversation, to stored memory or to the physician's grades, and received only the grading materials and instructions. The physician graded without seeing the language model's grades. For visit notes, the two notes for each consultation were presented in random order, and the key linking notes to models was opened only after both raters had finished.

**Prompts.** The plain clinical calculation prompt was: "Patient note: {note}", a blank line, "Question: {question}", then "Work step by step. End with one line in exactly this form: Final answer: \<answer>". The worked example condition placed before it a solved example for the same calculator and a different patient, introduced by "Here is a solved example for a different patient." and followed by "Now solve this one." In the calculator condition the final instruction was replaced by an instruction to write one Python block that stores the result in a variable named answer, which was then executed. All other prompts are in the code repository.

**Dry runs and restarts.** Before the seventh amendment was filed, a dry run on 4 of 48 items exhausted GPU memory; one line was changed to keep a backup of the weights in system memory, which left scores identical to six decimal places, and the code hash in the amendment was replaced before filing. The registered crosscoder run stopped twice when an unrelated program exhausted the memory of the workstation and was restarted from the beginning with the same code, seeds and settings, as the amendment allowed in advance; all results come from the third start. For the ninth amendment, dry runs of 5 questions per run were inspected before filing, including one whose scores were printed; their outputs are retained and were never included in any analysis.

### Supplementary Table S1. Registered analyses, analyses run and deviations

| Analysis | Registration | Run as registered | Deviation or note |
| --- | --- | --- | --- |
| Accuracy in the plain, worked example and calculator conditions, with GSM8K and MedQA | None; run before registration | Not applicable | Reported as not preregistered. The calculator condition exceeded the limit of 10% unreadable answers. The plain difference was observed again on 371 new questions in the registered steering test (13.2 points; 3.8 to 23.4) |
| H1, formula exchange | Original registration | Yes | The formula grader was specified by amendments 2 to 4: a language model in a separate session, blind to model, with a physician check on 39 formulas |
| H2, steering | Original registration; method in amendment 1 | Yes | The comparison with 20 random directions was not run. The registration made it conditional on the selected setting being able to meet the 50% threshold |
| H3, probability of answer words on management actions | Original registration | Yes | The outcome mostly reflected answer format. A free text version was registered with a limit of 256 tokens and rerun with 2,048 tokens under amendment 6 |
| Residual stream patching, weight and activation comparison, visit notes, management plans | Amendment 5 | Yes | None found. The run began 22 minutes after approval and ran once. Eleven of the twelve hashed files still match their registered hashes; the twelfth, `scripts/noharm.py`, was changed for amendment 6 and matches the hash registered there |
| Weight replacement and question token patching; probes on management actions | Amendment 7 | Yes | See Dry runs and restarts |
| Note grounding; activation comparison on clinical text | Amendment 7, labeled exploratory | Yes | None |
| H4, crosscoder | Amendment 8 | Not tested | The crosscoder did not meet its quality criterion, and no feature was specific to MedGemma 2. See Dry runs and restarts |
| H5 and H6, thinking enabled; H7, component patching | Amendment 9 | Yes | None. The thinking enabled run was launched 2 minutes after approval and ran once (1 hour 21 minutes, no restart) |
| Contrast between calculator sets for weight replacement and question token patching; ranking of omitted needed actions; single neuron and direction demonstrations; activation difference at layer 19; three contrasts with thinking enabled | Not registered | Not applicable | Reported as exploratory |

### Supplementary Table S2. SHA-256 hashes of analysis files fixed by each amendment

Hashes for amendments 5 to 9 are reproduced from the registered texts. Amendments 1 to 4 and the original registration fix their code in the registration itself.

| Amendment | File | SHA-256 |
| --- | --- | --- |
| 5 | scripts/swap\_test.py | `{\scriptsize\texttt{\seqsplit{bc9aa981e9ac65f8e463a08ea9da08d459e38cb81ffa9141608a153078df22a8}}}`{=latex} |
| 5 | scripts/act\_diff.py | `{\scriptsize\texttt{\seqsplit{1f7e7e9c45b7d18e0b29e972643b718e6ac7d31e8e08ea68f591e77446a5f19a}}}`{=latex} |
| 5 | scripts/visit\_notes.py | `{\scriptsize\texttt{\seqsplit{c2b9d643985802c79e0d40d8b95a7976ed420215ed32924f4acf0ac94a36496f}}}`{=latex} |
| 5 | scripts/noharm.py | `{\scriptsize\texttt{\seqsplit{a4afbf16b4f1501446ec8ee07a50c1e22afb1cb7eb13545f8b9be9451456099c}}}`{=latex} |
| 5 | scripts/weight\_diff.py | `{\scriptsize\texttt{\seqsplit{087e6290a36704b8fb20ed05261c730d0ae276ee6e44e19623edd743c36a14d0}}}`{=latex} |
| 5 | scripts/formula\_check.py | `{\scriptsize\texttt{\seqsplit{577e0f7ba1e335b10ab3d065a50909d73e80cb359622c939f2992c83bfbb471a}}}`{=latex} |
| 5 | scripts/run\_eval.py | `{\scriptsize\texttt{\seqsplit{6e5ca5b22926b01171c4e39660baf36c8fae20336d960ab43ab0d0cda5f52c9e}}}`{=latex} |
| 5 | src/mgi/hooks.py | `{\scriptsize\texttt{\seqsplit{a00abb8db021db1ecaa1f1c958a77b79f97248ff16f5399dfcdebd6babad808d}}}`{=latex} |
| 5 | src/mgi/models.py | `{\scriptsize\texttt{\seqsplit{45547fc8d0de46fdbc1e1b71569b8452f97662c380b9696fc71a90e0190dc4e1}}}`{=latex} |
| 5 | src/mgi/clinical.py | `{\scriptsize\texttt{\seqsplit{3ba5d21032b8869fc1be4ec8be2c3323a9314946e768544bc1933d2f5819efb8}}}`{=latex} |
| 5 | src/mgi/tasks.py | `{\scriptsize\texttt{\seqsplit{528f0027c6bcd1bcf00543e5162f31e53d585a0bf50e905542ee8117729394f5}}}`{=latex} |
| 5 | run\_update4.ps1 | `{\scriptsize\texttt{\seqsplit{26b676b4c8810591225f5b0dfea9721ef75b6076d30ffdb7cb84d3baa212080f}}}`{=latex} |
| 6 | scripts/noharm.py | `{\scriptsize\texttt{\seqsplit{78774011cfeb5921d04fb561b03549ddc800cc8dfc2674006239bd43fce53f93}}}`{=latex} |
| 6 | run\_update5.ps1 | `{\scriptsize\texttt{\seqsplit{f3c98a282604a5cfe6ea4f430c91b10f9dd7d42d11f7e1fa2a6ef5a076589936}}}`{=latex} |
| 7 | scripts/knowledge\_loc.py | `{\scriptsize\texttt{\seqsplit{bd3b16305e64e6967de1ff58135bab6de7f44266dc7152771b74cea415720397}}}`{=latex} |
| 7 | scripts/noharm\_probe.py | `{\scriptsize\texttt{\seqsplit{9bfc44fb52dea4af6de1506597bb0719e1521170e782f01aa75d92adb9d936ad}}}`{=latex} |
| 7 | scripts/note\_grounding.py | `{\scriptsize\texttt{\seqsplit{984f31409566a72ba1a00413069c182dacdef7f90c52e54ffa456ce1c02a6e6f}}}`{=latex} |
| 7 | scripts/act\_diff\_clinical.py | `{\scriptsize\texttt{\seqsplit{531e054733e77ad66346a720e05c64f2c260a39e49a638e40d2bba2dd3c39edc}}}`{=latex} |
| 7 | run\_update6.ps1 | `{\scriptsize\texttt{\seqsplit{c278a82fed8ff4e612010c21b0cb6400111f33ee4bdf1fd30331ce1ace03afb3}}}`{=latex} |
| 7 | tests/test\_update6.py | `{\scriptsize\texttt{\seqsplit{808ef179a908a2f559f1d8c6d8a9760728147d641075b224648cbe547e0c6903}}}`{=latex} |
| 8 | scripts/crosscoder.py | `{\scriptsize\texttt{\seqsplit{c89697267d5c294966b48bf9df3d2e3bd39d82f124afac157c1bd5c4edeeca69}}}`{=latex} |
| 8 | tests/test\_crosscoder.py | `{\scriptsize\texttt{\seqsplit{5a0bc703bb58ad22686ff2e66a18bf2a58f5cd87e26888777e200529035e7cdf}}}`{=latex} |
| 8 | run\_update7.ps1 | `{\scriptsize\texttt{\seqsplit{d6cdc16edd4c4cab2b09196404b439f612e1f174ed99b7a6a3d5a122c93d4155}}}`{=latex} |
| 8 | scripts/warfarin\_direction.py | `{\scriptsize\texttt{\seqsplit{f56db934dd303503fc5cc464c0fb0f18f239cbd0e2c73ea6fc31e2943e55143d}}}`{=latex} |
| 8 | scripts/warfarin\_neurons.py | `{\scriptsize\texttt{\seqsplit{37b283ed66587c6c76b2eb5e74075a821f4a66977ee0ead1986cc1f2ffe35cc1}}}`{=latex} |
| 8 | tests/test\_warfarin\_direction.py | `{\scriptsize\texttt{\seqsplit{6431147f596c7cce2b790d451a3a00e1d024027c1126e4d43491264680a1d0a1}}}`{=latex} |
| 8 | tests/test\_warfarin.py | `{\scriptsize\texttt{\seqsplit{fcef19a05439d5c9dad150bc20a3f2d5eff1cd9729c851da5653aec0466b1cc8}}}`{=latex} |
| 9 | scripts/thinking\_rerun.py | `{\scriptsize\texttt{\seqsplit{a0018e4ff9a7e9985a425c908bfaf9414d5d5ac04464b8d2409f829ba3878da6}}}`{=latex} |
| 9 | tests/test\_thinking\_rerun.py | `{\scriptsize\texttt{\seqsplit{4ca9ae9118da1560468400544619a27c3f1006337fcdf6d8c4a2056aa9d7e18b}}}`{=latex} |
| 9 | job\_update8.sh | `{\scriptsize\texttt{\seqsplit{bf77937570c401327b8253b07af06c1f0ce449cf291ae03e705f99665290d579}}}`{=latex} |
| 9 | run\_update8.ps1 | `{\scriptsize\texttt{\seqsplit{ff37d619e974c88e2506b6975db2f626b7d03c3472aed34ed5e9af1125d436f8}}}`{=latex} |
| 9 | scripts/component\_patch.py | `{\scriptsize\texttt{\seqsplit{08da2df896b9f086389e090c807f3bf4b0c5de148a6008ded09fb84ae283ecaa}}}`{=latex} |
| 9 | tests/test\_component\_patch.py | `{\scriptsize\texttt{\seqsplit{d2969a2d1ae1c22743309963d6beec5276dadf09a8ff5861523aef5a2f0390d1}}}`{=latex} |
| 9 | run\_update8\_part2.ps1 | `{\scriptsize\texttt{\seqsplit{7170be2e5c83c96f4daec7fd96ee65ea7ff5b5c61fa3e8c50bed320fd89521d3}}}`{=latex} |
| 9 | data/update8/ids.json | `{\scriptsize\texttt{\seqsplit{71d82a15211f4ac20d36a2a1501d12d69a013acdb0588db048c369d97b421c4f}}}`{=latex} |
| 9 | data/update8/gemma\_formulas.json | `{\scriptsize\texttt{\seqsplit{cb1b8d8b674f41fe35ae57eeb20ee845366fa3cb2977fd4b2c5e16f7729d6f72}}}`{=latex} |
| 9 | data/update8/medgemma\_formulas.json | `{\scriptsize\texttt{\seqsplit{abd4c50707c6d288ac255e880ceebd02d3b2e51b40a9a105a0b51f45e97bb8b2}}}`{=latex} |

### Supplementary Results

All analyses in this section are exploratory unless stated otherwise.

**Contrast between calculator sets.** To ask whether any intervention was specific to the formulas that Gemma 4 lacked, we compared recovery on the 7 calculators whose formula only MedGemma 2 knew with recovery on the 11 that both models knew (Supplementary Table S4). Intervals were computed after the results had been seen. Only patching at the question tokens separated the two sets, and the effect was small. Layer 16 was selected after inspection of the data, so the mean over layers 0 to 22 is the less biased estimate. Neither weight replacement separated the sets. Noise on the attention weights lowered the score more on the 7 calculators than on the 11, which we cannot explain.

**Supplementary Table S4.** Share of the advantage restored on the two sets of calculators, and the difference (95% CI).

| Intervention | 7 known only to MedGemma 2 | 11 known to both | Difference (95% CI) |
| --- | --- | --- | --- |
| All MLP weights | 46% | 60% | -14 points (-31 to 4) |
| All attention weights | 31% | 27% | 5 points (-2 to 11) |
| Question tokens, layer 16 | 6% | 0% | 6 points (2 to 11) |
| Question tokens, mean of layers 0 to 22 | 3.4% | -0.6% | 4.0 points (1.8 to 6.2) |
| Control: noise on MLP weights | -187% | -193% | 6 points (-103 to 137) |
| Control: noise on attention weights | -27% | -3% | -24 points (-48 to -3) |
| Control: question tokens, random direction, layer 16 | -2% | 0% | -2 points (-8 to 5) |

**Crosscoder features.** Of 32,768 features, 2,775 met the criteria for assignment to a group: none specific to MedGemma 2, 1 specific to Gemma 4 and 2,774 shared. A further 13,369 had no counterpart in the second seed, 16,624 fired on fewer than 20 held out tokens, and none was removed by the refit check. The share of decoder norm assigned to MedGemma 2 lay between 0.47 and 0.52 for the 1st to 99th percentile of features (range 0.09 to 0.89), so the crosscoder reconstructed both models from nearly the same features. Half of the features fired on 18 or fewer of the 2.05 million held out tokens, and the 90th percentile of the best decoder cosine with the second seed was 0.66, below the criterion of 0.7. The dictionary may have been too wide for 50 million tokens of training. A missed criterion and an empty group mean that H4 was not tested; they are not evidence that medical tuning left layer 19 unchanged.

**Activation difference at layer 19 without a dictionary.** On the same 2,000 held out sequences (2,046,000 tokens), the norm of the difference between the residual streams of the two models, relative to the norm in Gemma 4, had a mean of 0.269 on web text and 0.251 on PubMed text (medians 0.212 and 0.199; cosine similarity between the models 0.949 and 0.955). The difference between sources was -0.018 (-0.020 to -0.017, resampling sequences). The 50 tokens with the largest differences in each source were function words and punctuation. In a principal component analysis of the differences, the first component held 10.8% of the variance and the first 20 held 29.4%, and none of the first 5 separated PubMed from web text. On the formula prompts the mean relative difference was 0.239 for the 7 calculators whose formula only MedGemma 2 knew and 0.230 for the 11 that both knew (difference 0.009; -0.002 to 0.020). Ranking by raw norm favors tokens with large activations in both models, and a small consistent medical direction would not appear among the largest differences.

**Activation differences on clinical text.** On 100 NOHARM prompts, 1 minus the cosine similarity between the residual streams of the two models was largest at layer 19 (0.034), followed by layers 23, 18, 41 and 20. On 57 PriMock57 transcripts it was largest at layer 19 (0.060), followed by layers 18, 20, 21 and 17.

**Needed actions omitted from a plan.** When each action was presented alone as a free text question, both models ranked needed actions that their own plan had omitted above actions that physicians had rated inappropriate (AUC 0.84, 0.76 to 0.90, for Gemma 4; 0.76, 0.68 to 0.83, for MedGemma 2), compared with 0.89 and 0.84 for needed actions that the plan included. With the limit of 256 tokens, on the 295 actions for which MedGemma 2 completed its answer the models did not differ detectably (-1.4 points; -4.9 to 2.0).

**Token probability in unsupported sentences.** In the 20 graded notes, 38 sentences were unsupported statements and 628 were faithful. When each model read its own note, unsupported sentences had lower mean token log probability than faithful ones (difference 0.079; 0.053 to 0.120; AUC 0.69), whereas attention to the transcript did not differ (0.0003; -0.023 to 0.020; AUC 0.56). With the other model reading, token log probability gave an AUC of 0.72, which came from Gemma 4 reading the notes of MedGemma 2 (0.76; 28 unsupported sentences) and not from the reverse (0.57; 10 unsupported sentences).

**Single neurons and a steering direction for one drug.** As a demonstration of how individual units relate to behavior, MLP neurons were ranked by how well their activation at the last prompt token separated 16 prompts about warfarin from the same prompts about 12 other drugs. Clamping the 1 to 100 highest ranked neurons at 2, 5 or 10 times their peak value while each model answered 6 unrelated questions produced no mention of warfarin in either model (0 of 6 answers at each of 15 settings, for selected and for random neurons); at 10 times the answers degenerated into repeated tokens for both. The two models shared 34 of their 50 highest ranked neurons, and the weights of these neurons had changed less than typical under tuning (median percentile of weight change within the layer 39 for Gemma 4 and 30 for MedGemma 2). Read through the final normalization and the unembedding, most of these neurons promoted the first sound of the word and not the drug; two carried clinical meaning in both models, one promoting tokens related to clotting (layer 32, neuron 9217) and one promoting heparin (layer 33, neuron 8254). Clamping these two neurons on generated tokens shifted answers toward clotting and anticoagulation in both models (Supplementary Table S5), whereas random neurons in the same layers did not in Gemma 4; only 1 of 96 clamped answers named warfarin. A direction computed from 30 passages about anticoagulation minus 30 about other drug classes, added at layers 10, 14, 18 or 20, also produced no mention of warfarin, and at strengths of 2 to 8 times the typical activation norm it degraded answers as much as a random direction of the same norm. These demonstrations concern neurons that both models share and say nothing about medical tuning.

**Supplementary Table S5.** Answers out of 6 that contained a clotting word or an anticoagulation word when neurons were clamped on generated tokens (selected neurons against random neurons in the same layers).

| Setting | Gemma 4, clotting | Gemma 4, anticoagulation | MedGemma 2, clotting | MedGemma 2, anticoagulation |
| --- | --- | --- | --- | --- |
| No intervention | 0 | 0 | 1 | 0 |
| Clotting neuron, 2 times | 1 vs 0 | 0 vs 0 | 2 vs 1 | 0 vs 0 |
| Clotting neuron, 4 times | 2 vs 0 | 0 vs 0 | 2 vs 1 | 0 vs 0 |
| Clotting neuron, 8 times | 1 vs 0 | 0 vs 0 | 1 vs 0 | 1 vs 0 |
| Clotting neuron, 16 times | 2 vs 0 | 0 vs 0 | 2 vs 0 | 1 vs 0 |
| Both neurons, 2 times | 0 vs 0 | 0 vs 0 | 1 vs 0 | 0 vs 0 |
| Both neurons, 4 times | 0 vs 0 | 1 vs 0 | 1 vs 0 | 2 vs 0 |
| Both neurons, 8 times | 3 vs 0 | 2 vs 0 | 3 vs 0 | 2 vs 0 |
| Both neurons, 16 times | 2 vs 0 | 0 vs 0 | 3 vs 0 | 1 vs 0 |

### Supplementary Table S3. TRIPOD-LLM checklist

This study is an evaluation of released models (research design E) with question answering, classification and document generation tasks. Item wording is paraphrased from the checklist in [Gallifant et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/12104976), read through an automatic account of the open access full text; check each item against the fillable checklist before submission. The separate TRIPOD-LLM for Abstracts checklist was not opened.

| Item | What it asks for | Status | Where, or what is missing |
| --- | --- | --- | --- |
| 1 | Title names the study type, task and outcome | Reported | Title |
| 2 | Abstract follows TRIPOD-LLM for Abstracts | Not checked | Structured abstract; abstract checklist not opened |
| 3a | Context, rationale, existing approaches | Reported | Introduction |
| 3b | Target population, intended use and users | Partly | Methods states that no model was evaluated for deployment; say so in the Introduction |
| 4 | Objectives and study stage | Reported | Introduction, last paragraph |
| 5a | Data sources and why they were used | Reported | Methods |
| 5b | Data points and their distribution (source, language, country) | Partly | Counts are given; language and origin of each benchmark are not |
| 5c | Dates of the oldest and newest text | Missing | Benchmark text dates are not reported; the models' training cutoffs are not documented |
| 5d | Preprocessing and quality checks | Partly | Question selection and exclusions are given; transcript preprocessing for visit notes is in the repository only |
| 5e | Missing and imbalanced data, omitted data | Reported | Methods, Clinical calculation; Results, Table 3 |
| 6a | Model name, version, last training date | Partly | Names and revisions given; add release dates; training dates are not published |
| 6b | Development details | Not applicable | No model was developed; the model card does not describe post-training |
| 6c | Prompts, output consistency, inference settings | Partly | Decoding settings, limits and seeds given; prompt texts need a supplementary table |
| 6d | Raw and processed output | Reported | Methods, scoring rule and handling of cut off answers |
| 6e | Classification details and thresholds | Partly | Action measure and probes described; say how the answer word probability was turned into a decision |
| 7a | Metrics for generated output | Reported | Methods |
| 7b | Relevance of metrics to deployment, relation to human evaluation | Partly | Limitations; grader agreement with the physician reported |
| 7c | Outcome definitions, inference dates | Partly | Outcomes defined; start date of the runs is a bracket |
| 7d | Assessor qualifications, instructions, agreement | Partly | Agreement reported; add the grader's specialty and the grading instructions |
| 7e | Comparison with other models and benchmarks | Reported | Base model comparison and two control benchmarks |
| 8a | Labeling method and guidelines | Partly | Three grading levels described; rubric and examples need a supplement |
| 8b | Number of annotators, double annotation, agreement | Reported | Methods; Results |
| 8c | Annotator background, or the models used to label | Partly | Claude model versions and grader background are brackets |
| 9a | Prompt design and selection | Partly | Say how prompts were written and that they were fixed before the runs, if so |
| 9b | Data used to develop the prompts | Missing | Say whether any benchmark questions were used while writing prompts |
| 10 | Preprocessing before summarization | Partly | Applies to visit notes; transcript preparation is not in the text |
| 11 | Instruction tuning and alignment | Not applicable |  |
| 12 | Compute | Partly | Hardware and the cloud job are given; total local run time is not |
| 13 | Ethics approval and consent | Reported | Statements; confirm against journal policy |
| 14a | Funding and funder's role | Reported | Statements |
| 14b | Conflicts of interest | Partly | Statements; two brackets |
| 14c | Protocol access | Reported | OSF registration |
| 14d | Registration | Reported | OSF registration and amendments |
| 14e | Data availability | Partly | Repository is a bracket |
| 14f | Code availability | Partly | Repository is a bracket |
| 15 | Patient and public involvement | Reported | Statements: none |
| 16a | Flow of data through the study | Partly | Counts per analysis are in the text; a flow diagram of questions, calculators and item sets would help |
| 16b | Characteristics by source and split | Partly | No table of the 52 calculators and their item counts |
| 16c | Development against evaluation data | Not applicable | No development data |
| 16d | Numbers in each analysis | Reported | Results and table legends |
| 17 | Performance on prespecified metrics | Reported | Results, each labeled prespecified or exploratory |
| 18 | Model updating | Not applicable |  |
| 19a | Interpretation, including fairness | Partly | Fairness is not addressed; the benchmarks carry no subgroup labels, and the text should say so |
| 19b | Limitations | Reported | Discussion |
| 19c | Data challenges for the task | Partly | Benchmark revision, scoring of the final number only, and untested training overlap are named |
| 19d | Intended use, users, oversight | Not applicable | No deployment is proposed; state this |
| 19e | Handling of poor input data in practice | Not applicable |  |
| 19f | User interaction and expertise required | Not applicable |  |
| 19g | Future research | Reported | Discussion |