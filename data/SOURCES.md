# Where this data comes from
All three sets are CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite them in anything published.

- **NOHARM**, 30 open cases with 10 variations each, and specialist rubrics. Copyright (c) 2026 ARISE Network, github.com/ARISENetwork/mast. Wu et al., arXiv 2512.01241.
- **PriMock57**, 57 mock primary care visits. github.com/babylonhealth/primock57. Papadopoulos Korfiatis et al., ACL 2022, arXiv 2204.00333. Clinician checklists exist for 20 visits (we use clinician 1).
- **ACI-Bench**, the 120 test visits. github.com/wyim/aci-bench. Yim et al., Scientific Data 2023. Some speaker labels are swapped in the original.

Changes made: kept only the fields we use, merged PriMock57 speakers by time and removed markup, flattened the checklists, and shuffled the visit order with a fixed seed.
