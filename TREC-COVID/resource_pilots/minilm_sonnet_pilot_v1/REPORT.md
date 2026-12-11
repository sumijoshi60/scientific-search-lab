# Five-query MiniLM + Sonnet pilot

Five reused exploratory topics only. Sonnet/MiniLM and Ettin/BM25 freshly timed; Haiku/Nemotron timings historical. Complete elapsed requests include free token count/retry/fallback, exclude preparation/browser. Same Haiku/Sonnet paper inputs, model-specific no-upfront-thinking adapters; Nemotron uses different intermediate reranker. Cost from recorded token usage and official pricing, not provider invoice.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |
|---|---:|---:|---:|---:|---:|
| MiniLM | 0.6580 | 0.0798 | 0.8500 | 2.363 | $0.000000 |
| MiniLM + Haiku | 0.7479 | 0.0798 | 1.0000 | 4.762 | $0.005686 |
| MiniLM + Sonnet | 0.7373 | 0.0798 | 1.0000 | 5.182 | $0.113714 |
| Ettin-68M / BM25 | 0.6915 | 0.0798 | 0.7500 | 5.924 | $0.000000 |
| Ettin fusion + Nemotron | 0.7720 | 0.0798 | 1.0000 | 6.715 | $0.000000 |

Sonnet: 5 generations, 0 corrective retries, 0 fallbacks; 55107 input/350 output tokens. Estimated total $0.113714, application cap $0.65.

Mean Sonnet stage 2.814s, including free token counter 0.429s. MiniLM preparation 13.406s and control preparation 19.880s excluded.

Haiku and Sonnet receive identical prompts,20 paper texts, order, opaque IDs, schema and output limit. Sonnet uses its documented between_tools mode to turn off up-front thinking; no tools are enabled. Haiku uses thinking disabled. No temperatures, model seeds, per-query tuning, prompt changes or cherry-picked reruns.

All versions retain the same100-paper candidate pool, so Recall@100 stays fixed. Only MiniLM top20 can be reordered by Sonnet/Haiku. Supplied graded judgments score nDCG; positive grades>=1 score Recall/MRR. Unjudged gets zero evaluation credit without establishing scientific irrelevance.

Local methods have zero API charge, excluding hardware/electricity. Nemotron cost is reported zero on its saved free route. Claude prices are token-based estimates; Console billing is authoritative.

Official pricing: https://platform.claude.com/docs/en/about-claude/pricing — Sonnet5.5 input $2/M, output $10/M; Haiku5.5 input $0.10/M, output $0.50/M for these short prompts. No caching used.

Model setting: https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5 — between_tools is the no-upfront-thinking adapter for Sonnet5.5. Its standard effort default remains high.

These five reused queries cannot establish a full50 winner. Existing results, models, indexes, Streamlit and defaults remain unchanged. No full50 Sonnet study was run.

## Sonnet vs MiniLM

nDCG difference +0.0793; wins/ties/losses 3/0/2.

## Sonnet vs MiniLM + Haiku

nDCG difference -0.0106; wins/ties/losses 2/0/3.

## Sonnet vs Ettin-68M / BM25

nDCG difference +0.0458; wins/ties/losses 2/0/3.

## Sonnet vs Ettin fusion + Nemotron

nDCG difference -0.0347; wins/ties/losses 0/0/5.

## Query 1: what is the origin of COVID-19

- MiniLM: nDCG@10 0.6572
- MiniLM + Haiku: nDCG@10 0.6795
- MiniLM + Sonnet: nDCG@10 0.6526
- Ettin-68M / BM25: nDCG@10 0.4607
- Ettin fusion + Nemotron: nDCG@10 0.6637

- Origin of Novel Coronavirus (COVID-19): A Computational Biology Study using Artificial Intelligence (4dtk1kyh), judgment 2, ranks {'MiniLM': 1, 'MiniLM + Haiku': 1, 'MiniLM + Sonnet': 1, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 3}
- [What is the origin of SARS-CoV-2?] (dv9m19yk), judgment 1, ranks {'MiniLM': 11, 'MiniLM + Haiku': 8, 'MiniLM + Sonnet': 2, 'Ettin-68M / BM25': 3, 'Ettin fusion + Nemotron': 1}
- The Human Coronavirus Disease COVID-19: Its Origin, Characteristics, and Insights into Potential Drugs and Its Mechanisms (utsr0zv7), judgment 1, ranks {'MiniLM': 4, 'MiniLM + Haiku': 4, 'MiniLM + Sonnet': 3, 'Ettin-68M / BM25': 7, 'Ettin fusion + Nemotron': 4}
- Origin, Potential Therapeutic Targets and Treatment for Coronavirus Disease (COVID-19) (1c47w4q5), judgment 1, ranks {'MiniLM': 12, 'MiniLM + Haiku': 3, 'MiniLM + Sonnet': 4, 'Ettin-68M / BM25': 8, 'Ettin fusion + Nemotron': 5}
- COVID-19 infection: Origin, transmission, and characteristics of human coronaviruses (1mjaycee), judgment 2, ranks {'MiniLM': 3, 'MiniLM + Haiku': 2, 'MiniLM + Sonnet': 5, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 6}
- Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19) (3ll2tlzr), judgment 1, ranks {'MiniLM': 9, 'MiniLM + Haiku': 5, 'MiniLM + Sonnet': 9, 'Ettin-68M / BM25': 5, 'Ettin fusion + Nemotron': 7}

## Query 12: what are best practices in hospitals and at home in maintaining quarantine?

- MiniLM: nDCG@10 0.2068
- MiniLM + Haiku: nDCG@10 0.4739
- MiniLM + Sonnet: nDCG@10 0.4771
- Ettin-68M / BM25: nDCG@10 0.3443
- Ettin fusion + Nemotron: nDCG@10 0.5452

- Addressing the Gaps in Preparation for Quarantine (hdbbgee2), judgment 2, ranks {'MiniLM': 8, 'MiniLM + Haiku': 3, 'MiniLM + Sonnet': 1, 'Ettin-68M / BM25': 8, 'Ettin fusion + Nemotron': 3}
- The psychological impact of quarantine and how to reduce it: rapid review of the evidence (nyan7jnt), judgment 1, ranks {'MiniLM': 12, 'MiniLM + Haiku': 6, 'MiniLM + Sonnet': 2, 'Ettin-68M / BM25': 11, 'Ettin fusion + Nemotron': 1}
- Monitoring and Management of Home-Quarantined Patients With COVID-19 Using a WeChat-Based Telemedicine System: Retrospective Cohort Study (k6qbxrg6), judgment 1, ranks {'MiniLM': 5, 'MiniLM + Haiku': 5, 'MiniLM + Sonnet': 3, 'Ettin-68M / BM25': 39, 'Ettin fusion + Nemotron': 39}
- Achieving Safe, Effective, and Compassionate Quarantine or Isolation of Older Adults With Dementia in Nursing Homes (iphuh7wp), judgment 1, ranks {'MiniLM': 15, 'MiniLM + Haiku': 1, 'MiniLM + Sonnet': 4, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 5}
- Achieving Safe, Effective and Compassionate Quarantine or Isolation of Older Adults with Dementia in Nursing Homes. (q03884i9), judgment 2, ranks {'MiniLM': 16, 'MiniLM + Haiku': 2, 'MiniLM + Sonnet': 5, 'Ettin-68M / BM25': 12, 'Ettin fusion + Nemotron': 6}
- 2018 AAHA Infection Control, Prevention, and Biosecurity Guidelines. (8z3l5k4l), judgment 0, ranks {'MiniLM': 6, 'MiniLM + Haiku': 4, 'MiniLM + Sonnet': 7, 'Ettin-68M / BM25': 13, 'Ettin fusion + Nemotron': 14}

## Query 25: which biomarkers predict the severe clinical course of 2019-nCOV infection?

- MiniLM: nDCG@10 0.8303
- MiniLM + Haiku: nDCG@10 0.9633
- MiniLM + Sonnet: nDCG@10 0.9682
- Ettin-68M / BM25: nDCG@10 1.0000
- Ettin fusion + Nemotron: nDCG@10 1.0000

- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (9k8r18x7), judgment 2, ranks {'MiniLM': 1, 'MiniLM + Haiku': 1, 'MiniLM + Sonnet': 1, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 3}
- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (t996fbad), judgment 2, ranks {'MiniLM': 2, 'MiniLM + Haiku': 2, 'MiniLM + Sonnet': 2, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 4}
- Neutrophil-to-Lymphocyte Ratio Predicts Severe Illness Patients with 2019 Novel Coronavirus in the Early Stage (pd70i3d8), judgment 2, ranks {'MiniLM': 3, 'MiniLM + Haiku': 3, 'MiniLM + Sonnet': 3, 'Ettin-68M / BM25': 3, 'Ettin fusion + Nemotron': 1}
- Using IL-2R/lymphocytes for predicting the clinical progression of patients with COVID-19 (wesk2dhi), judgment 2, ranks {'MiniLM': 4, 'MiniLM + Haiku': 4, 'MiniLM + Sonnet': 4, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 6}
- Using IL‐2R/lymphocytes for predicting the clinical progression of patients with COVID‐19 (7dy95eta), judgment 2, ranks {'MiniLM': 5, 'MiniLM + Haiku': 5, 'MiniLM + Sonnet': 5, 'Ettin-68M / BM25': 19, 'Ettin fusion + Nemotron': 7}

## Query 38: What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases?

- MiniLM: nDCG@10 1.0000
- MiniLM + Haiku: nDCG@10 1.0000
- MiniLM + Sonnet: nDCG@10 0.9682
- Ettin-68M / BM25: nDCG@10 1.0000
- Ettin fusion + Nemotron: nDCG@10 1.0000

- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (iaatjew2), judgment 2, ranks {'MiniLM': 5, 'MiniLM + Haiku': 5, 'MiniLM + Sonnet': 1, 'Ettin-68M / BM25': 8, 'Ettin fusion + Nemotron': 7}
- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (fqlv35vo), judgment 2, ranks {'MiniLM': 7, 'MiniLM + Haiku': 6, 'MiniLM + Sonnet': 2, 'Ettin-68M / BM25': 4, 'Ettin fusion + Nemotron': 6}
- COVID-19: a collision of complement, coagulation and inflammatory pathways (oj0zthe9), judgment 2, ranks {'MiniLM': 8, 'MiniLM + Haiku': 3, 'MiniLM + Sonnet': 3, 'Ettin-68M / BM25': 7, 'Ettin fusion + Nemotron': 8}
- COVID‐19: a collision of complement, coagulation and inflammatory pathways (gkjb1y83), judgment 2, ranks {'MiniLM': 12, 'MiniLM + Haiku': 4, 'MiniLM + Sonnet': 4, 'Ettin-68M / BM25': 14, 'Ettin fusion + Nemotron': 9}
- A Dynamic Immune Response Shapes COVID-19 Progression (xm0n9iu4), judgment 2, ranks {'MiniLM': 3, 'MiniLM + Haiku': 1, 'MiniLM + Sonnet': 5, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 2}
- A dynamic immune response shapes COVID-19 progression (uxehz43v), judgment 2, ranks {'MiniLM': 4, 'MiniLM + Haiku': 2, 'MiniLM + Sonnet': 6, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 3}

## Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

- MiniLM: nDCG@10 0.5956
- MiniLM + Haiku: nDCG@10 0.6227
- MiniLM + Sonnet: nDCG@10 0.6205
- Ettin-68M / BM25: nDCG@10 0.6525
- Ettin fusion + Nemotron: nDCG@10 0.6510

- SARS-CoV-2 mRNA Vaccine Development Enabled by Prototype Pathogen Preparedness (1v0f2dtx), judgment 2, ranks {'MiniLM': 2, 'MiniLM + Haiku': 1, 'MiniLM + Sonnet': 1, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 1}
- An Evidence Based Perspective on mRNA-SARS-CoV-2 Vaccine Development (xbze5s3c), judgment 2, ranks {'MiniLM': 1, 'MiniLM + Haiku': 2, 'MiniLM + Sonnet': 2, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 2}
- Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3), judgment 2, ranks {'MiniLM': 3, 'MiniLM + Haiku': 4, 'MiniLM + Sonnet': 3, 'Ettin-68M / BM25': 4, 'Ettin fusion + Nemotron': 4}
- A single dose SARS-CoV-2 simulating particle vaccine induces potent neutralizing activities (ptvsie6m), judgment 1, ranks {'MiniLM': 4, 'MiniLM + Haiku': 3, 'MiniLM + Sonnet': 4, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 3}
- Epitope-based chimeric peptide vaccine design against S, M and E proteins of SARS-CoV-2 etiologic agent of global pandemic COVID-19: an in silico approach (0yqyclxk), judgment 0, ranks {'MiniLM': 10, 'MiniLM + Haiku': 9, 'MiniLM + Sonnet': 5, 'Ettin-68M / BM25': 86, 'Ettin fusion + Nemotron': 86}
- A SARS-CoV-2 Vaccination Strategy Focused on Population-Scale Immunity (qq22z25y), judgment 1, ranks {'MiniLM': 5, 'MiniLM + Haiku': 5, 'MiniLM + Sonnet': 6, 'Ettin-68M / BM25': 3, 'Ettin fusion + Nemotron': 5}
