# Hybrid + MiniLM + Haiku20: five-query pilot

Same five reused exploratory topics. Same MiniLM and Haiku20 settings, different retrieval pools. New hybrid cascade timings fresh; complete BM25/MiniLM/Haiku comparator historical, not a measured same-session speedup. Include token counter/retry/fallback; exclude loading,warmup,browser. Cost estimates, Console billing authoritative.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |
|---|---:|---:|---:|---:|---:|
| Hybrid + MiniLM + Haiku20 | 0.6127 | 0.0637 | 1.0000 | 6.333 | $0.005148 |
| BM25 + MiniLM + Haiku20 | 0.7479 | 0.0798 | 1.0000 | 4.762 | $0.005686 |
| Hybrid + MiniLM | 0.5164 | 0.0637 | 0.8400 | 4.181 | $0.000000 |
| Hybrid + Haiku100 | 0.6015 | 0.0637 | 1.0000 | 6.888 | $0.034477 |
| Hybrid + TinyBERT100 | 0.5890 | 0.0637 | 1.0000 | 1.231 | $0.000000 |
| Ettin fusion + Nemotron20 | 0.7720 | 0.0798 | 1.0000 | 6.715 | $0.000000 |

5 new Haiku generations; 0 corrective retries, 0 fallbacks. Estimated total $0.0051477, cap $0.10. Loading/warmup excluded; token-count/retry/fallback included.

Original PostgreSQL-built BM25 top1000 + semantic top1000 -> equal RRF top100 -> existing pinned MiniLM(MPS,float32,batch16,512-token pair cap) -> unchanged Haiku prompt/schema/settings on MiniLM top20. No additional rank fusion. Ranks21–100 stay in MiniLM order.

This reuses QualitySearch current_hybrid_minilm, preserving original hybrid/TinyBERT candidate identities. Before paid calls, saved original hybrid and hybrid/MiniLM IDs/order/scores are checked, and newer BM25/MiniLM is freshly checked against its saved rankings. Clear hybrid query-result caches while retaining loaded models.

The comparator MiniLM+Haiku uses the newer multifield BM25 candidate pool. Retrieval changes both recall and the20 papers seen by Haiku; MiniLM/Haiku model settings do not change. Different top100 pools can have different Recall@100. Only rank order changes within each fixed pool.

Supplied graded qrels for nDCG; grades>=1 for Recall/MRR; unjudged gets zero credit without establishing scientific irrelevance. Existing library and independent arithmetic agree. All fallback queries remain in averages.

All comparison quality scores use the same five queries, never full50 averages. Historical baseline timing is labeled; do not infer a controlled same-session speedup. No full50 run, Streamlit change, default change or promotion.

Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input and $0.50/M output on these short prompts. No caching. Provider invoice authoritative. Local hardware costs excluded.

## New cascade vs BM25 + MiniLM + Haiku20

nDCG delta -0.1351; wins/ties/losses 1/1/3.

## New cascade vs Hybrid + MiniLM

nDCG delta +0.0963; wins/ties/losses 3/1/1.

## New cascade vs Hybrid + Haiku100

nDCG delta +0.0112; wins/ties/losses 2/1/2.

## New cascade vs Hybrid + TinyBERT100

nDCG delta +0.0237; wins/ties/losses 4/0/1.

## New cascade vs Ettin fusion + Nemotron20

nDCG delta -0.1592; wins/ties/losses 1/1/3.

## Query 1: what is the origin of COVID-19

- Hybrid + MiniLM + Haiku20: nDCG@10 0.3529
- BM25 + MiniLM + Haiku20: nDCG@10 0.6795
- Hybrid + MiniLM: nDCG@10 0.2345
- Hybrid + Haiku100: nDCG@10 0.1651
- Hybrid + TinyBERT100: nDCG@10 0.3344
- Ettin fusion + Nemotron20: nDCG@10 0.6637

- Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19) (3ll2tlzr), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 1, 'BM25 + MiniLM + Haiku20': 5, 'Hybrid + MiniLM': 1, 'Hybrid + Haiku100': 77, 'Hybrid + TinyBERT100': 1, 'Ettin fusion + Nemotron20': 7}
- Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19). (e6h1qvdk), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 2, 'BM25 + MiniLM + Haiku20': 6, 'Hybrid + MiniLM': 2, 'Hybrid + Haiku100': 80, 'Hybrid + TinyBERT100': 2, 'Ettin fusion + Nemotron20': 8}
- [What is the origin of SARS-CoV-2?] (dv9m19yk), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 3, 'BM25 + MiniLM + Haiku20': 8, 'Hybrid + MiniLM': 3, 'Hybrid + Haiku100': 1, 'Hybrid + TinyBERT100': 10, 'Ettin fusion + Nemotron20': 1}
- SARS-CoV-2 variants: Relevance for symptom granularity, epidemiology, immunity (herd, vaccines), virus origin and containment? (mtngelbr), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 4, 'BM25 + MiniLM + Haiku20': 47, 'Hybrid + MiniLM': 20, 'Hybrid + Haiku100': 66, 'Hybrid + TinyBERT100': 86, 'Ettin fusion + Nemotron20': 25}
- Novel Coronavirus (nCoV): a Bitter Old Enemy in a New Avatar (1ij25a7u), judgment unjudged; ranks {'Hybrid + MiniLM + Haiku20': 5, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 19, 'Hybrid + Haiku100': 19, 'Hybrid + TinyBERT100': 17, 'Ettin fusion + Nemotron20': None}
- Origin of Novel Coronavirus (COVID-19): A Computational Biology Study using Artificial Intelligence (4dtk1kyh), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 1, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 3}
- COVID-19 infection: Origin, transmission, and characteristics of human coronaviruses (1mjaycee), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 2, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 6}
- Origin, Potential Therapeutic Targets and Treatment for Coronavirus Disease (COVID-19) (1c47w4q5), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 3, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 5}
- The Human Coronavirus Disease COVID-19: Its Origin, Characteristics, and Insights into Potential Drugs and Its Mechanisms (utsr0zv7), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 4, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 4}

## Query 12: what are best practices in hospitals and at home in maintaining quarantine?

- Hybrid + MiniLM + Haiku20: nDCG@10 0.3697
- BM25 + MiniLM + Haiku20: nDCG@10 0.4739
- Hybrid + MiniLM: nDCG@10 0.1120
- Hybrid + Haiku100: nDCG@10 0.5051
- Hybrid + TinyBERT100: nDCG@10 0.4959
- Ettin fusion + Nemotron20: nDCG@10 0.5452

- Achieving Safe, Effective, and Compassionate Quarantine or Isolation of Older Adults With Dementia in Nursing Homes (iphuh7wp), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 1, 'BM25 + MiniLM + Haiku20': 1, 'Hybrid + MiniLM': 19, 'Hybrid + Haiku100': 24, 'Hybrid + TinyBERT100': 2, 'Ettin fusion + Nemotron20': 5}
- Achieving Safe, Effective and Compassionate Quarantine or Isolation of Older Adults with Dementia in Nursing Homes. (q03884i9), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 2, 'BM25 + MiniLM + Haiku20': 2, 'Hybrid + MiniLM': 20, 'Hybrid + Haiku100': 23, 'Hybrid + TinyBERT100': 1, 'Ettin fusion + Nemotron20': 6}
- Redesigning Primary Care to Address the COVID-19 Pandemic in the Midst of the Pandemic. (d7jmakcj), judgment 0; ranks {'Hybrid + MiniLM + Haiku20': 3, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 10, 'Hybrid + Haiku100': 35, 'Hybrid + TinyBERT100': 40, 'Ettin fusion + Nemotron20': None}
- The psychological impact of quarantine and how to reduce it: rapid review of the evidence (nyan7jnt), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 4, 'BM25 + MiniLM + Haiku20': 6, 'Hybrid + MiniLM': 15, 'Hybrid + Haiku100': 1, 'Hybrid + TinyBERT100': 16, 'Ettin fusion + Nemotron20': 1}
- Ethics and public health emergencies: restrictions on liberty. (3rtx6fo3), judgment 0; ranks {'Hybrid + MiniLM + Haiku20': 5, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 16, 'Hybrid + Haiku100': 29, 'Hybrid + TinyBERT100': 13, 'Ettin fusion + Nemotron20': None}
- Addressing the Gaps in Preparation for Quarantine (hdbbgee2), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 3, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 3}
- 2018 AAHA Infection Control, Prevention, and Biosecurity Guidelines. (8z3l5k4l), judgment 0; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 4, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 14}
- Monitoring and Management of Home-Quarantined Patients With COVID-19 Using a WeChat-Based Telemedicine System: Retrospective Cohort Study (k6qbxrg6), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 5, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 39}

## Query 25: which biomarkers predict the severe clinical course of 2019-nCOV infection?

- Hybrid + MiniLM + Haiku20: nDCG@10 0.6290
- BM25 + MiniLM + Haiku20: nDCG@10 0.9633
- Hybrid + MiniLM: nDCG@10 0.6374
- Hybrid + Haiku100: nDCG@10 0.8885
- Hybrid + TinyBERT100: nDCG@10 0.5657
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- Neutrophil-to-Lymphocyte Ratio Predicts Severe Illness Patients with 2019 Novel Coronavirus in the Early Stage (pd70i3d8), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 1, 'BM25 + MiniLM + Haiku20': 3, 'Hybrid + MiniLM': 3, 'Hybrid + Haiku100': 3, 'Hybrid + TinyBERT100': 3, 'Ettin fusion + Nemotron20': 1}
- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (9k8r18x7), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 2, 'BM25 + MiniLM + Haiku20': 1, 'Hybrid + MiniLM': 1, 'Hybrid + Haiku100': 1, 'Hybrid + TinyBERT100': 1, 'Ettin fusion + Nemotron20': 3}
- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (t996fbad), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 3, 'BM25 + MiniLM + Haiku20': 2, 'Hybrid + MiniLM': 2, 'Hybrid + Haiku100': 2, 'Hybrid + TinyBERT100': 2, 'Ettin fusion + Nemotron20': 4}
- Clinical characteristics of 2019 novel coronavirus infection in China (tovfd9lw), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 4, 'BM25 + MiniLM + Haiku20': 7, 'Hybrid + MiniLM': 4, 'Hybrid + Haiku100': 16, 'Hybrid + TinyBERT100': 24, 'Ettin fusion + Nemotron20': 22}
- [Analysis of clinical features of 29 patients with 2019 novel coronavirus pneumonia] (wmlme0f4), judgment 0; ranks {'Hybrid + MiniLM + Haiku20': 5, 'BM25 + MiniLM + Haiku20': 25, 'Hybrid + MiniLM': 18, 'Hybrid + Haiku100': 11, 'Hybrid + TinyBERT100': 31, 'Ettin fusion + Nemotron20': 12}
- Using IL-2R/lymphocytes for predicting the clinical progression of patients with COVID-19 (wesk2dhi), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 4, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 6}
- Using IL‐2R/lymphocytes for predicting the clinical progression of patients with COVID‐19 (7dy95eta), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 5, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 7}

## Query 38: What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases?

- Hybrid + MiniLM + Haiku20: nDCG@10 1.0000
- BM25 + MiniLM + Haiku20: nDCG@10 1.0000
- Hybrid + MiniLM: nDCG@10 1.0000
- Hybrid + Haiku100: nDCG@10 1.0000
- Hybrid + TinyBERT100: nDCG@10 0.9243
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- Dysregulation of the immune system as a driver of the critical course of the novel coronavirus disease 2019 (5ad4rm3y), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 1, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 15, 'Hybrid + Haiku100': 89, 'Hybrid + TinyBERT100': 58, 'Ettin fusion + Nemotron20': None}
- Dysregulation of the immune system as a driver of the critical course of the novel coronavirus disease 2019. (1zq0aels), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 2, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 20, 'Hybrid + Haiku100': 88, 'Hybrid + TinyBERT100': 61, 'Ettin fusion + Nemotron20': None}
- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (iaatjew2), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 3, 'BM25 + MiniLM + Haiku20': 5, 'Hybrid + MiniLM': 5, 'Hybrid + Haiku100': 3, 'Hybrid + TinyBERT100': 14, 'Ettin fusion + Nemotron20': 7}
- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (fqlv35vo), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 4, 'BM25 + MiniLM + Haiku20': 6, 'Hybrid + MiniLM': 7, 'Hybrid + Haiku100': 4, 'Hybrid + TinyBERT100': 13, 'Ettin fusion + Nemotron20': 6}
- COVID-19: a collision of complement, coagulation and inflammatory pathways (oj0zthe9), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 5, 'BM25 + MiniLM + Haiku20': 3, 'Hybrid + MiniLM': 8, 'Hybrid + Haiku100': 5, 'Hybrid + TinyBERT100': 20, 'Ettin fusion + Nemotron20': 8}
- A Dynamic Immune Response Shapes COVID-19 Progression (xm0n9iu4), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 7, 'BM25 + MiniLM + Haiku20': 1, 'Hybrid + MiniLM': 3, 'Hybrid + Haiku100': 2, 'Hybrid + TinyBERT100': 4, 'Ettin fusion + Nemotron20': 2}
- A dynamic immune response shapes COVID-19 progression (uxehz43v), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 8, 'BM25 + MiniLM + Haiku20': 2, 'Hybrid + MiniLM': 4, 'Hybrid + Haiku100': 1, 'Hybrid + TinyBERT100': 6, 'Ettin fusion + Nemotron20': 3}
- COVID‐19: a collision of complement, coagulation and inflammatory pathways (gkjb1y83), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 6, 'BM25 + MiniLM + Haiku20': 4, 'Hybrid + MiniLM': 11, 'Hybrid + Haiku100': 6, 'Hybrid + TinyBERT100': 22, 'Ettin fusion + Nemotron20': 9}

## Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

- Hybrid + MiniLM + Haiku20: nDCG@10 0.7121
- BM25 + MiniLM + Haiku20: nDCG@10 0.6227
- Hybrid + MiniLM: nDCG@10 0.5982
- Hybrid + Haiku100: nDCG@10 0.4489
- Hybrid + TinyBERT100: nDCG@10 0.6247
- Ettin fusion + Nemotron20: nDCG@10 0.6510

- An Evidence Based Perspective on mRNA-SARS-CoV-2 Vaccine Development (xbze5s3c), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 1, 'BM25 + MiniLM + Haiku20': 2, 'Hybrid + MiniLM': 1, 'Hybrid + Haiku100': 1, 'Hybrid + TinyBERT100': 2, 'Ettin fusion + Nemotron20': 2}
- SARS-CoV-2 mRNA Vaccine Development Enabled by Prototype Pathogen Preparedness (1v0f2dtx), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 2, 'BM25 + MiniLM + Haiku20': 1, 'Hybrid + MiniLM': 2, 'Hybrid + Haiku100': 2, 'Hybrid + TinyBERT100': 1, 'Ettin fusion + Nemotron20': 1}
- Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 3, 'BM25 + MiniLM + Haiku20': 4, 'Hybrid + MiniLM': 3, 'Hybrid + Haiku100': 17, 'Hybrid + TinyBERT100': 4, 'Ettin fusion + Nemotron20': 4}
- A single dose SARS-CoV-2 simulating particle vaccine induces potent neutralizing activities (ptvsie6m), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': 4, 'BM25 + MiniLM + Haiku20': 3, 'Hybrid + MiniLM': 4, 'Hybrid + Haiku100': 15, 'Hybrid + TinyBERT100': 3, 'Ettin fusion + Nemotron20': 3}
- mRNA Vaccines: Possible Tools to Combat SARS-CoV-2 (6emy92i5), judgment 2; ranks {'Hybrid + MiniLM + Haiku20': 5, 'BM25 + MiniLM + Haiku20': None, 'Hybrid + MiniLM': 17, 'Hybrid + Haiku100': 29, 'Hybrid + TinyBERT100': 13, 'Ettin fusion + Nemotron20': None}
- A SARS-CoV-2 Vaccination Strategy Focused on Population-Scale Immunity (qq22z25y), judgment 1; ranks {'Hybrid + MiniLM + Haiku20': None, 'BM25 + MiniLM + Haiku20': 5, 'Hybrid + MiniLM': None, 'Hybrid + Haiku100': None, 'Hybrid + TinyBERT100': None, 'Ettin fusion + Nemotron20': 5}

## Practical findings

Against BM25+MiniLM+Haiku on the same five queries:1 win,1 tie,3 losses. Hybrid cascade nDCG0.6127 vs0.7479; mean complete request6.333s vs historical4.762s; API cost$0.0051477 vs$0.0056857. MRR@10 is1.0 for both. The new20-paper LLM stage returned valid permutations on all five first attempts.

Concrete retrieval limitation: on query1 (origin of COVID-19), highly relevant paper1mjaycee, “COVID-19 infection: Origin, transmission, and characteristics of human coronaviruses,” ranked2 in the BM25/MiniLM/Haiku pipeline but was absent from the original hybrid top100. Neither MiniLM nor Haiku can recover a paper absent from its candidate pool. Query nDCG0.3529 vs0.6795. Similar omissions occur for quarantine and biomarkers.

Hybrid did help the mRNA vaccine topic: nDCG0.7121 vs0.6227. Inflammatory response tied at1.0. These are per-query tradeoffs, not evidence that hybrid retrieval is inherently inferior. The original hybrid recipe uses the older lexical route; it is not a newly tuned hybrid built around the stronger multifield BM25.

Fresh local-only control: multifield BM25+MiniLM averaged2.401s, hybrid+MiniLM4.181s in this session. Haiku added2.145s on the new route, including0.471s free counting. These stage observations do not turn the historical complete baseline into a same-session measurement. No full50 or Streamlit promotion was performed.
