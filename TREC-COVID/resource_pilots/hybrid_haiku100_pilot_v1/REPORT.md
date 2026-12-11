# Direct hybrid + Haiku100 pilot

Five reused exploratory topics only. Fresh hybrid/TinyBERT/Haiku timings, historical MiniLM+Haiku/Nemotron timings. Haiku ranks all100 full title/abstracts, TinyBERT ranks same100 with512-token pair cap. Other cascades use different BM25 candidate pool and20-paper LLM stage. Includes token counter/retry/fallback, excludes loading/warmup/browser. API estimates from usage, not invoice.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.4855 | 0.0637 | 0.9000 | 0.341 | $0.000000 |
| Hybrid + TinyBERT100 | 0.5890 | 0.0637 | 1.0000 | 1.231 | $0.000000 |
| Hybrid + Haiku100 | 0.6015 | 0.0637 | 1.0000 | 6.888 | $0.034477 |
| MiniLM + Haiku20 | 0.7479 | 0.0798 | 1.0000 | 4.762 | $0.005686 |
| Ettin fusion + Nemotron20 | 0.7720 | 0.0798 | 1.0000 | 6.715 | $0.000000 |

8 paid calls, 3 corrective retries, 2 fallbacks. Haiku total estimated $0.0344766, cap $0.15. Mean Haiku stage 6.544s, including free counter 0.808s.

This directly replaces the reranker on the same100 hybrid papers. No MiniLM stage and no rank fusion after reranking. Hybrid uses existing BM25 top1000 + semantic top1000 -> original RRF top100. The earlier top20 LLM validator is preserved; this separate validator enforces a complete100-ID permutation.

Synthetic preparation is excluded and query-result caches are cleared before each timed route. Model/index resources remain loaded. Hybrid/TinyBERT saved reference IDs, ordering and scores are verified before paid reranking. Compare versions is unused.

Hybrid, hybrid+TinyBERT and hybrid+Haiku must have equal Recall@100, since only ordering changes. Later multifield BM25/MiniLM/Ettin pipelines have different candidate sets: do not assume their recall is identical to this hybrid pool.

Supplied graded nDCG, positive relevance>=1 for Recall/MRR; unjudged papers receive zero credit without establishing scientific irrelevance. Established library and independent arithmetic agree.

Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input, $0.50/M output, each prompt below100k. No caching. Console billing authoritative; local hardware not priced; Nemotron saved free route reported zero.

Five reused topics are a pilot, not a full50 or untouched final evaluation. Existing versions and Streamlit are preserved.

## Hybrid+Haiku vs Hybrid

nDCG delta +0.1160; wins/ties/losses 2/3/0.

## Hybrid+Haiku vs Hybrid + TinyBERT100

nDCG delta +0.0125; wins/ties/losses 3/0/2.

## Hybrid+Haiku vs MiniLM + Haiku20

nDCG delta -0.1464; wins/ties/losses 1/1/3.

## Hybrid+Haiku vs Ettin fusion + Nemotron20

nDCG delta -0.1705; wins/ties/losses 0/1/4.

## Query 1: what is the origin of COVID-19

- Hybrid: nDCG@10 0.1651
- Hybrid + TinyBERT100: nDCG@10 0.3344
- Hybrid + Haiku100: nDCG@10 0.1651
- MiniLM + Haiku20: nDCG@10 0.6795
- Ettin fusion + Nemotron20: nDCG@10 0.6637

- [What is the origin of SARS-CoV-2?] (dv9m19yk), judgment 1; ranks {'Hybrid': 1, 'Hybrid + TinyBERT100': 10, 'Hybrid + Haiku100': 1}
- Covid-19./ Covid-19 (t5ycl437), judgment unjudged; ranks {'Hybrid': 2, 'Hybrid + TinyBERT100': 19, 'Hybrid + Haiku100': 2}
- Understanding Coronavirus (hmvo5b0q), judgment 1; ranks {'Hybrid': 3, 'Hybrid + TinyBERT100': 59, 'Hybrid + Haiku100': 3}
- COVID-19 (jb05x03a), judgment unjudged; ranks {'Hybrid': 4, 'Hybrid + TinyBERT100': 26, 'Hybrid + Haiku100': 4}
- The COVID‐19 epidemic of manuscripts (5d7zien3), judgment 0; ranks {'Hybrid': 5, 'Hybrid + TinyBERT100': 13, 'Hybrid + Haiku100': 5}
- Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19) (3ll2tlzr), judgment 1; ranks {'Hybrid': 77, 'Hybrid + TinyBERT100': 1, 'Hybrid + Haiku100': 77}
- Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19). (e6h1qvdk), judgment 1; ranks {'Hybrid': 80, 'Hybrid + TinyBERT100': 2, 'Hybrid + Haiku100': 80}
- Anesthesia and COVID-19: What We Should Know and What We Should Do. (0paafp5j), judgment 0; ranks {'Hybrid': 7, 'Hybrid + TinyBERT100': 3, 'Hybrid + Haiku100': 7}
- Could India be the origin of next COVID-19 like epidemic? (cniyembt), judgment 1; ranks {'Hybrid': 26, 'Hybrid + TinyBERT100': 4, 'Hybrid + Haiku100': 26}
- Could India be the origin of next COVID-19 like epidemic? (zd7smm8r), judgment 1; ranks {'Hybrid': 28, 'Hybrid + TinyBERT100': 5, 'Hybrid + Haiku100': 28}

## Query 12: what are best practices in hospitals and at home in maintaining quarantine?

- Hybrid: nDCG@10 0.3062
- Hybrid + TinyBERT100: nDCG@10 0.4959
- Hybrid + Haiku100: nDCG@10 0.5051
- MiniLM + Haiku20: nDCG@10 0.4739
- Ettin fusion + Nemotron20: nDCG@10 0.5452

- The psychological impact of quarantine and how to reduce it: rapid review of the evidence (nyan7jnt), judgment 1; ranks {'Hybrid': 1, 'Hybrid + TinyBERT100': 16, 'Hybrid + Haiku100': 1}
- COVID-19 and quarantine orders: A practical approach (q49c71l1), judgment 0; ranks {'Hybrid': 3, 'Hybrid + TinyBERT100': 25, 'Hybrid + Haiku100': 2}
- Quarantine and its legal dimension (ufbmmlmj), judgment 0; ranks {'Hybrid': 2, 'Hybrid + TinyBERT100': 19, 'Hybrid + Haiku100': 3}
- How to improve adherence with quarantine: Rapid review of the evidence (s0zdqd6d), judgment 2; ranks {'Hybrid': 13, 'Hybrid + TinyBERT100': 37, 'Hybrid + Haiku100': 4}
- How to improve adherence with quarantine: Rapid review of the evidence (9hrrkqgi), judgment 2; ranks {'Hybrid': 16, 'Hybrid + TinyBERT100': 27, 'Hybrid + Haiku100': 5}
- Achieving Safe, Effective and Compassionate Quarantine or Isolation of Older Adults with Dementia in Nursing Homes. (q03884i9), judgment 2; ranks {'Hybrid': 35, 'Hybrid + TinyBERT100': 1, 'Hybrid + Haiku100': 23}
- Achieving Safe, Effective, and Compassionate Quarantine or Isolation of Older Adults With Dementia in Nursing Homes (iphuh7wp), judgment 1; ranks {'Hybrid': 31, 'Hybrid + TinyBERT100': 2, 'Hybrid + Haiku100': 24}
- Quarantine hospitals are essential for COVID-19 contention. (1fo24dq8), judgment 1; ranks {'Hybrid': 49, 'Hybrid + TinyBERT100': 3, 'Hybrid + Haiku100': 25}
- Quarantine hospitals are essential for COVID-19 contention (yo2zancp), judgment 0; ranks {'Hybrid': 52, 'Hybrid + TinyBERT100': 4, 'Hybrid + Haiku100': 26}
- Quarantine Stressing Voluntary Compliance (bu617h9z), judgment 2; ranks {'Hybrid': 38, 'Hybrid + TinyBERT100': 5, 'Hybrid + Haiku100': 65}

## Query 25: which biomarkers predict the severe clinical course of 2019-nCOV infection?

- Hybrid: nDCG@10 0.5072
- Hybrid + TinyBERT100: nDCG@10 0.5657
- Hybrid + Haiku100: nDCG@10 0.8885
- MiniLM + Haiku20: nDCG@10 0.9633
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (9k8r18x7), judgment 2; ranks {'Hybrid': 2, 'Hybrid + TinyBERT100': 1, 'Hybrid + Haiku100': 1}
- Clinical and biochemical indexes from 2019-nCoV infected patients linked to viral loads and lung injury (t996fbad), judgment 2; ranks {'Hybrid': 4, 'Hybrid + TinyBERT100': 2, 'Hybrid + Haiku100': 2}
- Neutrophil-to-Lymphocyte Ratio Predicts Severe Illness Patients with 2019 Novel Coronavirus in the Early Stage (pd70i3d8), judgment 2; ranks {'Hybrid': 5, 'Hybrid + TinyBERT100': 3, 'Hybrid + Haiku100': 3}
- The role of biomarkers in diagnosis of COVID-19 - A systematic review (aph6yf7n), judgment 2; ranks {'Hybrid': 3, 'Hybrid + TinyBERT100': 43, 'Hybrid + Haiku100': 4}
- The role of biomarkers in diagnosis of COVID-19 – A systematic review (r8mn4lzv), judgment 2; ranks {'Hybrid': 6, 'Hybrid + TinyBERT100': 41, 'Hybrid + Haiku100': 5}
- A Diabetic Patient With 2019-nCoV (COVID-19) Infection Who Recovered and Was Discharged From Hospital (o6bkxn7l), judgment 0; ranks {'Hybrid': 97, 'Hybrid + TinyBERT100': 4, 'Hybrid + Haiku100': 35}
- A Diabetic Patient With 2019-nCoV (COVID-19) Infection Who Recovered and Was Discharged From Hospital (e5uyahea), judgment unjudged; ranks {'Hybrid': 92, 'Hybrid + TinyBERT100': 5, 'Hybrid + Haiku100': 34}

## Query 38: What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases?

- Hybrid: nDCG@10 1.0000
- Hybrid + TinyBERT100: nDCG@10 0.9243
- Hybrid + Haiku100: nDCG@10 1.0000
- MiniLM + Haiku20: nDCG@10 1.0000
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- A dynamic immune response shapes COVID-19 progression (uxehz43v), judgment 2; ranks {'Hybrid': 1, 'Hybrid + TinyBERT100': 6, 'Hybrid + Haiku100': 1}
- A Dynamic Immune Response Shapes COVID-19 Progression (xm0n9iu4), judgment 2; ranks {'Hybrid': 2, 'Hybrid + TinyBERT100': 4, 'Hybrid + Haiku100': 2}
- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (iaatjew2), judgment 2; ranks {'Hybrid': 3, 'Hybrid + TinyBERT100': 14, 'Hybrid + Haiku100': 3}
- The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (fqlv35vo), judgment 2; ranks {'Hybrid': 5, 'Hybrid + TinyBERT100': 13, 'Hybrid + Haiku100': 4}
- COVID-19: a collision of complement, coagulation and inflammatory pathways (oj0zthe9), judgment 2; ranks {'Hybrid': 4, 'Hybrid + TinyBERT100': 20, 'Hybrid + Haiku100': 5}
- Inflammatory and Coagulative Considerations for the Management of Orthopaedic Trauma Patients With COVID-19: A Review of the Current Evidence and Our Surgical Experience (41gth6o0), judgment 2; ranks {'Hybrid': 17, 'Hybrid + TinyBERT100': 1, 'Hybrid + Haiku100': 17}
- Inflammatory and Coagulative Considerations for the Management of Orthopaedic Trauma Patients with COVID-19: A Review of the Current Evidence and Our Surgical Experience (ldjqczvr), judgment 2; ranks {'Hybrid': 19, 'Hybrid + TinyBERT100': 2, 'Hybrid + Haiku100': 19}
- Potential role of endothelial cell surface ectopic redox complexes in COVID-19 disease pathogenesis (2ilinc5k), judgment 2; ranks {'Hybrid': 22, 'Hybrid + TinyBERT100': 3, 'Hybrid + Haiku100': 22}
- A close-up on COVID-19 and cardiovascular diseases (9xci72v0), judgment 1; ranks {'Hybrid': 78, 'Hybrid + TinyBERT100': 5, 'Hybrid + Haiku100': 78}

## Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

- Hybrid: nDCG@10 0.4489
- Hybrid + TinyBERT100: nDCG@10 0.6247
- Hybrid + Haiku100: nDCG@10 0.4489
- MiniLM + Haiku20: nDCG@10 0.6227
- Ettin fusion + Nemotron20: nDCG@10 0.6510

- An Evidence Based Perspective on mRNA-SARS-CoV-2 Vaccine Development (xbze5s3c), judgment 2; ranks {'Hybrid': 1, 'Hybrid + TinyBERT100': 2, 'Hybrid + Haiku100': 1}
- SARS-CoV-2 mRNA Vaccine Development Enabled by Prototype Pathogen Preparedness (1v0f2dtx), judgment 2; ranks {'Hybrid': 2, 'Hybrid + TinyBERT100': 1, 'Hybrid + Haiku100': 2}
- Rapid development of an inactivated vaccine for SARS-CoV-2 (m1bvurwi), judgment 0; ranks {'Hybrid': 3, 'Hybrid + TinyBERT100': 46, 'Hybrid + Haiku100': 3}
- From SARS-CoV to SARS-CoV-2: safety and broad-spectrum are important for coronavirus vaccine development (8zzi6gu9), judgment 1; ranks {'Hybrid': 4, 'Hybrid + TinyBERT100': 5, 'Hybrid + Haiku100': 4}
- Vaccination strategies to combat novel corona virus SARS-CoV-2 (eq2ahtlc), judgment 1; ranks {'Hybrid': 5, 'Hybrid + TinyBERT100': 20, 'Hybrid + Haiku100': 5}
- A single dose SARS-CoV-2 simulating particle vaccine induces potent neutralizing activities (ptvsie6m), judgment 1; ranks {'Hybrid': 15, 'Hybrid + TinyBERT100': 3, 'Hybrid + Haiku100': 15}
- Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3), judgment 2; ranks {'Hybrid': 17, 'Hybrid + TinyBERT100': 4, 'Hybrid + Haiku100': 17}

## Observed100-ID failures

All8 responses were complete JSON outputs with end_turn, so the failures were not token-limit truncation. Query1 first output had100 IDs but only99 unique IDs; its retry had99 IDs. Query50 repeated the same pattern. Query25 first output had98 IDs; its retry correctly returned100. The application rejected all incomplete/duplicate rankings. Query1 and50 retained the entire original hybrid order. These fallbacks and their full latency/cost remain in averages.

For these five topics, the original hybrid pool has Recall@1000.0637 versus0.0798 for the newer multifield BM25 candidate pool used by MiniLM/Haiku and Ettin/Nemotron. These are different inputs, so their quality difference cannot be attributed solely to the reranker.

Practical reading: direct100-paper Haiku gave only a small measured gain over TinyBERT while adding substantial latency and output-validity failures. Preserve TinyBERT and the newer cascades; this pilot does not justify replacing the live version or running all50 automatically.
