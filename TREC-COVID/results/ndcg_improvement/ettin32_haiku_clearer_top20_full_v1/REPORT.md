# Ettin32 + clearer-prompt Haiku20: full50 evaluation

All50 reused exploratory topics. Only local reranker changes MiniLM→Ettin32; no fusion, unchanged clearer Haiku prompt/top20/settings. Same BM25 candidate100, different top20 paper exposure/order. Ettin complete and separate50 local MiniLM control timings fresh; full MiniLM+Haiku and Nemotron timings historical. Include counter,retry,fallback; exclude preparation/browser. Generative/provider/machine variability remains. Token-priced estimates, invoice authoritative.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ettin32 + Haiku20: clearer prompt | 0.8805 | 0.1230 | 0.9767 | 3.982 | 3.819 | 5.143 | $0.054730 |
| MiniLM + Haiku20: clearer prompt | 0.8730 | 0.1230 | 1.0000 | 4.887 | 4.668 | 5.968 | $0.054944 |
| Ettin32 alone | 0.8151 | 0.1230 | 0.9373 | 1.793 | 1.755 | 2.062 | $0.000000 |
| MiniLM alone | 0.7593 | 0.1230 | 0.8723 | 1.469 | 1.469 | 1.651 | $0.000000 |
| Ettin68/BM25 + Nemotron20 | 0.8902 | 0.1230 | 1.0000 | 7.351 | 7.286 | 9.456 | $0.000000 |

| Version | Calls | Initially invalid queries | Invalid outputs | Retries | Recovered | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| Ettin32 + Haiku20: clearer prompt | 50 | 0 | 0 | 0 | 0 | 0 |
| MiniLM + Haiku20: clearer prompt | 50 | 0 | 0 | 0 | 0 | 0 |

Estimated new cost $0.0547299, cap $0.60. Top20 candidate membership changed on 50/50 queries. Every retry/fallback is included in quality,time and cost.

Same PostgreSQL-built multifield BM25 top100. Pinned existing Ettin32 reranks100 at its tested512-token pair limit,float32,MPS,batch8, then unchanged clearer Haiku5.5 reranks20 with1024 output cap,disabled thinking,same schema/opaque-ID seed,one corrective retry. No rank fusion. Entire Ettin100 fallback after two invalid outputs; Ettin ranks21–100 unchanged on success.

Before paid calls, Ettin IDs/order/scores match saved Ettin50 and top100 membership matches the saved MiniLM pool. A separate fresh local MiniLM50 pass follows with no extra API calls,verifying original IDs/order/scores. One model worker active per experimental phase. Prior complete Haiku controls are not paid again; their timings remain historical.

Supplied graded relevance for nDCG; positive grades>=1 for Recall/MRR; unjudged zero credit without declaring scientific irrelevance. Fixed100 candidates means equal Recall@100. Established library and independent arithmetic agree. No labels used during inference.

All50 topics have been reused; model training-data overlap cannot be ruled out. Bootstrap intervals descriptive/unadjusted, one connected shared-paper cluster prevents independent cluster interval. One generative run per condition and different sessions do not isolate provider/random variation. No independent final-test claim.

Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output for these short prompts. No caching. Console invoice authoritative. Local hardware excluded; saved Nemotron free route reported zero.

Existing MiniLM+Haiku,all prior rankings/models,Streamlit/defaults and other projects remain unchanged. No automatic promotion.

## New cascade vs MiniLM + Haiku20: clearer prompt

Mean nDCG delta +0.0074; wins/ties/regressions 24/9/17.

## New cascade vs Ettin32 alone

Mean nDCG delta +0.0654; wins/ties/regressions 29/12/9.

## New cascade vs MiniLM alone

Mean nDCG delta +0.1212; wins/ties/regressions 32/8/10.

## New cascade vs Ettin68/BM25 + Nemotron20

Mean nDCG delta -0.0097; wins/ties/regressions 12/16/22.

## Query 19: what type of hand sanitizer is needed to destroy Covid-19?

- Ettin32 + Haiku20: clearer prompt: nDCG@10 0.7868
- MiniLM + Haiku20: clearer prompt: nDCG@10 0.5471
- Ettin32 alone: nDCG@10 0.5011
- MiniLM alone: nDCG@10 0.3958
- Ettin68/BM25 + Nemotron20: nDCG@10 0.7868

- Hand Sanitizers: A Review of Ingredients, Mechanisms of Action, Modes of Delivery, and Efficacy Against Coronaviruses (y777xosr), judgment 2, MiniLM 9,Ettin 3,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 1, 'MiniLM + Haiku20: clearer prompt': 1, 'Ettin32 alone': 3, 'MiniLM alone': 9, 'Ettin68/BM25 + Nemotron20': 1}
- Hand Sanitizers: A Review on Formulation Aspects, Adverse Effects, and Regulations (d26y5291), judgment 1, MiniLM 62,Ettin 14,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 2, 'MiniLM + Haiku20: clearer prompt': 62, 'Ettin32 alone': 14, 'MiniLM alone': 62, 'Ettin68/BM25 + Nemotron20': 2}
- Hand Sanitizers: A Review on Formulation Aspects, Adverse Effects, and Regulations (i0ll585x), judgment 2, MiniLM 61,Ettin 15,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 3, 'MiniLM + Haiku20: clearer prompt': 61, 'Ettin32 alone': 15, 'MiniLM alone': 61, 'Ettin68/BM25 + Nemotron20': 3}
- Hand sanitisers amid CoViD-19: A critical review of alcohol-based products on the market and formulation approaches to respond to increasing demand (rv2akbj8), judgment 2, MiniLM 30,Ettin 11,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 4, 'MiniLM + Haiku20: clearer prompt': 30, 'Ettin32 alone': 11, 'MiniLM alone': 30, 'Ettin68/BM25 + Nemotron20': 5}
- Hand sanitisers amid CoViD-19: A critical review of alcohol-based products on the market and formulation approaches to respond to increasing demand. (d6v5mkj7), judgment 2, MiniLM 26,Ettin 12,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 5, 'MiniLM + Haiku20: clearer prompt': 26, 'Ettin32 alone': 12, 'MiniLM alone': 26, 'Ettin68/BM25 + Nemotron20': 4}
- Synergistic effects of anionic surfactants on coronavirus (SARS-CoV-2) virucidal efficiency of sanitizing fluids to fight COVID-19 (0qfoc553), judgment 0, MiniLM 15,Ettin 32,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 32, 'MiniLM + Haiku20: clearer prompt': 2, 'Ettin32 alone': 32, 'MiniLM alone': 15, 'Ettin68/BM25 + Nemotron20': 23}
- The pandemic of COVID-19 and its implications for the purity and authenticity of alcohol-based hand sanitizers: The health risks associated with falsified sanitizers and recommendations for regulatory and public health bodies (uhhk4t7f), judgment 1, MiniLM 5,Ettin 7,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 9, 'MiniLM + Haiku20: clearer prompt': 3, 'Ettin32 alone': 7, 'MiniLM alone': 5, 'Ettin68/BM25 + Nemotron20': 6}
- The pandemic of COVID-19 and its implications for the purity and authenticity of alcohol-based hand sanitizers: The health risks associated with falsified sanitizers and recommendations for regulatory and public health bodies (20ipkh78), judgment 1, MiniLM 7,Ettin 6,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 8, 'MiniLM + Haiku20: clearer prompt': 4, 'Ettin32 alone': 6, 'MiniLM alone': 7, 'Ettin68/BM25 + Nemotron20': 7}
- COVID-19 and frequent use of hand sanitizers; human health and environmental hazards by exposure pathways (eevs62xf), judgment 1, MiniLM 3,Ettin 2,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 7, 'MiniLM + Haiku20: clearer prompt': 5, 'Ettin32 alone': 2, 'MiniLM alone': 3, 'Ettin68/BM25 + Nemotron20': 8}

## Query 46: what evidence is there for dexamethasone as a treatment for COVID-19?

- Ettin32 + Haiku20: clearer prompt: nDCG@10 1.0000
- MiniLM + Haiku20: clearer prompt: nDCG@10 0.8354
- Ettin32 alone: nDCG@10 1.0000
- MiniLM alone: nDCG@10 0.3092
- Ettin68/BM25 + Nemotron20: nDCG@10 1.0000

- Effect of Dexamethasone in Hospitalized Patients with COVID-19: Preliminary Report (ocguwlam), judgment 2, MiniLM 18,Ettin 3,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 1, 'MiniLM + Haiku20: clearer prompt': 1, 'Ettin32 alone': 3, 'MiniLM alone': 18, 'Ettin68/BM25 + Nemotron20': 1}
- Systematic and Statistical Review of Coronavirus Disease 19 Treatment Trials (07tdrd4w), judgment 2, MiniLM 12,Ettin 14,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 2, 'MiniLM + Haiku20: clearer prompt': 7, 'Ettin32 alone': 14, 'MiniLM alone': 12, 'Ettin68/BM25 + Nemotron20': 6}
- Short-Term Dexamethasone in Sars-CoV-2 Patients (fqh77aaa), judgment 2, MiniLM 7,Ettin 4,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 3, 'MiniLM + Haiku20: clearer prompt': 3, 'Ettin32 alone': 4, 'MiniLM alone': 7, 'Ettin68/BM25 + Nemotron20': 7}
- Short-Term Dexamethasone in Sars-CoV-2 Patients. (ztd7awzv), judgment 2, MiniLM 3,Ettin 7,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 4, 'MiniLM + Haiku20: clearer prompt': 2, 'Ettin32 alone': 7, 'MiniLM alone': 3, 'Ettin68/BM25 + Nemotron20': 8}
- Role of corticosteroid in the management of COVID-19: A systemic review and a Clinician's perspective (hswuwtod), judgment 2, MiniLM 16,Ettin 9,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 5, 'MiniLM + Haiku20: clearer prompt': 6, 'Ettin32 alone': 9, 'MiniLM alone': 16, 'Ettin68/BM25 + Nemotron20': 2}
- A critical evaluation of glucocorticoids in the treatment of severe COVID-19 (m2b836k8), judgment 2, MiniLM 6,Ettin 5,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 7, 'MiniLM + Haiku20: clearer prompt': 4, 'Ettin32 alone': 5, 'MiniLM alone': 6, 'Ettin68/BM25 + Nemotron20': 4}
- Role of corticosteroid in the management of COVID-19: A systemic review and a Clinician’s perspective (zi86r481), judgment 2, MiniLM 15,Ettin 10,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 6, 'MiniLM + Haiku20: clearer prompt': 5, 'Ettin32 alone': 10, 'MiniLM alone': 15, 'Ettin68/BM25 + Nemotron20': 3}

## Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

- Ettin32 + Haiku20: clearer prompt: nDCG@10 0.4681
- MiniLM + Haiku20: clearer prompt: nDCG@10 0.6268
- Ettin32 alone: nDCG@10 0.6721
- MiniLM alone: nDCG@10 0.5956
- Ettin68/BM25 + Nemotron20: nDCG@10 0.6510

- SARS-CoV-2 mRNA Vaccine Development Enabled by Prototype Pathogen Preparedness (1v0f2dtx), judgment 2, MiniLM 2,Ettin 1,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 1, 'MiniLM + Haiku20: clearer prompt': 2, 'Ettin32 alone': 1, 'MiniLM alone': 2, 'Ettin68/BM25 + Nemotron20': 1}
- An Evidence Based Perspective on mRNA-SARS-CoV-2 Vaccine Development (xbze5s3c), judgment 2, MiniLM 1,Ettin 2,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 2, 'MiniLM + Haiku20: clearer prompt': 1, 'Ettin32 alone': 2, 'MiniLM alone': 1, 'Ettin68/BM25 + Nemotron20': 2}
- DNA vaccine protection against SARS-CoV-2 in rhesus macaques (w9zyshzb), judgment 0, MiniLM 37,Ettin 9,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 3, 'MiniLM + Haiku20: clearer prompt': 37, 'Ettin32 alone': 9, 'MiniLM alone': 37, 'Ettin68/BM25 + Nemotron20': 43}
- DNA vaccine protection against SARS-CoV-2 in rhesus macaques (pfjq2m42), judgment 0, MiniLM 34,Ettin 10,new exposure True; ranks {'Ettin32 + Haiku20: clearer prompt': 4, 'MiniLM + Haiku20: clearer prompt': 34, 'Ettin32 alone': 10, 'MiniLM alone': 34, 'Ettin68/BM25 + Nemotron20': 38}
- A single dose SARS-CoV-2 simulating particle vaccine induces potent neutralizing activities (ptvsie6m), judgment 1, MiniLM 4,Ettin 5,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 5, 'MiniLM + Haiku20: clearer prompt': 4, 'Ettin32 alone': 5, 'MiniLM alone': 4, 'Ettin68/BM25 + Nemotron20': 3}
- Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3), judgment 2, MiniLM 3,Ettin 3,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 14, 'MiniLM + Haiku20: clearer prompt': 3, 'Ettin32 alone': 3, 'MiniLM alone': 3, 'Ettin68/BM25 + Nemotron20': 4}
- A SARS-CoV-2 Vaccination Strategy Focused on Population-Scale Immunity (qq22z25y), judgment 1, MiniLM 5,Ettin 4,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 16, 'MiniLM + Haiku20: clearer prompt': 5, 'Ettin32 alone': 4, 'MiniLM alone': 5, 'Ettin68/BM25 + Nemotron20': 5}

## Query 24: what kinds of complications related to COVID-19 are associated with diabetes

- Ettin32 + Haiku20: clearer prompt: nDCG@10 0.8605
- MiniLM + Haiku20: clearer prompt: nDCG@10 1.0000
- Ettin32 alone: nDCG@10 0.9134
- MiniLM alone: nDCG@10 0.7042
- Ettin68/BM25 + Nemotron20: nDCG@10 0.9100

- Diabetes increases the mortality of patients with COVID-19: a meta-analysis (ibpyqrq4), judgment 2, MiniLM 3,Ettin 7,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 1, 'MiniLM + Haiku20: clearer prompt': 2, 'Ettin32 alone': 7, 'MiniLM alone': 3, 'Ettin68/BM25 + Nemotron20': 7}
- Diabetes increases the mortality of patients with COVID-19: a meta-analysis (f0lo04qq), judgment 2, MiniLM 2,Ettin 8,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 2, 'MiniLM + Haiku20: clearer prompt': 1, 'Ettin32 alone': 8, 'MiniLM alone': 2, 'Ettin68/BM25 + Nemotron20': 8}
- Association of diabetes mellitus with disease severity and prognosis in COVID-19: A retrospective cohort study (8ydwzl4z), judgment 2, MiniLM 12,Ettin 11,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 3, 'MiniLM + Haiku20: clearer prompt': 3, 'Ettin32 alone': 11, 'MiniLM alone': 12, 'Ettin68/BM25 + Nemotron20': 23}
- Association of Diabetes Mellitus with Disease Severity and Prognosis in COVID-19: A Retrospective Cohort Study (c2jm0g88), judgment 2, MiniLM 14,Ettin 15,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 4, 'MiniLM + Haiku20: clearer prompt': 4, 'Ettin32 alone': 15, 'MiniLM alone': 14, 'Ettin68/BM25 + Nemotron20': 26}
- COVID-19 in diabetic patients: Related risks and specifics of management (lfdeowsl), judgment 2, MiniLM 8,Ettin 3,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 5, 'MiniLM + Haiku20: clearer prompt': 10, 'Ettin32 alone': 3, 'MiniLM alone': 8, 'Ettin68/BM25 + Nemotron20': 3}
- Clinical Characteristics and Outcome in Patients with Combined Diabetic Ketoacidosis and Hyperosmolar Hyperglycemic State Associated with COVID-19: A Retrospective, Hospital-Based Observational Case Series (z4p2z2qy), judgment 2, MiniLM 11,Ettin 49,new exposure False; ranks {'Ettin32 + Haiku20: clearer prompt': 49, 'MiniLM + Haiku20: clearer prompt': 5, 'Ettin32 alone': 49, 'MiniLM alone': 11, 'Ettin68/BM25 + Nemotron20': 58}

## Practical interpretation

Ettin32+Haiku scored0.8805 vs clearer MiniLM+Haiku0.8730:24 query wins,9 ties,17 regressions. MRR declined1.0000→0.9767; first relevant was rank2 for query12(quarantine) and rank3 for query31(seasonal-flu comparison), versus rank1 in the old clearer MiniLM run. Recall remains0.1230. No invalid outputs,retries or fallbacks in either run.

The mean nDCG gain is0.00743, with an exploratory query-bootstrap95% interval [-0.01365,+0.02921] including zero. This is a modest observed gain, not independent evidence of a general winner. Same50 topics have repeatedly informed comparisons.

Concrete gain: hand-sanitizer query19. The grade2 “Hand Sanitizers: A Review on Formulation Aspects, Adverse Effects, and Regulations” was MiniLM rank61, Ettin rank15, then Haiku rank3. The original MiniLM/Haiku route never saw it and left it61. nDCG0.5471→0.7868.

Concrete regression: mRNA vaccine query50. Two DNA-vaccine papers, judged0 for this question, were MiniLM ranks37/34 but Ettin ranks9/10; Haiku placed them3/4. Query nDCG0.6268→0.4681. Different candidate exposure can help or hurt, and Haiku can also worsen its local reranker’s ordering.

Timing: complete Ettin/Haiku mean3.982s vs historical clearer MiniLM/Haiku4.887s. Do not call this a controlled speedup. Fresh local-only50-query runs were Ettin1.793s vs MiniLM1.469s, an observed0.324s extra for Ettin before Haiku. The old MiniLM local mean was2.511s, showing major machine/session variation. New Haiku/check stage2.184s vs old2.370s. All measured runs exclude loading/warmup/browser and include counting/retry/fallback when applicable.

Estimated API cost is effectively unchanged: new$0.0547299 vs$0.0549442 for50 queries. New usage529799 input/3500 output tokens. Existing MiniLM+Haiku remains the active Streamlit version; keep Ettin32+Haiku as a saved alternative with a small nDCG gain and first-hit tradeoff. No automatic replacement was performed.
