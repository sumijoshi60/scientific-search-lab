# Full50 MiniLM + Haiku evaluation

All50 reused exploratory topics, not held-out. MiniLM/Haiku timing combines pilot5 and new45 actual elapsed requests including free token counting and retry/fallback. Ettin/BM25 freshly timed50; Nemotron timing historical across quota sessions. Loading, warmup and browser excluded. Different cascades, not isolated LLM comparison. Token-priced estimates, Console billing authoritative.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 0.7593 | 0.1230 | 0.8723 | 2.393 | 2.355 | 3.040 |
| MiniLM + Haiku | 0.8763 | 0.1230 | 0.9800 | 4.677 | 4.559 | 5.988 |
| Ettin-68M / BM25 | 0.8336 | 0.1230 | 0.9517 | 6.348 | 6.452 | 7.044 |
| Ettin fusion + Nemotron | 0.8902 | 0.1230 | 1.0000 | 7.351 | 7.286 | 9.456 |

Total estimated Haiku cost **$0.0537142**; new45 **$0.0480285**. Usage: 519142 input and 3600 output tokens. 50 generation calls (45 new, 5 reused), 0 corrective retries, 0 fallbacks. Cap $0.60.

Mean added Haiku stage 2.278s, including free counter 0.396s. All request timing excludes model preparation, warmup and browser rendering.

All100 candidate sets are identical across these cascades. Haiku only reorders the MiniLM top20; ranks21–100 remain fixed, so Recall@100 cannot improve. A relevant paper outside the top20 cannot be rescued by Haiku in this experiment.

Metric rules: supplied graded qrels for nDCG, positive relevance >=1 for Recall/MRR; unjudged papers receive zero credit without declaring scientific irrelevance. Existing ir_measures providers and independent arithmetic agree. Every fallback remains included.

Paired query deltas and exploratory bootstrap intervals are in comparison.json. Reused topics and post-hoc example selection prevent treating these as untouched final-test results.

Existing versions, indexes, Streamlit and defaults are unchanged. No API calls were repeated for the five pilot topics. No stronger model, credit purchase or live promotion was performed.

Official pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 input $0.10/M and output $0.50/M for these short prompts. No caching requested. Console billing is authoritative.

## Haiku cascade vs MiniLM

Mean nDCG difference +0.1170; wins/ties/regressions 32/8/10.

## Haiku cascade vs Ettin-68M / BM25

Mean nDCG difference +0.0427; wins/ties/regressions 29/7/14.

## Haiku cascade vs Ettin fusion + Nemotron

Mean nDCG difference -0.0139; wins/ties/regressions 14/11/25.

## Query 33: What vaccine candidates are being tested for Covid-19?

- MiniLM: nDCG@10 0.9337
- MiniLM + Haiku: nDCG@10 0.9653
- Ettin-68M / BM25: nDCG@10 0.8339
- Ettin fusion + Nemotron: nDCG@10 0.8150

- Phase 1/2 Study to Describe the Safety and Immunogenicity of a COVID-19 RNA Vaccine Candidate (BNT162b1) in Adults 18 to 55 Years of Age: Interim Report (akbq0ogs), judgment 2; ranks {'MiniLM': 17, 'MiniLM + Haiku': 1, 'Ettin-68M / BM25': 19, 'Ettin fusion + Nemotron': 13}
- Development of an inactivated vaccine candidate, BBIBP-CorV, with potent protection against SARS-CoV-2 (n2405b3k), judgment 2; ranks {'MiniLM': 18, 'MiniLM + Haiku': 2, 'Ettin-68M / BM25': 48, 'Ettin fusion + Nemotron': 48}
- Development of an inactivated vaccine candidate for SARS-CoV-2 (5bftuzw5), judgment 2; ranks {'MiniLM': 19, 'MiniLM + Haiku': 3, 'Ettin-68M / BM25': 25, 'Ettin fusion + Nemotron': 25}
- Evaluation of the immunogenicity of prime-boost vaccination with the replication-deficient viral vectored COVID-19 vaccine candidate ChAdOx1 nCoV-19 (jgbjxgh1), judgment 2; ranks {'MiniLM': 7, 'MiniLM + Haiku': 4, 'Ettin-68M / BM25': 29, 'Ettin fusion + Nemotron': 29}
- Immunogenicity of a DNA vaccine candidate for COVID-19 (f5xs0tv2), judgment 2; ranks {'MiniLM': 3, 'MiniLM + Haiku': 5, 'Ettin-68M / BM25': 15, 'Ettin fusion + Nemotron': 12}
- [At least 68 vaccine candidates under development]. (l9l6z1o0), judgment 2; ranks {'MiniLM': 51, 'MiniLM + Haiku': 51, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 1}
- Vaccines for COVID-19: The current state of play (o8bkorjn), judgment 2; ranks {'MiniLM': 4, 'MiniLM + Haiku': 6, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 2}
- Vaccines for COVID-19: the current state of play (ievuxa6k), judgment 2; ranks {'MiniLM': 5, 'MiniLM + Haiku': 7, 'Ettin-68M / BM25': 4, 'Ettin fusion + Nemotron': 3}
- Global efforts on vaccines for COVID-19: Since, sooner or later, we all will catch the coronavirus (z5q82rmp), judgment 2; ranks {'MiniLM': 21, 'MiniLM + Haiku': 21, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 4}
- Global efforts on vaccines for COVID-19: Since, sooner or later, we all will catch the coronavirus. (sdtiyrab), judgment 1; ranks {'MiniLM': 20, 'MiniLM + Haiku': 8, 'Ettin-68M / BM25': 11, 'Ettin fusion + Nemotron': 5}

## Query 49: do individuals who recover from COVID-19 show sufficient immune response, including antibody levels and T-cell mediated immunity, to prevent re-infection?

- MiniLM: nDCG@10 0.6836
- MiniLM + Haiku: nDCG@10 0.9653
- Ettin-68M / BM25: nDCG@10 0.7255
- Ettin fusion + Nemotron: nDCG@10 0.8198

- Characterization of anti-viral immunity in recovered individuals infected by SARS-CoV-2 (dptgg05n), judgment 2; ranks {'MiniLM': 1, 'MiniLM + Haiku': 1, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 1}
- Cross-reactivity of neutralizing antibody and its correlation with circulating T follicular cells in recovered COVID-19 individuals (70jg65o2), judgment 2; ranks {'MiniLM': 2, 'MiniLM + Haiku': 2, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 2}
- Robust T cell immunity in convalescent individuals with asymptomatic or mild COVID-19 (wdfzrzkt), judgment 2; ranks {'MiniLM': 5, 'MiniLM + Haiku': 3, 'Ettin-68M / BM25': 16, 'Ettin fusion + Nemotron': 4}
- Humoral and circulating follicular helper T cell responses in recovered patients with COVID-19 (5czqzmvj), judgment 2; ranks {'MiniLM': 7, 'MiniLM + Haiku': 4, 'Ettin-68M / BM25': 3, 'Ettin fusion + Nemotron': 3}
- Neutralizing antibody responses to SARS-CoV-2 in a COVID-19 recovered patient cohort and their implications (uifnjio5), judgment 2; ranks {'MiniLM': 19, 'MiniLM + Haiku': 5, 'Ettin-68M / BM25': 24, 'Ettin fusion + Nemotron': 24}
- Long-Term Persistence of Robust Antibody and Cytotoxic T Cell Responses in Recovered Patients Infected with SARS Coronavirus (itu39mln), judgment 1; ranks {'MiniLM': 29, 'MiniLM + Haiku': 29, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 5}

## Query 19: what type of hand sanitizer is needed to destroy Covid-19?

- MiniLM: nDCG@10 0.3958
- MiniLM + Haiku: nDCG@10 0.5802
- Ettin-68M / BM25: nDCG@10 0.6837
- Ettin fusion + Nemotron: nDCG@10 0.7868

- Hand Sanitizers: A Review of Ingredients, Mechanisms of Action, Modes of Delivery, and Efficacy Against Coronaviruses (y777xosr), judgment 2; ranks {'MiniLM': 9, 'MiniLM + Haiku': 1, 'Ettin-68M / BM25': 4, 'Ettin fusion + Nemotron': 1}
- Synergistic effects of anionic surfactants on coronavirus (SARS-CoV-2) virucidal efficiency of sanitizing fluids to fight COVID-19 (0qfoc553), judgment 0; ranks {'MiniLM': 15, 'MiniLM + Haiku': 2, 'Ettin-68M / BM25': 23, 'Ettin fusion + Nemotron': 23}
- COVID-19 and frequent use of hand sanitizers; human health and environmental hazards by exposure pathways (eevs62xf), judgment 1; ranks {'MiniLM': 3, 'MiniLM + Haiku': 3, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 8}
- COVID-19 and frequent use of hand sanitizers; human health and environmental hazards by exposure pathways (hma2kvn2), judgment 1; ranks {'MiniLM': 4, 'MiniLM + Haiku': 4, 'Ettin-68M / BM25': 2, 'Ettin fusion + Nemotron': 9}
- The pandemic of COVID-19 and its implications for the purity and authenticity of alcohol-based hand sanitizers: The health risks associated with falsified sanitizers and recommendations for regulatory and public health bodies (uhhk4t7f), judgment 1; ranks {'MiniLM': 5, 'MiniLM + Haiku': 5, 'Ettin-68M / BM25': 3, 'Ettin fusion + Nemotron': 6}
- Hand Sanitizers: A Review on Formulation Aspects, Adverse Effects, and Regulations (d26y5291), judgment 1; ranks {'MiniLM': 62, 'MiniLM + Haiku': 62, 'Ettin-68M / BM25': 6, 'Ettin fusion + Nemotron': 2}
- Hand Sanitizers: A Review on Formulation Aspects, Adverse Effects, and Regulations (i0ll585x), judgment 2; ranks {'MiniLM': 61, 'MiniLM + Haiku': 61, 'Ettin-68M / BM25': 8, 'Ettin fusion + Nemotron': 3}
- Hand sanitisers amid CoViD-19: A critical review of alcohol-based products on the market and formulation approaches to respond to increasing demand. (d6v5mkj7), judgment 2; ranks {'MiniLM': 26, 'MiniLM + Haiku': 26, 'Ettin-68M / BM25': 9, 'Ettin fusion + Nemotron': 4}
- Hand sanitisers amid CoViD-19: A critical review of alcohol-based products on the market and formulation approaches to respond to increasing demand (rv2akbj8), judgment 2; ranks {'MiniLM': 30, 'MiniLM + Haiku': 30, 'Ettin-68M / BM25': 11, 'Ettin fusion + Nemotron': 5}

## Query 41: What are the impacts of COVID-19 among African-Americans that differ from the rest of the U.S. population?

- MiniLM: nDCG@10 0.9364
- MiniLM + Haiku: nDCG@10 0.8354
- Ettin-68M / BM25: nDCG@10 0.9306
- Ettin fusion + Nemotron: nDCG@10 1.0000

- The impact of COVID-19 on African American communities in the United States (80w0wu9e), judgment 2; ranks {'MiniLM': 2, 'MiniLM + Haiku': 1, 'Ettin-68M / BM25': 1, 'Ettin fusion + Nemotron': 1}
- Social Equity and COVID‐19: The Case of African Americans (yq7enzvm), judgment 2; ranks {'MiniLM': 1, 'MiniLM + Haiku': 2, 'Ettin-68M / BM25': 6, 'Ettin fusion + Nemotron': 9}
- Disproportionate COVID-19 Related Mortality Amongst African Americans in Four Southern States in the United States (8yvu9xhw), judgment 2; ranks {'MiniLM': 7, 'MiniLM + Haiku': 3, 'Ettin-68M / BM25': 12, 'Ettin fusion + Nemotron': 4}
- Disproportionate incidence of COVID-19 in African Americans correlates with dynamic segregation (3lkahro8), judgment 2; ranks {'MiniLM': 5, 'MiniLM + Haiku': 4, 'Ettin-68M / BM25': 7, 'Ettin fusion + Nemotron': 3}
- Blacks/African Americans are 5 Times More Likely to Develop COVID-19: Spatial Modeling of New York City ZIP Code-level Testing Results (crqvdk4k), judgment 2; ranks {'MiniLM': 16, 'MiniLM + Haiku': 5, 'Ettin-68M / BM25': 25, 'Ettin fusion + Nemotron': 25}
- Racial Disparity of Coronavirus Disease 2019 (COVID-19) in African American Communities (bgpep5lc), judgment 2; ranks {'MiniLM': 11, 'MiniLM + Haiku': 7, 'Ettin-68M / BM25': 5, 'Ettin fusion + Nemotron': 2}
- Differences in race and other state‐level characteristics and associations with mortality from COVID‐19 infection (rxgnrrx8), judgment 2; ranks {'MiniLM': 9, 'MiniLM + Haiku': 11, 'Ettin-68M / BM25': 18, 'Ettin fusion + Nemotron': 5}

## Practical interpretation

MiniLM + Haiku scored 0.8763 nDCG@10, compared with 0.7593 for MiniLM, 0.8336 for Ettin-68M/BM25 and 0.8902 for Ettin fusion + Nemotron. It improved 32 queries over MiniLM, tied8 and worsened10. Against Nemotron it improved14, tied11 and worsened25.

Complete request mean: 4.677s for MiniLM + Haiku, 6.348s for freshly timed Ettin/BM25 and 7.351s for historical Nemotron cascade. The Haiku route remains above the1.5s target on every measured query. The observed gain comes from using the smaller middle reranker; it does not establish that Haiku API generation is faster than Nemotron.

| API cost for all50 topics | USD |
|---|---:|
| MiniLM local | $0 API usage |
| Ettin/BM25 local | $0 API usage |
| MiniLM + Haiku | $0.0537142 estimated |
| Ettin fusion + Nemotron | $0 reported on the free route |

Local hardware/electricity costs are not priced. The Haiku total includes the original five-query pilot ($0.0056857); this extension added $0.0480285 for45 calls. Provider Console billing is authoritative.

Example gain: query33, vaccine candidates, moved the BNT162b1 phase1/2 trial paper akbq0ogs from MiniLM rank17 to Haiku rank1 (supplied relevance2). Haiku query nDCG was0.9653 versus Nemotron0.8150.

Example loss: query19, hand sanitizer. Relevant formulation papers d26y5291 and i0ll585x stayed at MiniLM/Haiku ranks62 and61 because they were outside the20 papers sent to Haiku. Ettin had surfaced them into its top20 and Nemotron ranked them2 and3. Query nDCG was0.5802 for Haiku versus0.7868 for Nemotron.

The exploratory paired nDCG difference vs Nemotron is -0.01388; naive query-bootstrap95% interval [-0.03292, +0.00518] includes zero. These reused and overlapping topics do not justify a claim of statistically established superiority for either cascade.
