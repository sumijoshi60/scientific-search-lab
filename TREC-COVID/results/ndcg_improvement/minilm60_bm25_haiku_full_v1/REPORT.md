# Fixed60/40 MiniLM/BM25 fusion + Haiku: full50 evaluation

All50 reused exploratory topics, not held out. Same MiniLM/Haiku models, prompt and settings; only fixed global60/40 rank fusion before Haiku. New complete latency fresh; prior Haiku/Nemotron complete latency historical. Loading/warmup/browser excluded; counter/retry/fallback included. Token-priced estimates, invoice authoritative.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 60% MiniLM /40% BM25 + Haiku20 | 0.8606 | 0.1230 | 0.9700 | 5.069 | 5.043 | 6.291 | $0.056126 |
| MiniLM + Haiku20 | 0.8763 | 0.1230 | 0.9800 | 4.677 | 4.559 | 5.988 | $0.053714 |
| 60/40 fusion alone | 0.7865 | 0.1230 | 0.9433 | 2.509 | 2.509 | 3.040 | $0.000000 |
| MiniLM alone | 0.7593 | 0.1230 | 0.8723 | 2.509 | 2.509 | 3.039 | $0.000000 |
| Ettin fusion + Nemotron20 | 0.8902 | 0.1230 | 1.0000 | 7.351 | 7.286 | 9.456 | $0.000000 |

New run: 50 generations, 0 corrective retries, 0 whole-fusion fallbacks. Estimated cost $0.0561256; cap $0.60. Top20 membership changed on 50/50 queries.

Same multifield BM25 candidate100 and frozen MiniLM. Reuse weighted_quality_fusion.apply_weight at60%, RRF k60, then unchanged Haiku20. Ranks21–100 stay in fusion order. All methods retain identical100 IDs; Recall@100 must remain identical. No per-query weights or prompt adjustments, no sweep or cherry-picked reruns.

Before paid calls, both raw MiniLM and fusion IDs/order/scores match saved runs. Each query is atomically checkpointed; interrupted paid requests stop for inspection rather than being duplicated. Old complete LLM controls are not rerun or billed.

Metric rules: supplied graded qrels for nDCG; positive grades>=1 for Recall/MRR; unjudged zero credit without establishing scientific irrelevance. Existing library and independent arithmetic agree; every fallback stays in the averages.

Exploratory paired-query bootstrap intervals in comparison.json use5000 draws. Topics have been reused; shared-paper graph has one connected cluster, so an independent cluster interval cannot be estimated. No untouched final test or independent significance claim.

New actual complete requests include free token counting/validation/retry/fallback. Raw MiniLM and fusion control timing share each new request. Historical Haiku/Nemotron means are descriptive comparisons across sessions, not controlled same-session speed differences.

Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output on these short prompts. No caching; Console billing authoritative. Local hardware excluded. Nemotron reported zero on saved free route.

Streamlit, existing models/indexes/source and old results remain unchanged. This study does not promote the new route automatically.

## New cascade vs MiniLM + Haiku20

Mean nDCG difference -0.0157; wins/ties/regressions 13/15/22.

## New cascade vs 60/40 fusion alone

Mean nDCG difference +0.0741; wins/ties/regressions 33/7/10.

## New cascade vs MiniLM alone

Mean nDCG difference +0.1013; wins/ties/regressions 31/6/13.

## New cascade vs Ettin fusion + Nemotron20

Mean nDCG difference -0.0296; wins/ties/regressions 11/10/29.

## Query 9: how has COVID-19 affected Canada

- 60% MiniLM /40% BM25 + Haiku20: nDCG@10 0.7581
- MiniLM + Haiku20: nDCG@10 0.5389
- 60/40 fusion alone: nDCG@10 0.3888
- MiniLM alone: nDCG@10 0.1546
- Ettin fusion + Nemotron20: nDCG@10 0.6030

- COVID-19 Pandemic: Global Impact and Potential Implications for Cardiovascular Disease in Canada (el11o2cg), judgment 2; MiniLM rank 13, fusion rank 7, final ranks {'60% MiniLM /40% BM25 + Haiku20': 1, 'MiniLM + Haiku20': 4, '60/40 fusion alone': 7, 'MiniLM alone': 13, 'Ettin fusion + Nemotron20': 19}
- COVID-19 in Canada: Predictions for the future and control lessons from Asia (ieobv7q8), judgment 2; MiniLM rank 5, fusion rank 2, final ranks {'60% MiniLM /40% BM25 + Haiku20': 2, 'MiniLM + Haiku20': 12, '60/40 fusion alone': 2, 'MiniLM alone': 5, 'Ettin fusion + Nemotron20': 2}
- Assessing the burden of COVID-19 in Canada (54obt430), judgment 2; MiniLM rank 8, fusion rank 3, final ranks {'60% MiniLM /40% BM25 + Haiku20': 3, 'MiniLM + Haiku20': 5, '60/40 fusion alone': 3, 'MiniLM alone': 8, 'Ettin fusion + Nemotron20': 1}
- Canada needs to rapidly escalate public health interventions for its COVID-19 mitigation strategies (vwwt70mo), judgment 2; MiniLM rank 28, fusion rank 11, final ranks {'60% MiniLM /40% BM25 + Haiku20': 4, 'MiniLM + Haiku20': 28, '60/40 fusion alone': 11, 'MiniLM alone': 28, 'Ettin fusion + Nemotron20': 3}
- Estimation of COVID-19-induced depletion of hospital resources in Ontario, Canada (h6g65f9w), judgment 1; MiniLM rank 11, fusion rank 12, final ranks {'60% MiniLM /40% BM25 + Haiku20': 5, 'MiniLM + Haiku20': 1, '60/40 fusion alone': 12, 'MiniLM alone': 11, 'Ettin fusion + Nemotron20': 35}
- Estimation of COVID-19-induced depletion of hospital resources in Ontario, Canada. (gpxxdebo), judgment 2; MiniLM rank 14, fusion rank 18, final ranks {'60% MiniLM /40% BM25 + Haiku20': 7, 'MiniLM + Haiku20': 2, '60/40 fusion alone': 18, 'MiniLM alone': 14, 'Ettin fusion + Nemotron20': 40}
- Potential magnitude of COVID-19-induced healthcare resource depletion in Ontario, Canada (u2upcaod), judgment 2; MiniLM rank 12, fusion rank 16, final ranks {'60% MiniLM /40% BM25 + Haiku20': 6, 'MiniLM + Haiku20': 3, '60/40 fusion alone': 16, 'MiniLM alone': 12, 'Ettin fusion + Nemotron20': 30}

## Query 10: has social distancing had an impact on slowing the spread of COVID-19?

- 60% MiniLM /40% BM25 + Haiku20: nDCG@10 1.0000
- MiniLM + Haiku20: nDCG@10 0.8900
- 60/40 fusion alone: nDCG@10 0.9118
- MiniLM alone: nDCG@10 0.8319
- Ettin fusion + Nemotron20: nDCG@10 0.9608

- U.S. county level analysis to determine If social distancing slowed the spread of COVID-19 (pn02p843), judgment 2; MiniLM rank 1, fusion rank 1, final ranks {'60% MiniLM /40% BM25 + Haiku20': 1, 'MiniLM + Haiku20': 4, '60/40 fusion alone': 1, 'MiniLM alone': 1, 'Ettin fusion + Nemotron20': 1}
- Social distancing to slow the U.S. COVID-19 epidemic: an interrupted time-series analysis (ls408b2b), judgment 2; MiniLM rank 16, fusion rank 4, final ranks {'60% MiniLM /40% BM25 + Haiku20': 2, 'MiniLM + Haiku20': 5, '60/40 fusion alone': 4, 'MiniLM alone': 16, 'Ettin fusion + Nemotron20': 3}
- Strong Social Distancing Measures In The United States Reduced The COVID-19 Growth Rate. (ereh4ub8), judgment 2; MiniLM rank 9, fusion rank 17, final ranks {'60% MiniLM /40% BM25 + Haiku20': 3, 'MiniLM + Haiku20': 3, '60/40 fusion alone': 17, 'MiniLM alone': 9, 'Ettin fusion + Nemotron20': 4}
- Strong Social Distancing Measures In The United States Reduced The COVID-19 Growth Rate (h62xj47p), judgment 2; MiniLM rank 10, fusion rank 15, final ranks {'60% MiniLM /40% BM25 + Haiku20': 4, 'MiniLM + Haiku20': 2, '60/40 fusion alone': 15, 'MiniLM alone': 10, 'Ettin fusion + Nemotron20': 5}
- Fever and mobility data indicate social distancing has reduced incidence of communicable disease in the United States (cb5ebiiv), judgment 2; MiniLM rank 4, fusion rank 6, final ranks {'60% MiniLM /40% BM25 + Haiku20': 5, 'MiniLM + Haiku20': 8, '60/40 fusion alone': 6, 'MiniLM alone': 4, 'Ettin fusion + Nemotron20': 10}
- Strong Social Distancing Measures In The United States Reduced The COVID-19 Growth Rate (h6ngg7ea), judgment 1; MiniLM rank 13, fusion rank 22, final ranks {'60% MiniLM /40% BM25 + Haiku20': 22, 'MiniLM + Haiku20': 1, '60/40 fusion alone': 22, 'MiniLM alone': 13, 'Ettin fusion + Nemotron20': 6}

## Query 43: How has the COVID-19 pandemic impacted violence in society, including violent crimes?

- 60% MiniLM /40% BM25 + Haiku20: nDCG@10 0.7663
- MiniLM + Haiku20: nDCG@10 1.0000
- 60/40 fusion alone: nDCG@10 0.7538
- MiniLM alone: nDCG@10 0.8136
- Ettin fusion + Nemotron20: nDCG@10 0.8900

- Has COVID-19 Changed Crime? Crime Rates in the United States during the Pandemic (daxggfj5), judgment 2; MiniLM rank 7, fusion rank 2, final ranks {'60% MiniLM /40% BM25 + Haiku20': 1, 'MiniLM + Haiku20': 8, '60/40 fusion alone': 2, 'MiniLM alone': 7, 'Ettin fusion + Nemotron20': 1}
- Impact of social distancing during COVID-19 pandemic on crime in Los Angeles and Indianapolis (po2c65nb), judgment 0; MiniLM rank 8, fusion rank 4, final ranks {'60% MiniLM /40% BM25 + Haiku20': 2, 'MiniLM + Haiku20': 12, '60/40 fusion alone': 4, 'MiniLM alone': 8, 'Ettin fusion + Nemotron20': 3}
- Show me a man or a woman alone and I'll show you a saint: Changes in the frequency of criminal incidents during the COVID-19 pandemic (ssv1arr1), judgment 2; MiniLM rank 9, fusion rank 7, final ranks {'60% MiniLM /40% BM25 + Haiku20': 3, 'MiniLM + Haiku20': 13, '60/40 fusion alone': 7, 'MiniLM alone': 9, 'Ettin fusion + Nemotron20': 4}
- Crime Rates in a Pandemic: the Largest Criminological Experiment in History (lcmkribq), judgment 0; MiniLM rank 5, fusion rank 5, final ranks {'60% MiniLM /40% BM25 + Haiku20': 4, 'MiniLM + Haiku20': 11, '60/40 fusion alone': 5, 'MiniLM alone': 5, 'Ettin fusion + Nemotron20': 19}
- The Impact of Covid-19 on Community-Based Violence Interventions (urlsn7vv), judgment 2; MiniLM rank 18, fusion rank 11, final ranks {'60% MiniLM /40% BM25 + Haiku20': 5, 'MiniLM + Haiku20': 18, '60/40 fusion alone': 11, 'MiniLM alone': 18, 'Ettin fusion + Nemotron20': 26}
- Home is not always a haven: The domestic violence crisis amid the COVID-19 pandemic (ypzpui37), judgment 2; MiniLM rank 16, fusion rank 20, final ranks {'60% MiniLM /40% BM25 + Haiku20': 8, 'MiniLM + Haiku20': 1, '60/40 fusion alone': 20, 'MiniLM alone': 16, 'Ettin fusion + Nemotron20': 25}
- Domestic violence amid COVID-19. (er50rvxw), judgment 2; MiniLM rank 17, fusion rank 17, final ranks {'60% MiniLM /40% BM25 + Haiku20': 9, 'MiniLM + Haiku20': 2, '60/40 fusion alone': 17, 'MiniLM alone': 17, 'Ettin fusion + Nemotron20': 11}
- When Stay-at-Home Orders Leave Victims Unsafe at Home: Exploring the Risk and Consequences of Intimate Partner Violence during the COVID-19 Pandemic (ekajojon), judgment 2; MiniLM rank 1, fusion rank 1, final ranks {'60% MiniLM /40% BM25 + Haiku20': 6, 'MiniLM + Haiku20': 3, '60/40 fusion alone': 1, 'MiniLM alone': 1, 'Ettin fusion + Nemotron20': 9}
- The impact of the Covid-19 pandemic on domestic violence: The dark side of home isolation during quarantine. (miem1poh), judgment 2; MiniLM rank 2, fusion rank 3, final ranks {'60% MiniLM /40% BM25 + Haiku20': 10, 'MiniLM + Haiku20': 4, '60/40 fusion alone': 3, 'MiniLM alone': 2, 'Ettin fusion + Nemotron20': 6}
- The impact of the Covid-19 pandemic on domestic violence: The dark side of home isolation during quarantine (onxosato), judgment 2; MiniLM rank 3, fusion rank 6, final ranks {'60% MiniLM /40% BM25 + Haiku20': 11, 'MiniLM + Haiku20': 5, '60/40 fusion alone': 6, 'MiniLM alone': 3, 'Ettin fusion + Nemotron20': 7}

## Query 49: do individuals who recover from COVID-19 show sufficient immune response, including antibody levels and T-cell mediated immunity, to prevent re-infection?

- 60% MiniLM /40% BM25 + Haiku20: nDCG@10 0.7595
- MiniLM + Haiku20: nDCG@10 0.9653
- 60/40 fusion alone: nDCG@10 0.6725
- MiniLM alone: nDCG@10 0.6836
- Ettin fusion + Nemotron20: nDCG@10 0.8198

- Characterization of anti-viral immunity in recovered individuals infected by SARS-CoV-2 (dptgg05n), judgment 2; MiniLM rank 1, fusion rank 1, final ranks {'60% MiniLM /40% BM25 + Haiku20': 1, 'MiniLM + Haiku20': 1, '60/40 fusion alone': 1, 'MiniLM alone': 1, 'Ettin fusion + Nemotron20': 1}
- Cross-reactivity of neutralizing antibody and its correlation with circulating T follicular cells in recovered COVID-19 individuals (70jg65o2), judgment 2; MiniLM rank 2, fusion rank 5, final ranks {'60% MiniLM /40% BM25 + Haiku20': 2, 'MiniLM + Haiku20': 2, '60/40 fusion alone': 5, 'MiniLM alone': 2, 'Ettin fusion + Nemotron20': 2}
- Humoral and circulating follicular helper T cell responses in recovered patients with COVID-19 (5czqzmvj), judgment 2; MiniLM rank 7, fusion rank 3, final ranks {'60% MiniLM /40% BM25 + Haiku20': 3, 'MiniLM + Haiku20': 4, '60/40 fusion alone': 3, 'MiniLM alone': 7, 'Ettin fusion + Nemotron20': 3}
- Robust T cell immunity in convalescent individuals with asymptomatic or mild COVID-19 (wdfzrzkt), judgment 2; MiniLM rank 5, fusion rank 2, final ranks {'60% MiniLM /40% BM25 + Haiku20': 4, 'MiniLM + Haiku20': 3, '60/40 fusion alone': 2, 'MiniLM alone': 5, 'Ettin fusion + Nemotron20': 4}
- Intrafamilial Exposure to SARS-CoV-2 Induces Cellular Immune Response without Seroconversion (eml8uilb), judgment 2; MiniLM rank 12, fusion rank 14, final ranks {'60% MiniLM /40% BM25 + Haiku20': 5, 'MiniLM + Haiku20': 7, '60/40 fusion alone': 14, 'MiniLM alone': 12, 'Ettin fusion + Nemotron20': 17}
- Neutralizing antibody responses to SARS-CoV-2 in a COVID-19 recovered patient cohort and their implications (uifnjio5), judgment 2; MiniLM rank 19, fusion rank 35, final ranks {'60% MiniLM /40% BM25 + Haiku20': 35, 'MiniLM + Haiku20': 5, '60/40 fusion alone': 35, 'MiniLM alone': 19, 'Ettin fusion + Nemotron20': 24}

## Practical interpretation

The new fusion+Haiku version scored0.8606 vs0.8763 for raw MiniLM+Haiku. It improved13 queries, tied15 and regressed22; MRR declined0.9800→0.9700. Recall@100 remains0.1230. All50 outputs were valid first attempts with no retry/fallback, so output failures do not explain this difference. Top20 membership changed for every query.

Helpful example: query9 (Canada). “Canada needs to rapidly escalate public health interventions for its COVID-19 mitigation strategies” has supplied grade2. MiniLM ranked it28, fusion brought it to11, and Haiku placed it4. The old raw-MiniLM/Haiku route could not inspect it and left it28. Query nDCG0.5389→0.7581.

Harmful example: query49 (immunity after recovery). “Neutralizing antibody responses to SARS-CoV-2 in a COVID-19 recovered patient cohort and their implications” has supplied grade2. MiniLM ranked it19, but fusion displaced it to35, excluding it from Haiku. It remained35, whereas the old Haiku route placed it5. Query nDCG0.9653→0.7595. These examples illustrate candidate exposure, not a complete causal attribution of all ranking changes.

New mean complete latency5.069s vs historical4.677s; fusion itself averaged0.000359s (0.359ms). The approximately0.39s cross-session difference must not be attributed to fusion arithmetic: local MiniLM and provider timings also varied. New API estimate$0.0561256 vs previous$0.0537142, with543256 vs519142 input tokens and the same3600 output tokens.

Exploratory query-bootstrap95% interval for the new-old nDCG difference: [-0.03455,+0.00262], including zero. These reused and overlapping topics do not establish a general statistically confirmed winner. The measured result provides no reason to replace the currently preferred raw MiniLM+Haiku route. Existing Streamlit and versions remain unchanged.
