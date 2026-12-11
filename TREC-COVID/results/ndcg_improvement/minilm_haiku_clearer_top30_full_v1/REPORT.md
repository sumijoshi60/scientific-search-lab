# Clearer-prompt Haiku top30 vs top20: full50

All50 reused exploratory topics. Same clearer rubric except20→30 instruction; first20 paper texts/order/opaque IDs identical, add MiniLM ranks21–30. Unchanged model/API/output cap/retry/fallback policy, strict depth-specific permutation check. Top20 complete timing historical, top30 fresh; include token counter/retry/fallback, exclude loading/warmup/browser. Generative/provider variation remains. Token-priced estimates, invoice authoritative.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM + Haiku: clearer top30 | 0.8681 | 0.1230 | 0.9900 | 4.637 | 4.445 | 6.225 | $0.086343 |
| MiniLM + Haiku: clearer top20 | 0.8730 | 0.1230 | 1.0000 | 4.887 | 4.668 | 5.968 | $0.054944 |
| MiniLM alone | 0.7593 | 0.1230 | 0.8723 | 1.966 | 1.813 | 2.693 | $0.000000 |
| Ettin fusion + Nemotron20 | 0.8902 | 0.1230 | 1.0000 | 7.351 | 7.286 | 9.456 | $0.000000 |

| Version | Calls | Initially invalid queries | Invalid outputs total | Retries | Recovered | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM + Haiku: clearer top30 | 51 | 1 | 1 | 1 | 1 | 0 |
| MiniLM + Haiku: clearer top20 | 50 | 0 | 0 | 0 | 0 | 0 |

Top30 estimated cost $0.0863431, conservative cap $0.60. All invalid/retry/fallback costs and complete elapsed time remain included.

Same original multifield BM25 top100 and pinned MiniLM. Preserve MiniLM ranks31–100; Haiku can reorder exactly30 IDs. No rank repair, missing-ID appending, dropped failed queries, query rules or model/prompt tuning. After two invalid outputs retain the entire MiniLM100 ranking. Transport errors stop rather than silently repeat paid calls.

First20 temporary labels use the exact original queryID seed/shuffle. Additional10 IDs are shuffled separately without relabeling the first20. All original20 titles/abstracts/order and model settings are checked against the clearer top20 payload before paid generation. Only count wording, enum/depth validation, and10 extra papers change.

Grades are supplied judgments: graded nDCG, positive relevance>=1 for Recall/MRR; unjudged zero credit without establishing scientific irrelevance. Identical top100 candidate membership means Recall@100 cannot change. Library and independent arithmetic agree.

Latency includes live retrieval,MiniLM,API,counting,validation,retry/fallback and excludes preparation/browser. Historical controls and fresh trial are not paired-time benchmarks. Same modelID does not guarantee deterministic generation; no repeated contemporaneous top20 run. All topics reused,bootstrap intervals descriptive and unadjusted; one connected shared-paper cluster prevents independent cluster interval.

Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output for these short prompts. No caching. Provider billing authoritative; local hardware excluded. Saved free Nemotron cost0.

Top20 prompt,model,app,evaluations and all other existing versions are preserved. Streamlit stays top20; no automatic promotion.

## Top30 vs MiniLM + Haiku: clearer top20

Mean nDCG delta -0.0049; wins/ties/regressions 22/14/14.

## Top30 vs MiniLM alone

Mean nDCG delta +0.1088; wins/ties/regressions 31/8/11.

## Top30 vs Ettin fusion + Nemotron20

Mean nDCG delta -0.0221; wins/ties/regressions 15/12/23.

## Query 9: how has COVID-19 affected Canada

- MiniLM + Haiku: clearer top30: nDCG@10 0.8900
- MiniLM + Haiku: clearer top20: nDCG@10 0.6173
- MiniLM alone: nDCG@10 0.1546
- Ettin fusion + Nemotron20: nDCG@10 0.6030

- Estimation of COVID-19-induced depletion of hospital resources in Ontario, Canada (h6g65f9w), judgment 1, MiniLM rank 11, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 1, 'MiniLM + Haiku: clearer top20': 1, 'MiniLM alone': 11, 'Ettin fusion + Nemotron20': 35}
- Estimation of COVID-19-induced depletion of hospital resources in Ontario, Canada. (gpxxdebo), judgment 2, MiniLM rank 14, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 2, 'MiniLM + Haiku: clearer top20': 3, 'MiniLM alone': 14, 'Ettin fusion + Nemotron20': 40}
- Potential magnitude of COVID-19-induced healthcare resource depletion in Ontario, Canada (u2upcaod), judgment 2, MiniLM rank 12, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 3, 'MiniLM + Haiku: clearer top20': 2, 'MiniLM alone': 12, 'Ettin fusion + Nemotron20': 30}
- Projecting demand for critical care beds during COVID-19 outbreaks in Canada (ezirpmbd), judgment 2, MiniLM rank 25, new candidate True; ranks {'MiniLM + Haiku: clearer top30': 4, 'MiniLM + Haiku: clearer top20': 25, 'MiniLM alone': 25, 'Ettin fusion + Nemotron20': 39}
- Projecting demand for critical care beds during COVID-19 outbreaks in Canada. (9ffvdgon), judgment 2, MiniLM rank 26, new candidate True; ranks {'MiniLM + Haiku: clearer top30': 5, 'MiniLM + Haiku: clearer top20': 26, 'MiniLM alone': 26, 'Ettin fusion + Nemotron20': 41}
- COVID-19 in Canada: Predictions for the future and control lessons from Asia (ieobv7q8), judgment 2, MiniLM rank 5, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 10, 'MiniLM + Haiku: clearer top20': 4, 'MiniLM alone': 5, 'Ettin fusion + Nemotron20': 2}
- Assessing the burden of COVID-19 in Canada (54obt430), judgment 2, MiniLM rank 8, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 7, 'MiniLM + Haiku: clearer top20': 5, 'MiniLM alone': 8, 'Ettin fusion + Nemotron20': 1}

## Query 46: what evidence is there for dexamethasone as a treatment for COVID-19?

- MiniLM + Haiku: clearer top30: nDCG@10 1.0000
- MiniLM + Haiku: clearer top20: nDCG@10 0.8354
- MiniLM alone: nDCG@10 0.3092
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- Effect of Dexamethasone in Hospitalized Patients with COVID-19: Preliminary Report (ocguwlam), judgment 2, MiniLM rank 18, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 1, 'MiniLM + Haiku: clearer top20': 1, 'MiniLM alone': 18, 'Ettin fusion + Nemotron20': 1}
- Short-Term Dexamethasone in Sars-CoV-2 Patients. (ztd7awzv), judgment 2, MiniLM rank 3, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 2, 'MiniLM + Haiku: clearer top20': 2, 'MiniLM alone': 3, 'Ettin fusion + Nemotron20': 8}
- Short-Term Dexamethasone in Sars-CoV-2 Patients (fqh77aaa), judgment 2, MiniLM rank 7, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 3, 'MiniLM + Haiku: clearer top20': 3, 'MiniLM alone': 7, 'Ettin fusion + Nemotron20': 7}
- Dexamethasone for COVID-19? Not so fast (6q0y3ewu), judgment 2, MiniLM rank 22, new candidate True; ranks {'MiniLM + Haiku: clearer top30': 4, 'MiniLM + Haiku: clearer top20': 22, 'MiniLM alone': 22, 'Ettin fusion + Nemotron20': 10}
- Dexamethasone for COVID-19? Not so fast. (br3ahtf7), judgment 2, MiniLM rank 29, new candidate True; ranks {'MiniLM + Haiku: clearer top30': 5, 'MiniLM + Haiku: clearer top20': 29, 'MiniLM alone': 29, 'Ettin fusion + Nemotron20': 11}
- A critical evaluation of glucocorticoids in the treatment of severe COVID-19 (m2b836k8), judgment 2, MiniLM rank 6, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 6, 'MiniLM + Haiku: clearer top20': 4, 'MiniLM alone': 6, 'Ettin fusion + Nemotron20': 4}
- Role of corticosteroid in the management of COVID-19: A systemic review and a Clinician’s perspective (zi86r481), judgment 2, MiniLM rank 15, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 8, 'MiniLM + Haiku: clearer top20': 5, 'MiniLM alone': 15, 'Ettin fusion + Nemotron20': 3}

## Query 21: what are the mortality rates overall and in specific populations

- MiniLM + Haiku: clearer top30: nDCG@10 0.5712
- MiniLM + Haiku: clearer top20: nDCG@10 1.0000
- MiniLM alone: nDCG@10 0.6028
- Ettin fusion + Nemotron20: nDCG@10 1.0000

- Global, regional, and national under-5 mortality, adult mortality, age-specific mortality, and life expectancy, 1970-2016: a systematic analysis for the Global Burden of Disease Study 2016. (eet3v4cs), judgment 2, MiniLM rank 1, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 1, 'MiniLM + Haiku: clearer top20': 1, 'MiniLM alone': 1, 'Ettin fusion + Nemotron20': 14}
- Global Mortality Impact of the 1957–1959 Influenza Pandemic (ao5676lc), judgment 0, MiniLM rank 2, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 2, 'MiniLM + Haiku: clearer top20': 14, 'MiniLM alone': 2, 'Ettin fusion + Nemotron20': 38}
- Age-Specific Excess Mortality Patterns During the 1918–1920 Influenza Pandemic in Madrid, Spain (36fljyl2), judgment 0, MiniLM rank 4, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 3, 'MiniLM + Haiku: clearer top20': 15, 'MiniLM alone': 4, 'Ettin fusion + Nemotron20': 16}
- Age- and Sex-Specific Risk Profiles and In-Hospital Mortality in 13,932 Spanish Stroke Patients. (8g3vfjka), judgment 0, MiniLM rank 5, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 4, 'MiniLM + Haiku: clearer top20': 11, 'MiniLM alone': 5, 'Ettin fusion + Nemotron20': 61}
- Trend analysis of mortality rates and causes of death in children under 5 years old in Beijing, China from 1992 to 2015 and forecast of mortality into the future: an entire population-based epidemiological study (464cqc16), judgment 0, MiniLM rank 17, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 5, 'MiniLM + Haiku: clearer top20': 12, 'MiniLM alone': 17, 'Ettin fusion + Nemotron20': 15}
- EXCESS MORTALITY FROM COVID-19. WEEKLY EXCESS DEATH RATES BY AGE AND SEX FOR SWEDEN. (0o3wjvpx), judgment 2, MiniLM rank 15, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 11, 'MiniLM + Haiku: clearer top20': 2, 'MiniLM alone': 15, 'Ettin fusion + Nemotron20': 8}
- How Large Was the Mortality Increase Directly and Indirectly Caused by the COVID-19 Epidemic? An Analysis on All-Causes Mortality Data in Italy (t9qdiz7n), judgment 2, MiniLM rank 19, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 13, 'MiniLM + Haiku: clearer top20': 3, 'MiniLM alone': 19, 'Ettin fusion + Nemotron20': 6}
- How Large Was the Mortality Increase Directly and Indirectly Caused by the COVID-19 Epidemic? An Analysis on All-Causes Mortality Data in Italy (ekxz577j), judgment 2, MiniLM rank 20, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 12, 'MiniLM + Haiku: clearer top20': 4, 'MiniLM alone': 20, 'Ettin fusion + Nemotron20': 5}
- Estimating excess 1-year mortality associated with the COVID-19 pandemic according to underlying conditions and age: a population-based cohort study (qsk9lmsc), judgment 2, MiniLM rank 10, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 6, 'MiniLM + Haiku: clearer top20': 5, 'MiniLM alone': 10, 'Ettin fusion + Nemotron20': 43}

## Query 11: what are the guidelines for triaging patients infected with coronavirus?

- MiniLM + Haiku: clearer top30: nDCG@10 0.5947
- MiniLM + Haiku: clearer top20: nDCG@10 0.8181
- MiniLM alone: nDCG@10 0.4498
- Ettin fusion + Nemotron20: nDCG@10 0.8581

- Adult ICU Triage During the Coronavirus Disease 2019 Pandemic: Who Will Live and Who Will Die? Recommendations to Improve Survival (mu0g857x), judgment 2, MiniLM rank 13, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 1, 'MiniLM + Haiku: clearer top20': 6, 'MiniLM alone': 13, 'Ettin fusion + Nemotron20': 7}
- Adult ICU Triage During the Coronavirus Disease 2019 Pandemic: Who Will Live and Who Will Die? Recommendations to Improve Survival (x0me00m0), judgment 2, MiniLM rank 12, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 2, 'MiniLM + Haiku: clearer top20': 7, 'MiniLM alone': 12, 'Ettin fusion + Nemotron20': 8}
- Cardiac Surgery During the Coronavirus Disease 2019 Pandemic: Perioperative Considerations and Triage Recommendations (2n3cdspj), judgment 0, MiniLM rank 19, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 3, 'MiniLM + Haiku: clearer top20': 5, 'MiniLM alone': 19, 'Ettin fusion + Nemotron20': 40}
- Triage Considerations for Patients Referred for Structural Heart Disease Intervention During the Coronavirus Disease 2019 (COVID-19) Pandemic: An ACC /SCAI Consensus Statement. (y50ou7gg), judgment 2, MiniLM rank 6, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 4, 'MiniLM + Haiku: clearer top20': 8, 'MiniLM alone': 6, 'Ettin fusion + Nemotron20': 12}
- Triage Considerations for Patients Referred for Structural Heart Disease Intervention During the Coronavirus Disease 2019 (COVID-19) Pandemic: An ACC /SCAI Consensus Statement (l8vkzbh0), judgment 1, MiniLM rank 7, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 5, 'MiniLM + Haiku: clearer top20': 9, 'MiniLM alone': 7, 'Ettin fusion + Nemotron20': 13}
- The role of triage in the prevention and control of COVID-19 (jv3xx09f), judgment 2, MiniLM rank 10, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 12, 'MiniLM + Haiku: clearer top20': 1, 'MiniLM alone': 10, 'Ettin fusion + Nemotron20': 4}
- The role of triage in the prevention and control of COVID-19 (4jag7lzb), judgment 2, MiniLM rank 11, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 13, 'MiniLM + Haiku: clearer top20': 2, 'MiniLM alone': 11, 'Ettin fusion + Nemotron20': 5}
- Simple, fast and affordable triaging pathway for COVID-19 (h1z8rg9p), judgment 2, MiniLM rank 3, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 10, 'MiniLM + Haiku: clearer top20': 3, 'MiniLM alone': 3, 'Ettin fusion + Nemotron20': 2}
- Simple, fast and affordable triaging pathway for COVID-19. (ba5x3ysq), judgment 2, MiniLM rank 4, new candidate False; ranks {'MiniLM + Haiku: clearer top30': 11, 'MiniLM + Haiku: clearer top20': 4, 'MiniLM alone': 4, 'Ettin fusion + Nemotron20': 3}

## Practical interpretation

Top30 scored0.8681 vs0.8730 nDCG,MRR0.99 vs1.00,Recall0.1230 unchanged. It improved22 queries,tied14 and regressed14; the larger losses outweigh more numerous small wins. Exploratory query-bootstrap95% interval for the mean nDCG difference [-0.03386,+0.02228] includes zero, so this is not strong evidence of a general quality difference.

Useful new exposure: Canada query9, “Projecting demand for critical care beds during COVID-19 outbreaks in Canada” moved from MiniLM rank25 (unseen by top20 Haiku) to final rank4; its counterpart at26 moved to5. nDCG0.6173→0.8900. Dexamethasone query46 also improved0.8354→1.0000 by accessing relevant papers at22 and29.

Large regression: mortality query21 fell1.0000→0.5712. Several papers judged0, already within the original20, moved from low positions into ranks2–5. This shows that adding candidates can change the ordering of papers the model already saw. It is not proof that newly added papers alone caused every change. Surface-survival query15 first relevant rank1 became2, explaining MRR1.00→0.99.

Output reliability: one initial invalid dexamethasone response, recovered on its single corrective retry; zero fallbacks. Both attempts completed normally, so this was not output-token truncation. Exact missing/duplicate counts are in retry_audit.json. Include all51 calls and retry latency in averages.

Observed complete mean4.637s vs historical4.887s is not evidence that30 candidates are faster. Local MiniLM mean was1.966s vs2.511s in the old session; the added Haiku/check stage grew2.370s→2.664s. Complete p95 grew5.968s→6.225s. API cost grew$0.0549442→$0.0863431, approximately57% more. Costs include retries.

Recommendation: keep clearer top20 as the current practical version. The top30 run is saved separately, but does not demonstrate an overall nDCG/MRR gain to justify higher API cost. Streamlit remains unchanged.
