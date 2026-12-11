# Haiku context/scope pilot: five reviewed queries

Only the system prompt changes. Saved MiniLM100 candidates, top20 input order/text, original query, opaque IDs, model/API parameters, validation, one retry and full-MiniLM fallback remain unchanged. A fresh production-prompt control is paired with the context variant; earlier saved rankings remain historical context. No BM25 or MiniLM scoring was repeated.

| Fresh arm | nDCG@10 | MRR@10 | Haiku mean | Haiku median | Haiku P95 | Estimated complete mean | API cost,5 queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.5443–0.5790 | 1.0000 | 2.226s | 1.524s | 4.397s | 5.269s | $0.0057716 |
| context | 0.6889–0.7375 | 0.9000 | 1.875s | 1.803s | 2.192s | 4.919s | $0.0059921 |

Shared-label context-minus-control nDCG bounds: +0.1416 to +0.1615; MRR bounds: -0.1000 to -0.1000.
Query classifications: {'context_win': 4, 'unresolved': 1}. Total usage-priced cost $0.0117637; 10 paid generations. Native request/session caps and the pilot's unreleased reservation cap remain enforced.

Conflict and wholly unjudged publication grades remain unknown0/1/2. Each publication earns credit once, and both arms use identical labels/IDCG pools. Score ranges are missing-grade completion bounds, not statistical confidence intervals. Recall@100 is unchanged because all100 candidate IDs/publications are identical.

The measured latency is the fresh Haiku stage, including free counting, validation, retry and fallback. Model-access preparation and separately measured checkpoint I/O are excluded. Complete-search times are estimates adding the same saved BM25/MiniLM local time; they are not fresh end-to-end measurements. Report both mean and median because five requests are sensitive to single network outliers.

Historical saved default nDCG@10: 0.6014. The fresh control can differ despite identical requests; this pilot has one generation per arm/query and does not isolate generative/service variability.

## Per-query outcomes

| ID | Question | Historical nDCG | Fresh control | Context | Shared-label nDCG difference |
|---|---|---:|---:|---:|---:|
| 21 | what are the mortality rates overall and in specific populations | 0.4194 | 0.4194 | 1.0000 | +0.5806 to +0.5806 |
| 50 | what is known about an mRNA vaccine for the SARS-CoV-2 virus? | 0.5383 | 0.5383 | 0.6115–0.6809 | +0.0731 to +0.1426 |
| 11 | what are the guidelines for triaging patients infected with coronavirus? | 0.6418 | 0.6470–0.7254 | 0.6628–0.7264 | +0.0010 to +0.0158 |
| 31 | How does the coronavirus differ from seasonal flu? | 0.6854 | 0.4268–0.5216 | 0.4163–0.5264 | -0.0105 to +0.0048 |
| 1 | what is the origin of COVID-19 | 0.7220 | 0.6902 | 0.7539 | +0.0636 to +0.0636 |

## Interpretation of this pilot

The strongest gain is the underspecified mortality question: COVID-19 dataset context changes its top10 from nDCG0.4194 to1.0000. The previously high-ranked historical childhood-mortality paper moves from4 to19; the COVID death-rate study moves from12 to6. Both grades are unchanged.

The mRNA-vaccine, triage and origin questions also have positive shared-label nDCG differences in this run. For flu comparison, the difference remains unresolved. The related flu-incidence trend paper (supplied grade0) becomes rank1 under context, while the direct comparative review (grade2) moves to rank2. Its reciprocal rank falls from1 to1/2, accounting for the five-query MRR decrease from1.0 to0.9.

The context arm is slower on 4/5 individual queries. Its median stage latency is higher even though its mean is lower. The baseline mortality call takes 5.100s, including 4.753s in the raw generation stage; the remaining control calls are approximately1.4–1.6s. This sample does not establish a speed improvement.

These observations support further controlled testing, not automatic promotion. The first-result regression and the selected development-query scope remain material limitations. The default prompt stays unchanged.


## Query 21: saved rank probes

| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |
|---|---:|---:|---:|---:|
| COVID-19 death rates by age and sex and the resulting mortality vulnerability of countries and regions in the world (cysj93kv), grade 2 | 3 | 12 | 12 | 6 |
| Trend analysis of mortality rates and causes of death in children under 5 years old in Beijing, China from 1992 to 2015 and forecast of mortality into the future: an entire population-based epidemiological study (464cqc16), grade 0 | 17 | 4 | 4 | 19 |

## Query 50: saved rank probes

| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |
|---|---:|---:|---:|---:|
| Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3), grade 2 | 3 | 5 | 5 | 5 |
| Development of an inactivated vaccine candidate for SARS-CoV-2 (f5s0ntps), grade 0 | 20 | 4 | 4 | 7 |

## Query 11: saved rank probes

| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |
|---|---:|---:|---:|---:|
| Policies and Guidelines for COVID-19 Preparedness: Experiences from the University of Washington (v9zrivd3), grade 2 | 20 | 20 | 20 | 20 |
| Indian resuscitation council (IRC) suggested guidelines for comprehensive cardiopulmonary life support (CCLS) for suspected or confirmed coronavirus disease (COVID-19) patient (0j3qaxg0), grade 0 | 12 | 3 | 3 | 4 |
| A Double Triage and Telemedicine Protocol to Optimize Infection Control in an Emergency Department in Taiwan During the COVID-19 Pandemic: Retrospective Feasibility Study (j1b1hk8t), grade 2 | 35 | 35 | 35 | 35 |

## Query 31: saved rank probes

| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |
|---|---:|---:|---:|---:|
| Comparative review of respiratory diseases caused by coronaviruses and influenza A viruses during epidemic season (gc3iq0wp), grade 2 | 18 | 14 | 15 | 2 |
| Does COVID-19 infection impact on the trend of seasonal influenza infection? 11 countries and regions, from 2014 to 2020 (l11puhp4), grade 0 | 1 | 7 | 5 | 1 |
| Relative disease burdens of COVID-19 and seasonal influenza in New York City, February 1 - April 18, 2020. (wtqwghon), grade 2 | 46 | 46 | 46 | 46 |

## Query 1: saved rank probes

| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |
|---|---:|---:|---:|---:|
| COVID-19: An Update on the Epidemiological, Genomic Origin, Phylogenetic study, India centric to Worldwide current status (zdv0ilti), grade 2 | 18 | 13 | 15 | 10 |
| Origin, Potential Therapeutic Targets and Treatment for Coronavirus Disease (COVID-19) (1c47w4q5), grade 1 | 10 | 4 | 3 | 4 |
| Origin and cross-species transmission of bat coronaviruses in China (8arwlhf0), grade 2 | 38 | 38 | 38 | 38 |

The context addition is generic: dataset disease context for underspecified questions, explicit requested subtype/method/population/outcome, actual comparison, and requested procedure/purpose. It contains no query examples, benchmark IDs, supplied narratives or judgment labels.

These are five previously selected weak development queries. Results are a pilot, not independent generalization evidence. A prompt-only change cannot recover a paper missing from BM25 candidates or excluded from MiniLM top20. The current Streamlit default and prompt were not promoted or changed.
