# Haiku context prompt: all 50 original queries

The context prompt improves mean top-10 ranking quality in this run, but its paired MRR difference is nonpositive and most of its reliable gain comes from the five prompt-development queries. The other 45 do not establish a gain under unresolved grades. Keep the current default while retaining this as a separate experiment.

The exact context prompt from the five-query pilot is frozen. Only the system prompt changes between the fresh current-prompt control and experimental context arm. Saved early-unique MiniLM100 candidates, top20 text/order, original question, opaque IDs, model/API parameters, validation, one corrective retry and complete MiniLM fallback remain unchanged. Both prompts run on every query, in alternating order. BM25 and MiniLM scoring are not repeated.

| Fresh arm | nDCG@10 | MRR@10 | Haiku mean | Haiku median | Haiku P95 | Estimated complete mean | API cost, 50 queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.8103–0.8727 | 0.9567–0.9900 | 1.681s | 1.636s | 2.173s | 4.950s | $0.0560229 |
| context | 0.8249–0.8948 | 0.9233–0.9800 | 1.754s | 1.667s | 2.531s | 5.023s | $0.0582379 |

Exact shared-label context-minus-control nDCG difference: +0.0038 to +0.0329; MRR difference: -0.0433 to +0.0000.
nDCG query classifications: {'tie': 12, 'unresolved': 12, 'context_win': 18, 'baseline_win': 8}. Total usage-priced cost $0.1142608; 100 paid generations. Retries: baseline 0, context 0; fallbacks: baseline 0, context 0.

Recall@100 is identical: 0.1241–0.2001 (publication pool). Every arm retains the same 100 unique publication candidates and unchanged tail of 80. This experiment tests ordering within the original top 20, not improved candidate coverage.

## What the score ranges mean

All 2253 unknown query-publication labels remain unresolved. Each publication receives credit once. Agreeing supplied alias grades are used; all conflicts, including grade 1 versus 2, and wholly unjudged publications stay unknown (0/1/2). The same pool and ideal ranking policy apply to all arms. Ranges are exact possible-score bounds from missing labels, not confidence intervals. Paired differences use a shared assignment of those unknowns, not subtraction of separate marginal endpoints.

## Timing and cost

The measured time is the fresh Haiku stage, including free token counting, native validation and any retry/fallback. Model-access preparation and measured checkpoint I/O are excluded. Estimated complete times add the same saved local BM25/MiniLM time to each fresh stage; they are not fresh end-to-end Streamlit measurements. Context is slower on 28/50 paired calls. One sample per prompt/query does not separate service variability from prompt effects.

Costs are calculated from verified usage at the existing fixed-model rates, not a billing invoice. All generation attempts are counted. Native USD0.02 request and USD0.50 session caps remain unchanged. Three predefined20/20/10-query sessions preserve native reservation limits; task-wide verified cost plus held unresolved reservations never exceeds USD0.50. No automatic transport retries or paid warm-up calls are used.

## Previously reviewed five versus remaining 45

| Descriptive cohort | Queries | Current nDCG | Context nDCG | Paired nDCG difference | Paired MRR difference |
|---|---:|---:|---:|---:|---:|
| previous_five_prompt_development_queries | 5 | 0.5790–0.6126 | 0.6976–0.7115 | +0.0849 to +0.1325 | -0.1000 to -0.1000 |
| remaining_45_original_queries | 45 | 0.8360–0.9016 | 0.8390–0.9152 | -0.0052 to +0.0218 | -0.0370 to +0.0111 |

These are descriptive subsets of a reused benchmark, not a new blind test. The first five informed the prompt; the exact wording was frozen before this full run. No query is excluded from the primary50-query average.

Historical saved current-prompt nDCG@10: 0.8158–0.8771; MRR@10: 0.9667–1.0000. Fresh current-prompt rankings may differ despite identical requests. The contemporaneous fresh control is the primary comparison.

## Every query

| ID | Question | Historical nDCG | Fresh current | Context | Paired nDCG difference | Paired MRR difference |
|---|---|---:|---:|---:|---:|---:|
| 1 | what is the origin of COVID-19 | 0.7220 | 0.7220 | 0.7220 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 2 | how does the coronavirus respond to changes in the weather | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 3 | will SARS-CoV2 infected people develop immunity? Is cross protection possible? | 0.6600–0.9653 | 0.6734–0.9669 | 0.6281–1.0000 | -0.0453 to +0.0331 | +0.0000 to +0.0000 |
| 4 | what causes death from Covid-19? | 0.8196 | 0.8514 | 0.9182 | +0.0669 to +0.0669 | +0.0000 to +0.0000 |
| 5 | what drugs have been active against SARS-CoV or SARS-CoV-2 in animal studies? | 0.9302 | 0.9227 | 0.9277 | +0.0050 to +0.0050 | +0.0000 to +0.0000 |
| 6 | what types of rapid testing for Covid-19 have been developed? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 7 | are there serological tests that detect antibodies to coronavirus? | 0.8572 | 0.8522 | 0.8358 | -0.0164 to -0.0164 | +0.0000 to +0.0000 |
| 8 | how has lack of testing availability led to underreporting of true incidence of Covid-19? | 0.7883–0.9682 | 0.8354–0.9653 | 0.8334–0.9633 | -0.0020 to -0.0020 | +0.0000 to +0.0000 |
| 9 | how has COVID-19 affected Canada | 0.5389–0.6489 | 0.5389–0.6489 | 0.5389–0.6489 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 10 | has social distancing had an impact on slowing the spread of COVID-19? | 0.7878–0.9266 | 0.7878–0.9266 | 0.7137–0.9337 | -0.0741 to +0.0071 | -0.5000 to +0.0000 |
| 11 | what are the guidelines for triaging patients infected with coronavirus? | 0.6418 | 0.5541–0.6275 | 0.6667 | +0.0392 to +0.1126 | +0.0000 to +0.0000 |
| 12 | what are best practices in hospitals and at home in maintaining quarantine? | 0.4807–0.6286 | 0.3098–0.4682 | 0.2697–0.5482 | -0.0402 to +0.0799 | -0.1667 to +0.0000 |
| 13 | what are the transmission routes of coronavirus? | 0.8003–0.8787 | 0.8630–1.0000 | 0.7885–0.8669 | -0.1381 to -0.0694 | +0.0000 to +0.0000 |
| 14 | what evidence is there related to COVID-19 super spreaders | 0.9364 | 0.9364 | 1.0000 | +0.0636 to +0.0636 | +0.0000 to +0.0000 |
| 15 | how long can the coronavirus live outside the body | 0.2201–0.3301 | 0.2201–0.3301 | 0.1389–0.3590 | -0.0812 to +0.0288 | -0.5000 to +0.0000 |
| 16 | how long does coronavirus remain stable  on surfaces? | 0.8656 | 0.8623 | 0.9351 | +0.0727 to +0.0727 | +0.0000 to +0.0000 |
| 17 | are there any clinical trials available for the coronavirus | 0.8990–0.9653 | 0.8971–0.9633 | 0.9653 | +0.0020 to +0.0682 | +0.0000 to +0.0000 |
| 18 | what are the best masks for preventing infection by Covid-19? | 0.7799–1.0000 | 0.7799–1.0000 | 0.7468–0.9669 | -0.0331 to -0.0331 | +0.0000 to +0.0000 |
| 19 | what type of hand sanitizer is needed to destroy Covid-19? | 0.5576–0.6212 | 0.5541–0.6203 | 0.5561–0.6198 | -0.0006 to +0.0020 | +0.0000 to +0.0000 |
| 20 | are patients taking Angiotensin-converting enzyme inhibitors (ACE) at increased risk for COVID-19? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 21 | what are the mortality rates overall and in specific populations | 0.4194 | 0.6212 | 1.0000 | +0.3788 to +0.3788 | +0.0000 to +0.0000 |
| 22 | are cardiac complications likely in patients with COVID-19? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 23 | what kinds of complications related to COVID-19 are associated with hypertension? | 0.9682 | 0.8968 | 0.9633 | +0.0665 to +0.0665 | +0.0000 to +0.0000 |
| 24 | what kinds of complications related to COVID-19 are associated with diabetes | 0.9216–1.0000 | 0.9216–1.0000 | 1.0000 | +0.0000 to +0.0784 | +0.0000 to +0.0000 |
| 25 | which biomarkers predict the severe clinical course of 2019-nCOV infection? | 0.8249–0.9033 | 0.8213–0.8997 | 0.8069–0.9017 | -0.0144 to +0.0020 | +0.0000 to +0.0000 |
| 26 | what are the initial symptoms of Covid-19? | 1.0000 | 1.0000 | 0.9266–1.0000 | -0.0734 to +0.0000 | +0.0000 to +0.0000 |
| 27 | what is known about those infected with Covid-19 but are asymptomatic? | 0.9364–1.0000 | 1.0000 | 0.9364–1.0000 | -0.0636 to +0.0000 | +0.0000 to +0.0000 |
| 28 | what evidence is there for the value of hydroxychloroquine in treating Covid-19? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 29 | which SARS-CoV-2 proteins-human proteins interactions indicate potential for drug targets. Are there approved drugs that can be repurposed based on this information? | 0.7491–0.8880 | 0.6855–0.8244 | 0.8186–0.9574 | +0.1331 to +0.1331 | +0.0000 to +0.0000 |
| 30 | is remdesivir an effective treatment for COVID-19 | 0.9669 | 0.9633 | 0.9653 | +0.0020 to +0.0020 | +0.0000 to +0.0000 |
| 31 | How does the coronavirus differ from seasonal flu? | 0.6854 | 0.4593–0.5540 | 0.4387 | -0.1153 to -0.0205 | -0.5000 to -0.5000 |
| 32 | Does SARS-CoV-2 have any subtypes, and if so what are they? | 0.7663–0.9052 | 0.7663–0.9052 | 0.6817–0.8900 | -0.0847 to -0.0153 | +0.0000 to +0.0000 |
| 33 | What vaccine candidates are being tested for Covid-19? | 0.9608 | 0.8938–0.9574 | 0.9608 | +0.0034 to +0.0670 | +0.0000 to +0.0000 |
| 34 | What are the longer-term complications of those who recover from COVID-19? | 0.5278–0.8277 | 0.5205–0.7542 | 0.5245–0.8276 | +0.0039 to +0.0734 | +0.0000 to +0.0000 |
| 35 | What new public datasets are available related to COVID-19? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 36 | What is the protein structure of the SARS-CoV-2 spike? | 0.9351 | 0.9351 | 0.9322 | -0.0029 to -0.0029 | +0.0000 to +0.0000 |
| 37 | What is the result of phylogenetic analysis of SARS-CoV-2 genome sequence? | 0.9118 | 0.9243 | 0.9574 | +0.0331 to +0.0331 | +0.0000 to +0.0000 |
| 38 | What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases? | 0.8672–0.9335 | 0.8621–0.9315 | 0.9033–0.9669 | +0.0354 to +0.0412 | +0.0000 to +0.0000 |
| 39 | What is the mechanism of cytokine storm syndrome on the COVID-19? | 0.8972–0.9608 | 0.9633 | 0.9669 | +0.0036 to +0.0036 | +0.0000 to +0.0000 |
| 40 | What are the observed mutations in the SARS-CoV-2 genome and how often do the mutations occur? | 1.0000 | 0.9682 | 0.9682 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 41 | What are the impacts of COVID-19 among African-Americans that differ from the rest of the U.S. population? | 0.9574 | 0.9608 | 0.9633 | +0.0025 to +0.0025 | +0.0000 to +0.0000 |
| 42 | Does Vitamin D impact COVID-19 prevention and treatment? | 1.0000 | 1.0000 | 1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 43 | How has the COVID-19 pandemic impacted violence in society, including violent crimes? | 0.8643 | 0.8604 | 0.9337 | +0.0734 to +0.0734 | +0.0000 to +0.0000 |
| 44 | How much impact do masks have on preventing the spread of the COVID-19? | 0.9574 | 0.9574 | 0.9574 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 45 | How has the COVID-19 pandemic impacted mental health? | 0.3995–0.9103 | 0.3956–0.9024 | 0.3625–0.8693 | -0.1233 to +0.0571 | -0.5000 to +0.5000 |
| 46 | what evidence is there for dexamethasone as a treatment for COVID-19? | 0.7560 | 0.7560 | 0.7547–0.8209 | -0.0013 to +0.0649 | +0.0000 to +0.0000 |
| 47 | what are the health outcomes for children who contract COVID-19? | 0.8611–1.0000 | 0.8611–1.0000 | 0.8611–1.0000 | +0.0000 to +0.0000 | +0.0000 to +0.0000 |
| 48 | what are the benefits and risks of re-opening schools in the midst of the COVID-19 pandemic? | 0.9364–1.0000 | 0.9266–1.0000 | 0.9216–1.0000 | -0.0050 to +0.0000 | +0.0000 to +0.0000 |
| 49 | do individuals who recover from COVID-19 show sufficient immune response, including antibody levels and T-cell mediated immunity, to prevent re-infection? | 0.8971 | 0.8971 | 0.8939 | -0.0032 to -0.0032 | +0.0000 to +0.0000 |
| 50 | what is known about an mRNA vaccine for the SARS-CoV-2 virus? | 0.5383 | 0.5383 | 0.6603–0.7298 | +0.1220 to +0.1915 | +0.0000 to +0.0000 |

## Largest resolved gains and losses


### Gains

Query21: what are the mortality rates overall and in specific populations

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| Global, regional, and national under-5 mortality, adult mortality, age-specific mortality, and life expectancy, 1970-2016: a systematic analysis for the Global Burden of Disease Study 2016. (eet3v4cs) | 2 | 1 | 1 | 15 |
| Age-Specific Excess Mortality Patterns During the 1918–1920 Influenza Pandemic in Madrid, Spain (36fljyl2) | 0 | 4 | 3 | 14 |
| Global Mortality Impact of the 1957–1959 Influenza Pandemic (ao5676lc) | 0 | 2 | 2 | 13 |
| Estimating excess 1-year mortality associated with the COVID-19 pandemic according to underlying conditions and age: a population-based cohort study (ml4fpf2o) | 2 | 11 | 12 | 1 |
| Untangling factors associated with country-specific COVID-19 incidence, mortality and case fatality rates during the first quarter of 2020 (huyl21vz) | 2 | 9 | 19 | 9 |

Query29: which SARS-CoV-2 proteins-human proteins interactions indicate potential for drug targets. Are there approved drugs that can be repurposed based on this information?

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| The Landscape of Human Cancer Proteins Targeted by SARS-CoV-2 (2cvvkrx9) | 2 | 5 | 20 | 7 |
| Tackling SARS-CoV-2: proposed targets and repurposed drugs (4tis2he4) | 2 | 18 | 18 | 9 |
| COVID-19: Drug Targets and Potential Treatments (f6xhrpi8) | 2 | 11 | 17 | 8 |
| Prioritisation of Anti‐SARS‐Cov‐2 Drug Repurposing Opportunities Based on Plasma and Target Site Concentrations Derived from their Established Human Pharmacokinetics (6nvi63rq) | 1 | 19 | 15 | 19 |
| Targeting SARS-COV-2 non-structural protein 16: a virtual drug repurposing study (7wjd740p) | 0 | 7 | 10 | 14 |

Query50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| Development of an inactivated vaccine candidate for SARS-CoV-2 (f5s0ntps) | 0 | 20 | 4 | 14 |
| Vaccines for SARS-CoV-2: Lessons from Other Coronavirus Strains. (qu7ddcw9) | 1 | 17 | 12 | 6 |
| Vaccines for SARS-CoV-2: Lessons from Other Coronavirus Strains (ri91u0f1) | 1 | 19 | 13 | 7 |
| From SARS-CoV to SARS-CoV-2: safety and broad-spectrum are important for coronavirus vaccine development (8zzi6gu9) | 1 | 7 | 14 | 9 |
| SARS-CoV-2 transcriptome analysis and molecular cataloguing of immunodominant epitopes for multi-epitope based vaccine design (oiepgu0v) | 0 | 14 | 9 | 13 |


### Losses

Query13: what are the transmission routes of coronavirus?

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| A new transmission route for the propagation of the SARS-CoV-2 coronavirus (4ah705nc) | 1 | 9 | 18 | 2 |
| Transmission of SARS-CoV-2, Required Developments in Research and Associated Public Health Concerns (2e4gz2bo) | 2 | 8 | 5 | 11 |
| SARS‐CoV‐2 possible contamination of genital area: implications for sexual and vertical transmission routes (scptrala) | unknown | 5 | 10 | 16 |
| COVID-19: Transmission, prevention, and potential therapeutic opportunities (6jsbh5or) | 2 | 14 | 15 | 19 |
| Body fluids may contribute to human-to-human transmission of severe acute respiratory syndrome coronavirus 2: evidence and practical experience (0a5fccio) | 2 | 17 | 3 | 5 |

Query18: what are the best masks for preventing infection by Covid-19?

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| UNIVERSAL MASKING DURING COVID-19 PANDEMIC - CURRENT EVIDENCE AND CONTROVERSIES. (cvulb9t6) | 1 | 12 | 12 | 9 |
| Coronavirus infection prevention by wearing masks (q0ey3wib) | 1 | 7 | 13 | 16 |
| Decontamination of face masks with steam for mask reuse in fighting the pandemic COVID‐19: experimental supports (5fq150t1) | 2 | 18 | 10 | 12 |
| Selection of homemade mask materials for preventing transmission of COVID-19: a laboratory study (o5esfwf4) | 2 | 10 | 9 | 11 |
| Medical masks vs N95 respirators for preventing COVID‐19 in healthcare workers: A systematic review and meta‐analysis of randomized trials (1aqf98e0) | 2 | 6 | 4 | 3 |

Query31: How does the coronavirus differ from seasonal flu?

| Paper | Existing publication grade | MiniLM rank | Fresh current rank | Context rank |
|---|---:|---:|---:|---:|
| Comparative review of respiratory diseases caused by coronaviruses and influenza A viruses during epidemic season (gc3iq0wp) | 2 | 18 | 13 | 2 |
| Epidemiology and Clinical Symptoms Related to Seasonal Coronavirus Identified in Patients with Acute Respiratory Infections Consulting in Primary Care over Six Influenza Seasons (2014-2020) in France. (1n5ej08f) | unknown | 4 | 4 | 13 |
| Epidemiology of seasonal coronaviruses: Establishing the context for COVID-19 emergence (6tzx945b) | 2 | 9 | 3 | 12 |
| Seasonality of Coronavirus 229E, HKU1, NL63 and OC43 from 2014-2020 (clxza5zy) | 0 | 14 | 6 | 15 |
| Epidemiology of seasonal coronaviruses: Establishing the context for COVID-19 emergence (snp8o9fw) | 2 | 8 | 2 | 11 |


No production source, current default, original prompt, search setting, query, supplied judgment, conflict status or historical ranking was changed. Results are saved separately; this experiment does not automatically promote the context prompt.
