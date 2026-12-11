# Full 50-query single-call Nemotron evaluation

**All 50 queries completed.** The original 19 query checkpoints and their requests/responses are byte-for-byte unchanged. Only queries 20–50 were requested after resumption. No paid calls, live app changes or model replacement occurred.

## Fixed method

Current best pipeline: live multifield BM25 retrieval and PostgreSQL paper fetch → Ettin-68M → fixed 75% Ettin / 25% BM25 fusion. Nemotron then reorders only its top 20 papers using original titles and available full abstracts. Keep ranks21–100 unchanged.

Fixed model: `nvidia/nemotron-3.5-super-vl:free`. One initial call per query; strict JSON schema plus application checks for complete unique ID membership; one corrective retry if output is invalid; original whole-query current-best ranking if the retry still fails. No output repair, query-dependent prompt, label-based selection, two-order fusion or extra stability calls in this run. No relevance judgments enter requests.

## Quality and paired live latency

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete s | Median s | p95 s | Maximum s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current best68M/BM25 fusion | 0.8336 | 0.1230 | 0.9517 | 5.677 | 6.019 | 7.775 | 8.334 |
| Current best + single-call Nemotron | 0.8902 | 0.1230 | 1.0000 | 7.351 | 7.286 | 9.456 | 11.372 |

Mean nDCG difference: **+0.0565**. Wins/ties/regressions: **32/12/6**. The exploratory paired-query 95% bootstrap interval is [+0.0359, +0.0781]. Above 0.90 reached: **False**.

Recall@100 is identical because all methods retain the same 100-paper candidates. Every completed query remains in the mean, including any fallback. Metrics use supplied graded0/1/2 linear gain/log2 discount for nDCG, positive relevance>=1 for Recall/MRR, and unjudged zero credit without claiming scientific irrelevance. Existing ir_measures providers agree with direct arithmetic for every query.

## Reliability and cost

Calls:50; initial invalid outputs:0; corrective retries:0; recovered:0; fallbacks:0. All calls reported zero cost, total **$0**. This does not prove a zero future failure rate or stable free-provider availability.

## Timing scope and sessions

The added Nemotron stage averaged **1.674s**. Each complete time is actual elapsed time from live retrieval through API validation/retry/fallback, with a paired baseline measured through the same underlying search. These are not sums of old baseline and new API sessions. Preparation, administrative quota checks and browser rendering are excluded. Future API/provider waits can vary.

| Session | UTC start | Completed query range | Baseline mean s | Added LLM mean s | Complete mean s |
|---|---|---|---:|---:|---:|
| 001 | 2026-11-26T16:54:29.170324+00:00 | 1–19 | 4.294 | 2.115 | 6.410 |
| 003 | 2026-11-27T05:11:25.192318+00:00 | 20–50 | 6.524 | 1.403 | 7.928 |

The free-quota split means machine/provider load differed across sessions. Use the matched baseline and per-session breakdown; do not attribute a slower current-best engine on one day to the LLM. No isolated attribution of device load, schema overhead or provider congestion was performed.

## Real gains and losses

Examples below were selected after evaluation to illustrate observed movements, not used to tune prompts or select outputs. Positions and supplied judgments explain metric differences, not internal model reasoning.

### Query 9: how has COVID-19 affected Canada

nDCG@10: 0.3788 → 0.6030 (+0.2242).

| Paper ID / title | Supplied grade | Previous rank | Nemotron rank |
|---|---|---:|---:|
| u8hogdyf — Has the COVID-19 Pandemic Affected MPs’ Representational Activities? | 0 | 1 | 8 |
| 54obt430 — Assessing the burden of COVID-19 in Canada | 2 | 2 | 1 |
| ieobv7q8 — COVID-19 in Canada: Predictions for the future and control lessons from Asia | 2 | 3 | 2 |
| vwwt70mo — Canada needs to rapidly escalate public health interventions for its COVID-19 mitigation strategies | 2 | 18 | 3 |
| lz0chxab — The impact of COVID‐19 on food retail and food service in Canada: Preliminary assessment | 0 | 4 | 17 |
| 9hbgn66l — Temporal estimates of case-fatality rate for COVID-19 outbreaks in Canada and the United States | 2 | 20 | 4 |
| kgifmjvb — Tracking the origin of early COVID-19 cases in Canada | 0 | 5 | 15 |
| 4v3d86h3 — Novel Coronavirus, Old Partisanship: COVID-19 Attitudes and Behaviours in the United States and Canada | 0 | 7 | 5 |

### Query 21: what are the mortality rates overall and in specific populations

nDCG@10: 0.7968 → 1.0000 (+0.2032).

| Paper ID / title | Supplied grade | Previous rank | Nemotron rank |
|---|---|---:|---:|
| f3eogz0n — Population-level COVID-19 mortality risk for non-elderly individuals overall and for non-elderly individuals without underlying diseases in pandemic epicenters | 2 | 1 | 1 |
| eet3v4cs — Global, regional, and national under-5 mortality, adult mortality, age-specific mortality, and life expectancy, 1970-2016: a systematic analysis for the Global Burden of Disease Study 2016. | 2 | 2 | 14 |
| 2cwvga0k — Population-level COVID-19 mortality risk for non-elderly individuals overall and for non-elderly individuals without underlying diseases in pandemic epicenters | 2 | 4 | 2 |
| lizwiate — Population-Level Mortality Rates from Novel Coronavirus (COVID-19) in South Korea | 2 | 3 | 3 |
| qzb8a22l — Belgian Covid-19 Mortality, Excess Deaths, Number of Deaths per Million, and Infection Fatality Rates (8 March - 9 May 2020) | 2 | 11 | 4 |
| cysj93kv — COVID-19 death rates by age and sex and the resulting mortality vulnerability of countries and regions in the world | 2 | 5 | 7 |
| ekxz577j — How Large Was the Mortality Increase Directly and Indirectly Caused by the COVID-19 Epidemic? An Analysis on All-Causes Mortality Data in Italy | 2 | 13 | 5 |

### Query 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible?

nDCG@10: 0.9306 → 0.8156 (-0.1150).

| Paper ID / title | Supplied grade | Previous rank | Nemotron rank |
|---|---|---:|---:|
| wfftfkam — COVID‐19 is milder in children possibly due to cross immunity | 2 | 1 | 9 |
| t3sjv4hv — SARS-CoV-2 infection protects against rechallenge in rhesus macaques | 1 | 14 | 1 |
| rs79r7kc — Protective immunity after COVID-19 has been questioned: What can we do without SARS-CoV-2-IgG detection? | 1 | 2 | 10 |
| car394ou — SARS-CoV-2 infection protects against rechallenge in rhesus macaques | 2 | 13 | 2 |
| rsz7ch2a — Protective immunity after COVID-19 has been questioned: what can we do without SARS-CoV-2-IgG detection? | 2 | 3 | 11 |
| 7jwhypgs — Cross-reactive neutralization of SARS-CoV-2 by serum antibodies from recovered SARS patients and immunized animals | 2 | 9 | 3 |
| 01q4pu9k — Cross-immunity between respiratory coronaviruses may limit COVID-19 fatalities | 2 | 4 | 4 |
| buwz6lu3 — Lack of cross-neutralization by SARS patient sera towards SARS-CoV-2 | 2 | 5 | 14 |
| ygwdldae — Immunization with the receptor–binding domain of SARS-CoV-2 elicits antibodies cross-neutralizing SARS-CoV-2 and SARS-CoV without antibody-dependent enhancement | 1 | 17 | 5 |

### Query 33: What vaccine candidates are being tested for Covid-19?

nDCG@10: 0.8339 → 0.8150 (-0.0189).

| Paper ID / title | Supplied grade | Previous rank | Nemotron rank |
|---|---|---:|---:|
| l9l6z1o0 — [At least 68 vaccine candidates under development]. | 2 | 1 | 1 |
| o8bkorjn — Vaccines for COVID-19: The current state of play | 2 | 2 | 2 |
| zwf26o63 — Another Set of Coronavirus Vaccine Candidates | 1 | 3 | 10 |
| ievuxa6k — Vaccines for COVID-19: the current state of play | 2 | 4 | 3 |
| z5q82rmp — Global efforts on vaccines for COVID-19: Since, sooner or later, we all will catch the coronavirus | 2 | 9 | 4 |
| zwsvlnwe — A single-dose live-attenuated YF17D-vectored SARS-CoV2 vaccine candidate | 1 | 5 | 11 |
| sdtiyrab — Global efforts on vaccines for COVID-19: Since, sooner or later, we all will catch the coronavirus. | 1 | 11 | 5 |

## Limits and preservation

All 50 topics have repeatedly been reused for exploration. Paired-query intervals are unadjusted for repeated experiments; shared-relevant-paper topics form one connected cluster, so a cluster interval is not estimable. This is not an independent final test or a guarantee of performance on fresh queries.

This full run evaluates only one fixed input order. The earlier pilot demonstrated order sensitivity; validation protects output membership, not relevance or order invariance. This experiment does not establish that position sensitivity has disappeared.

All protected existing files remain unchanged. The19 prior checkpoints, payloads and responses retained their original hashes; the prior19 attempt records were not altered and no new attempt targets a query below20. Request schemas, exact free-model identity, zero price cap, output validation and unchanged tail were independently checked. The key remains local, private and absent from artifacts. Full prompt payloads stay Git-ignored.

The existing app/defaults, country-search project, SciFact, indexes and saved search versions remain preserved. No new Streamlit option was enabled. Saved per-query checkpoints, raw responses, ranking TSVs, metrics, session timing and source/output hashes provide the reviewable result.
