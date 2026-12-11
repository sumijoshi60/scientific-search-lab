# BM25 + Ettin: fixed global rank-fusion comparison

**75% Ettin /25% BM25 gave the highest observed nDCG@10: 0.8180**, versus 0.8151 for Ettin alone and 0.7865 for the best saved MiniLM fusion. The gain over Ettin alone is tiny (+0.0029), with mixed query outcomes and a paired-bootstrap interval that includes zero. The above-0.90 goal is not reached.

60% Ettin /40% BM25 had the strongest MRR@10 (0.9767), but slightly lower nDCG (0.8120). Equal fusion lowered nDCG relative to Ettin alone. No single weight wins every topic or metric.

## Fixed scope and mechanism

Compared three declared global Ettin weights (50%, 60%, 75%), each applied to all 50 reused TREC-COVID query texts. The same 100 papers per query come from the unchanged new multifield BM25 index built on the full 171,332-paper PostgreSQL corpus. No training, candidate changes, per-query weights, added query terms or extra adaptive sweep were used.

The score combines **rank positions**, not raw neural/BM25 scores:

```text
score = 2 × (1 − Ettin_share) / (60 + BM25_rank)
      + 2 × Ettin_share / (60 + Ettin_rank)
```

The factor 2 is a common scale matching prior RRF conventions and does not affect ordering. At75%, Ettin gets three times BM25’s voting weight. These percentages are influence weights, not relevance probabilities. A paper consistently high in both rankings can pass one favored strongly by only one ranker.

Quality initially used the existing frozen Ettin rankings, since changing a global fusion weight requires no new model inference. Fresh complete search runs later reproduced the selected fusion and both controls exactly, including IDs, ordering and scores.

## Quality on all 50 topics

The established ir_measures providers compute nDCG@10, Recall@100 and MRR@10, with a direct-arithmetic cross-check on every query. Supplied grades0/1/2, linear nDCG gain and log2 discount match earlier runs. The two -1 sentinel judgments are excluded consistently.

| Version | Average nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Best MiniLM fusion (60% MiniLM /40% BM25) | 0.7865 | 0.1230 | 0.9433 |
| Ettin alone | 0.8151 | 0.1230 | 0.9373 |
| 50% Ettin /50% BM25 | 0.7915 | 0.1230 | 0.9667 |
| 60% Ettin /40% BM25 | 0.8120 | 0.1230 | 0.9767 |
| 75% Ettin /25% BM25 | 0.8180 | 0.1230 | 0.9500 |

Recall is unchanged because every version retains exactly the same 100 candidates. The fusion changes order rather than paper coverage. For the nDCG objective75/25 is the observed winner; for putting the first judged-relevant result as high as possible60/40 has the strongest aggregate reciprocal rank.

| Ettin fusion | nDCG difference vs Ettin alone | Queries better /tied /worse | Query-bootstrap95% interval |
|---|---:|---|---|
| 50% Ettin | -0.0236 | 20 /5 /25 | -0.0614 to +0.0122 |
| 60% Ettin | -0.0031 | 21 /4 /25 | -0.0319 to +0.0263 |
| 75% Ettin | +0.0029 | 21 /12 /17 | -0.0148 to +0.0205 |

Compared with the best MiniLM fusion,75/25 improved 29 queries, tied 9 and worsened 12; mean difference +0.0315, query-bootstrap interval +0.0032 to +0.0599.

The75/25 interval versus Ettin alone includes zero. These intervals are exploratory, unadjusted for selection and assume resampling independence. All50 topics have already been repeatedly used, including choosing this global winner. Shared-paper clusters form one connected group, so a separate cluster interval cannot be estimated. This is not an independent final test or proof of a reliable improvement over Ettin alone.

## Latency

Three independent serial fresh50-query runs measured Ettin alone, the selected75/25 Ettin fusion and the best MiniLM fusion. Complete request time includes BM25 retrieval, PostgreSQL paper lookup, IPC, reranking and fusion where used. Two synthetic warmups precede each run. Preparation and browser rendering are excluded. Only one neural model is loaded at a time.

| Route | Median s | Mean s | p95 s | Maximum s | Requests over 1.5 s | Preparation s |
|---|---:|---:|---:|---:|---:|---:|
| Best MiniLM fusion (60% MiniLM /40% BM25) | 1.499 | 1.502 | 1.674 | 1.711 | 24/50 | 7.74 |
| Ettin alone | 1.717 | 1.724 | 1.923 | 2.022 | 48/50 | 9.02 |
| 75% Ettin /25% BM25 | 1.725 | 1.726 | 1.941 | 2.026 | 49/50 | 8.34 |

Both Ettin versions take about **1.72 s median**. Fusion does not run another neural model, search the corpus again, or add another candidate pool; it reuses BM25’s existing ranks after Ettin. The roughly7 ms median gap in these separate runs is not a demonstrated algorithmic slowdown. Thermal/background variation remains possible in a local sequential benchmark. The75/25 route exceeds1.5 s on49/50 requests, so this does not solve the response-time goal.

Cached fusion-only timing used20 rotated passes over all 50 saved candidate lists, with1000 samples per weight. These timings include rank reconstruction and result construction, not retrieval or neural scoring.

| Ettin share | Median fusion ms | p95 ms |
|---|---:|---:|
| 50% | 0.0579 | 0.0666 |
| 60% | 0.0579 | 0.0666 |
| 75% | 0.0582 | 0.0665 |

The three fusion weights cost about **0.058 ms** each. Full search latency for50/50 and60/40 was not independently measured in this experiment; their fusion-stage costs are reported above, and their expensive upstream Ettin workload is unchanged. Do not label the microbenchmark as end-to-end latency.

## What improves and what worsens

The following examples were chosen after evaluation to illustrate trade-offs, not to create query-specific settings. Grade 2 is highly relevant, grade 1 partially relevant, grade 0 nonrelevant according to the supplied judgments. Unjudged papers remain a distinct category and earn no metric credit.

**Initial symptoms, query 26:0.7799 → 0.9306 with75/25.** “A case of COVID-19 patient with the diarrhea as initial symptom...” (1aqtqaod,grade 2) moves from Ettin rank 2 to fused rank 1. An unjudged symptom-review record (dgos3ugw) falls from1 to8. The resulting score matches the best MiniLM fusion on this query.

**Causes of death, query 4:0.5789 → 0.6999.** Grade 2 “Causes of Death and Comorbidities in Patients with COVID-19” (9yb9a9vz) moves from2 to1. Another grade 2 mortality-analysis paper (dtlwjndn) rises from9 to4, while a grade 0 deaths-analysis record drops from4 to10. However, a separate grade 0 “forgotten victims” paper rises from3 to2, so the correction is incomplete; the best MiniLM fusion remains higher at0.8293.

**Children’s health outcomes, query 47:1.0000 → 0.8604.** Ettin’s original ideal top10 is diluted by two grade 0 mental-health-priority records. Paper 5xbyqkpt has BM25 rank 12 and Ettin rank 14, and the fusion promotes it to7; a counterpart77fx5tty moves from Ettin18 to fused9. Agreement on moderately high positions can promote papers that the supplied judgments mark nonrelevant. The75/25 result still exceeds MiniLM fusion0.5176 on this topic.

**Underreporting, query 8:0.4031 → 0.5112 with75/25.** A grade 2 population-infection-rate paper (vq7k0gma) rises from12 to3, and a grade 2 underreported-deaths paper rises from13 to5. The first two results remain unjudged testing-news records. At60/40 the population-infection-rate paper rises to1 and the query score reaches0.7885, exceeding MiniLM fusion0.7606. However, using that weight globally worsens other topics. We did not select weights per query.

**Origin, query 1:0.6908 → 0.5047.** Two records carrying grade 2 in the supplied judgments drop from ranks 1 and3 to11 and14. These grades describe relevance to the benchmark topic, not the truth of a paper’s hypothesis. This is the largest75/25 nDCG regression versus Ettin alone.

**Dexamethasone, query 46:1.0000 → 0.9322.** Still strong, but the lexical vote disrupts an ideal top10 from Ettin. The best MiniLM fusion is lower at0.7789.

**Outside-the-body survival, query 15:0.2232 → 0.2820.** The first result becomes a partially relevant body-fluid paper rather than a geographic “outside Hubei” paper. Yet geographic mismatches and missing relevant candidates remain. Rank fusion cannot introduce the absent surface-survival papers.

### Illustration scores

| Query | Ettin alone |50% Ettin |60% Ettin |75% Ettin | Best MiniLM fusion |
|---|---:|---:|---:|---:|---:|
| 26: what are the initial symptoms of Covid-19? | 0.7799 | 0.8007 | 0.9306 | 0.9306 | 0.9306 |
| 34: What are the longer-term complications of those who recover from COVID-19? | 0.5115 | 0.6095 | 0.6499 | 0.6499 | 0.6121 |
| 4: what causes death from Covid-19? | 0.5789 | 0.6608 | 0.6980 | 0.6999 | 0.8293 |
| 1: what is the origin of COVID-19 | 0.6908 | 0.4961 | 0.5491 | 0.5047 | 0.5440 |
| 47: what are the health outcomes for children who contract COVID-19? | 1.0000 | 0.7730 | 0.8268 | 0.8604 | 0.5176 |
| 31: How does the coronavirus differ from seasonal flu? | 0.5878 | 0.4332 | 0.4485 | 0.4655 | 0.5252 |
| 8: how has lack of testing availability led to underreporting of true incidence of Covid-19? | 0.4031 | 0.8782 | 0.7885 | 0.5112 | 0.7606 |
| 15: how long can the coronavirus live outside the body | 0.2232 | 0.3039 | 0.2963 | 0.2820 | 0.2211 |
| 46: what evidence is there for dexamethasone as a treatment for COVID-19? | 1.0000 | 0.9241 | 0.9241 | 0.9322 | 0.7789 |
| 25: which biomarkers predict the severe clinical course of 2019-nCOV infection? | 1.0000 | 0.5638 | 0.7670 | 1.0000 | 0.6641 |
| 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible? | 0.8968 | 0.4973 | 0.7268 | 0.9243 | 0.7520 |
| 12: what are best practices in hospitals and at home in maintaining quarantine? | 0.4433 | 0.4253 | 0.3820 | 0.3855 | 0.2985 |

## Interpretation and preservation

75/25 is the observed nDCG winner among the fixed weights, but its average gain over Ettin alone is too small and uncertain to call a meaningful overall breakthrough.60/40 is useful as a separate option when first-relevant-result placement is the priority. Keep both experiments reviewable; no app defaults were promoted.

Quality and speed trade-offs remain:75/25 is higher than the best MiniLM fusion on average nDCG and MRR but is slower; versus Ettin alone it makes a small average quality change at essentially the same computational cost. All results remain exploratory on reused topics.

Verification:150 cached reconstructed rankings (50 queries×3weights) match saved expected IDs/order/scores. All150 complete live requests match their saved rankings and scores exactly. Candidate count remains100, with finite scores and preserved membership. The established metric calculations are cross-checked by direct arithmetic on all 50 queries. All279 protected pre-existing files remain unchanged, including apps, models, index and earlier results.

A separate serial CLI is available with project PostgreSQL running:

```sh
SciFact/.venv/bin/python TREC-COVID/search_ettin_fusion.py "what are the initial symptoms of Covid-19?" --ettin-percent 75
```

Choose 50, 60 or 75 to inspect a fixed global version. One-shot CLI timing includes cold preparation and is not comparable to the warmed table. Both existing Streamlit apps are unchanged.

Artifacts:protocol.json fixes the weights and timing plan; comparison.json contains all metrics and paired comparisons; ettin_*/ contains per-query evaluation JSON and full ranking TSVs; latency.json contains independent live timings; fusion_microbenchmark.json contains stage-only timing; examples.json records rank movements and judgments; verification.json and source_manifest.json record checks.
