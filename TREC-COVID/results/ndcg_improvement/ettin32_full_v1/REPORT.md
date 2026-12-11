# Ettin-32M: full 50-query comparison

**Ettin produced the highest observed average nDCG@10 so far: 0.8151**, compared with 0.7865 for the best saved MiniLM/BM25 fusion and 0.7593 for standalone MiniLM. It is slower and has slightly lower MRR than the best fusion. The above-0.90 target was not reached.

All 50 TREC-COVID topics are previously reused exploratory queries. This is a full comparison on those topics, not a new held-out final test. No training, per-query rules, additional fusion weights or app promotion were performed.

## What was compared

Every route used the full 171,332-paper PostgreSQL-built corpus and the same new multifield BM25 top-100 candidate set. Query inputs were the original packaged text only. All papers, candidate IDs and query inputs were held fixed.

- **Ettin:** standalone Ettin-32M reranking, MPS, batch8, float32, SDPA, maximum512 combined tokens. Model revision b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd, using the resource-tested isolated environment.
- **MiniLM:** the unchanged original MiniLM-L6-v2 reranker on those 100 candidates, MPS, float32, batch16.
- **Best saved fusion:** unchanged 60% MiniLM /40% BM25 weighted reciprocal-rank fusion, k60, same candidates. This was the observed winner of the earlier fixed global-weight comparison.

Ettin alone was evaluated here. Ettin fused with BM25 has not been tested in this experiment. No original model, index, source, pilot result or saved comparison was overwritten.

## Quality

Values are macro averages over the same 50 queries, calculated with the established evaluation providers and independently checked by direct arithmetic. Supplied grades0/1/2 are used with linear gain and log2 rank discount for nDCG. Recall and reciprocal rank treat grades>=1 as relevant. The two -1 sentinel judgments are excluded consistently with prior runs.

| Version | Average nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| New BM25 + MiniLM | 0.7593 | 0.1230 | 0.8723 |
| Best saved 60% MiniLM /40% BM25 fusion | 0.7865 | 0.1230 | 0.9433 |
| New BM25 + Ettin-32M | 0.8151 | 0.1230 | 0.9373 |

Recall@100 remains exactly the same because none of these rerankers adds or removes candidates. The gain is in top-10 ordering, not candidate coverage. MRR is slightly worse than fusion, so the first judged-relevant paper is not uniformly earlier even when graded top-10 ordering improves.

| Ettin compared with | Mean nDCG difference | Queries better / tied / worse | Exploratory paired-query 95% interval |
|---|---:|---|---|
| New BM25 + MiniLM | +0.0558 | 27 / 9 / 14 | +0.0120 to +0.1033 |
| Best saved 60% MiniLM /40% BM25 fusion | +0.0286 | 28 / 6 / 16 | -0.0083 to +0.0663 |

The interval versus best fusion includes zero: the observed average improvement is promising but not independently confirmed. These bootstrap intervals are unadjusted, assume query resampling independence and do not account for all earlier model selection. The shared-paper graph has only one connected group, so an independent cluster interval is not estimable. The interval versus standalone MiniLM excludes zero under the query-bootstrap assumptions, which does not remove the reused-topic and dependence limitations.

## Complete warmed search latency

Each route made its own fresh 50-query serial run. All requests include actual BM25 retrieval, PostgreSQL paper lookup, model IPC and reranking, with fusion when applicable. These are direct complete-engine measurements, not sums of cached stage estimates. Two synthetic warmup searches preceded each run. No cached query answers were used. Model/index preparation and browser rendering are excluded from request time.

| Version | Median s | Mean s | p95 s | Maximum s | Requests above1.5s | Preparation s |
|---|---:|---:|---:|---:|---:|---:|
| New BM25 + MiniLM | 1.504 | 1.503 | 1.669 | 1.731 | 26/50 | 7.79 |
| Best saved 60% MiniLM /40% BM25 fusion | 1.495 | 1.499 | 1.688 | 1.731 | 24/50 | 7.72 |
| New BM25 + Ettin-32M | 1.743 | 1.735 | 1.917 | 2.034 | 48/50 | 10.39 |

Ettin costs about **0.25 seconds more at the median** than the saved fusion in this run, and 48/50 Ettin requests exceed 1.5 seconds. Its reranking-only median is 1.674 seconds; median retrieval/lookup is about0.064 seconds. The difference to full request time includes IPC, result handling and timing boundaries. The stage medians should not be treated as an exact per-query decomposition.

MiniLM and its fusion use essentially the same expensive neural work. Their roughly9-millisecond median difference is run variability, not a demonstrated speed advantage from fusion. All routes were measured sequentially to avoid loading both models together on an8-GB Mac. Thermal and background-process variation remain possible; this is a descriptive local benchmark rather than an SLA.

Ettin worker peak process RSS was about **577 MiB**, with observed MPS driver allocation about **1065 MiB (1.04 GiB)**. These overlapping unified-memory counters must not be added as independent total RAM. MPS peaks were observed after forwards; they are not continuous high-water marks. No resource guard was triggered. Current-route control memory was not newly profiled in this full run; matched control memory remains available in the separate pilot report.

## Real query improvements and regressions

Examples were selected after evaluation to show gains, losses and familiar difficult queries. They did not change the model or weights. A query score of1.0 means its returned top ten achieve the ideal discounted gain under the supplied judgments. It does not mean the model retrieved every relevant paper.

Strong improvements:

- **Children’s health outcomes, query47:** fusion0.5176 → Ettin1.0000. Grade-2 paper n0r2imd4, “Clinical characteristics of children with COVID-19: a rapid review and meta-analysis,” moves from fusion rank31 to Ettin rank1. Several other highly judged clinical-outcome papers move into the first five.
- **Severe-course biomarkers, query25:** fusion0.6641 → Ettin1.0000. Grade-2 “Prediction of the severity ... and its adverse clinical outcomes” (2bjn0fmr) moves from rank28 to1.
- **Dexamethasone, query46:** fusion0.7789 → Ettin1.0000. Grade-2 “Dexamethasone for COVID-19? Not so fast” (6q0y3ewu) moves from rank7 to1. “Effect of Dexamethasone in Hospitalized Patients ... Preliminary Report” (ocguwlam) moves from5 to3.
- **Cross-immunity, query3:** fusion0.7520 → Ettin0.8968. Highly judged cross-immunity/cross-neutralization papers occupy the first five positions.

These cases show the practical improvement: BM25 had already found the papers, and Ettin placed clinical evidence closer to the top. They do not expose the neural model’s internal reasoning or prove a general biomedical-specialist capability.

Important regressions:

- **Underreporting, query8:** fusion0.7606 → Ettin0.4031. The grade-2 paper “Evaluating the massive underreporting and undertesting...” (hnbatlj0) drops from rank1 to20. Four unjudged testing-related news records occupy Ettin’s first four positions; unjudged is not the same as known nonrelevant, but these entries earn no relevance credit in this evaluation.
- **Causes of death, query4:** fusion0.8293 → Ettin0.5789. Grade-0 “Deaths from Covid-19: Who are the forgotten victims?” (pn516wom) moves from rank10 to3; a separate grade-0 deaths-analysis record (o72xreym) rises from75 to4. These papers are related to death but do not earn credit for the specified topic.
- **Public datasets, query35:** fusion1.0000 → Ettin0.7763. A grade-0 paper evaluating commercial literature-search systems (cb57lo3o) rises from12 to3.

Unresolved issues:

- **Outside-the-body survival, query15:** fusion0.2211 → Ettin0.2232, essentially unchanged and still weak. Geographic “outside Hubei/China” papers remain near the top, and relevant candidate coverage is still limited. Changing the reranker cannot add the missing surface-survival papers.
- **Quarantine practices, query12:** improves from0.2985 to0.4433 but remains weak. Its first result is unjudged, and task/intent confusion persists.
- **Masks, query18:** Ettin0.8406 slightly exceeds best fusion0.8340 but is worse than standalone MiniLM0.9159. One overall winner does not win every topic.

### Per-query illustration table

| Query | MiniLM | Best fusion | Ettin |
|---|---:|---:|---:|
| 47: what are the health outcomes for children who contract COVID-19? | 0.5102 | 0.5176 | 1.0000 |
| 25: which biomarkers predict the severe clinical course of 2019-nCOV infection? | 0.8303 | 0.6641 | 1.0000 |
| 46: what evidence is there for dexamethasone as a treatment for COVID-19? | 0.3092 | 0.7789 | 1.0000 |
| 8: how has lack of testing availability led to underreporting of true incidence of Covid-19? | 0.5092 | 0.7606 | 0.4031 |
| 4: what causes death from Covid-19? | 0.9195 | 0.8293 | 0.5789 |
| 35: What new public datasets are available related to COVID-19? | 0.9306 | 1.0000 | 0.7763 |
| 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible? | 0.8705 | 0.7520 | 0.8968 |
| 9: how has COVID-19 affected Canada | 0.1546 | 0.3888 | 0.5101 |
| 12: what are best practices in hospitals and at home in maintaining quarantine? | 0.2068 | 0.2985 | 0.4433 |
| 15: how long can the coronavirus live outside the body | 0.1100 | 0.2211 | 0.2232 |
| 18: what are the best masks for preventing infection by Covid-19? | 0.9159 | 0.8340 | 0.8406 |

Complete rank movements and supplied grades for these illustrations are saved in examples.json.

## Verification, preservation and use

- Each route produced all50 rankings of100 unique candidates (15,000 total score rows), with finite scores and sequential ranks. Candidate membership matched the frozen BM25 pool.
- Both MiniLM and best-fusion controls reproduced their previously saved top100 IDs, order and scores exactly on all50 topics.
- Ettin reproduced the earlier five-topic MPS resource pilot exactly, including scores and top100 order, across both pilot repeats.
- Library metrics were checked against direct metric arithmetic on every query.
- All253 pre-existing protected files remained unchanged, including apps, source, old experiment results, model manifests and the lexical index. Existing downloaded model files were verified at worker initialization.

The result is a separate experimental route. The default Streamlit apps have not been changed. The current best observed nDCG option is standalone Ettin, with a measurable speed cost and some serious query regressions. The saved fusion remains faster and slightly better on MRR. No production-default recommendation should be based on average nDCG alone.

To try the separate serial engine from the repository root with project PostgreSQL running:

```sh
SciFact/.venv/bin/python TREC-COVID/search_ettin_quality.py "what are the health outcomes for children who contract COVID-19?"
```

One-shot execution includes cold preparation, unlike the warmed latency table. It requires the existing .venv-ettin32 overlay and pinned local model assets.

Artifacts: protocol.json fixes the experiment; ettin/, minilm/ and best_fusion/ contain complete ranking TSVs and per-query evaluation JSON; measurements.json records each fresh request time; comparison.json contains metrics, latency and paired comparisons; pilot_reproduction.json checks earlier pilot equivalence; verification.json records preservation checks; source_manifest.json pins the new source and results.
