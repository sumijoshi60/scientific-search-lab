# Global fusion weights: fixed comparison

The best of the four declared settings was **60% MiniLM / 40% BM25**, with average nDCG@10 **0.7865**, versus **0.7796** for the current equal fusion. The gain is small (+0.0069), some queries worsen, and MRR@10 decreases. Neither 75% nor 90% MiniLM improves the overall average. The target above 0.90 is not reached.

The current 50/50 source, saved runs, index, model files and Streamlit defaults remain unchanged. This experiment adds a separate weighted module and four complete ranking files. All 50 BEIR TREC-COVID topics have already been reused; this is exploratory global selection, not a new held-out test.

## Fixed experiment

Used the same new multifield BM25 top 100, same pinned MiniLM model, same query texts and same supplied judgments. No new training, model downloads, candidate changes, query narratives, per-query weights or extra weight sweep were used.

The fixed global MiniLM shares were 50%, 60%, 75% and 90%. With share p, each paper receives:

```text
2 × (1 − p) / (60 + BM25 rank) + 2 × p / (60 + MiniLM rank)
```

The common factor 2 preserves the original 50/50 raw fusion scores exactly. It does not affect the ordering. Percentages describe voting influence, not probability that a paper is relevant. The control reproduced every ID, rank and score exactly on all 50 topics.

## Quality

| MiniLM influence | BM25 influence | nDCG@10 | Difference vs equal | Recall@100 | MRR@10 | Queries improved / tied / worse |
|---:|---:|---:|---:|---:|---:|---|
| 50% | 50% | 0.7796 | +0.0000 | 0.1230 | 0.9567 | 0 / 50 / 0 |
| 60% | 40% | 0.7865 | +0.0069 | 0.1230 | 0.9433 | 20 / 14 / 16 |
| 75% | 25% | 0.7793 | -0.0003 | 0.1230 | 0.9150 | 21 / 12 / 17 |
| 90% | 10% | 0.7670 | -0.0125 | 0.1230 | 0.8907 | 19 / 8 / 23 |

Recall@100 stays at 0.1230 because the same 100 candidates remain in every ranking. The 60/40 setting lowers MRR because the first judged-relevant result moves from rank 1 to 2 on Canada (query 9), and from rank 2 to 3 on outside-the-body survival (query 15). Its improvement in graded top-10 ordering does not mean the first relevant result improves everywhere.

The unadjusted paired-query 95% bootstrap interval for the 60/40 nDCG difference is **−0.0067 to +0.0221**. It includes zero. Winner selection uses the same reused topics, and related topics are not independent; the shared-paper graph forms a single connected group, so a cluster interval cannot be estimated. This is a modest observed improvement, not convincing independent evidence of a reliable gain.

## Real query trade-offs

These are post-hoc illustrations, including regressions and unresolved failures, not independent confirmation. Scores below are per-query nDCG@10.

| Query | Equal 50/50 | 60% MiniLM | 75% MiniLM | 90% MiniLM |
|---|---:|---:|---:|---:|
| 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible? | 0.5423 | 0.7520 | 0.7603 | 0.8705 |
| 18: what are the best masks for preventing infection by Covid-19? | 0.7533 | 0.8340 | 0.8740 | 0.8876 |
| 9: how has COVID-19 affected Canada | 0.5090 | 0.3888 | 0.2973 | 0.1884 |
| 8: how has lack of testing availability led to underreporting of true incidence of Covid-19? | 0.8268 | 0.7606 | 0.6937 | 0.6871 |
| 46: what evidence is there for dexamethasone as a treatment for COVID-19? | 0.8438 | 0.7789 | 0.6641 | 0.4210 |
| 12: what are best practices in hospitals and at home in maintaining quarantine? | 0.2965 | 0.2985 | 0.3443 | 0.2135 |
| 15: how long can the coronavirus live outside the body | 0.2187 | 0.2211 | 0.2107 | 0.1877 |

- **Cross-immunity improves:** grade-2 “Cross-immunity between respiratory coronaviruses may limit COVID-19 fatalities” (01q4pu9k) rises from rank 9 to 3 at 60/40. However, the grade-0 renal-transplant case report remains rank 2. The failure is reduced, not eliminated.
- **Masks improve:** the grade-2 review record j0lpy07l rises from rank 3 to 2 while the grade-1 counterpart kshjqsdj moves from 2 to 3. Other top-10 movements contribute to the metric change.
- **Canada worsens:** grade-0 “Has the COVID-19 Pandemic Affected MPs’ Representational Activities?” (u8hogdyf) rises from 2 to 1, pushing the grade-2 “COVID-19 in Canada: Predictions for the future and control lessons from Asia” (ieobv7q8) from 1 to 2. More neural influence can reinforce a mismatch with the benchmark’s health-outcome intent.
- **Dexamethasone worsens:** grade-0 hydroxychloroquine evidence paper 9eo0leey rises from rank 5 to 3, while grade-2 dexamethasone preliminary-report paper ocguwlam drops from rank 3 to 5.
- **Underreporting worsens:** nDCG drops even though its first three results are unchanged; movements farther down the top 10 matter too.
- **Quarantine and survival barely change:** their wrong first results remain first at 60/40. Weights cannot introduce missing papers or fix every shared model mistake.

Higher MiniLM influence helps some of the original regressions but eventually sacrifices useful BM25 evidence elsewhere. There is no query-specific winner selection in the implemented system.

## Latency

The models and candidate count do the same work at every weight. Fusion is a short calculation after MiniLM. We measured 50 fresh warmed upstream requests once and applied all four weights to each result. A per-weight total is the measured common retrieval + PostgreSQL + IPC + MiniLM duration plus that weight’s measured fusion duration. These are **shared-stage critical-path estimates**, not four separate 50-request runs. Loading, practice searches and browser rendering are excluded.

| MiniLM share | Median request estimate s | p95 s | Maximum s | Estimates over 1.5 s | Cached fusion median ms |
|---:|---:|---:|---:|---:|---:|
| 50% | 1.495 | 1.688 | 1.734 | 23/50 | 0.0577 |
| 60% | 1.495 | 1.688 | 1.734 | 23/50 | 0.0577 |
| 75% | 1.495 | 1.688 | 1.734 | 23/50 | 0.0579 |
| 90% | 1.495 | 1.688 | 1.734 | 23/50 | 0.0582 |

Repeated cached fusion timing used 20 rotated/interleaved passes over the 50 candidate lists (1000 samples per weight). Fusion including result construction takes about **0.058 milliseconds** at every weight. Tiny timing differences are not meaningful speed gains.

Ten additional standalone full wrapper requests checked the original and selected setting on five fixed topics (1, 12, 25, 38, 50), alternating their execution order. Their measured medians were:

| Standalone setting | Sample size | Median s | p95 s | Maximum s |
|---|---:|---:|---:|---:|
| 50% MiniLM | 5 | 1.435 | 1.565 | 1.584 |
| 60% MiniLM | 5 | 1.428 | 1.540 | 1.552 |

This confirms no material latency change from weighting. Five requests per setting are only corroboration, not a separate large latency study. The earlier 2.19-second median was from another run; the faster times observed for both control and weighted fusion here must not be attributed to this weighting change. With 23/50 fresh estimates above 1.5 seconds, the pipeline does not consistently meet that goal.

## Correctness and preservation

- All 50 query metrics use the established ir_measures providers and direct arithmetic cross-checks.
- The 50/50 control reproduces all saved ranks and scores exactly.
- Fresh neural results match the saved top-100 IDs, order and scores on all 50 queries, maximum score difference 0.
- All 200 fresh weighted rankings (50 queries × 4 weights) match their saved IDs, order and scores, maximum difference 0. The 10 standalone wrapper requests match as well.
- Three unit tests passed: independent weighted arithmetic/tie behavior, candidate/parameter validation, and reconstruction from reranker lexical provenance without mutating the source.
- All 173 pre-existing files captured at the start of this experiment are unchanged, including the current app and model source, all previous quality results and the large new lexical index.

## What to use next

Keep 60/40 as a separate small-gain experiment; it is the observed nDCG winner in this fixed comparison. Do not describe it as uniformly better or statistically confirmed. No Streamlit default was promoted. The earlier new BM25 + TinyBERT remains the previously measured faster option; this experiment does not reduce neural computation.

To try the separate weighted engine from the repository root with the project PostgreSQL service running:

```sh
SciFact/.venv/bin/python TREC-COVID/search_weighted_quality.py "will SARS-CoV2 infected people develop immunity? Is cross protection possible?" --minilm-percent 60
```

The one-shot command includes cold preparation. It does not represent the warmed latency table. MiniLM uses the existing MPS setup on this Mac. The wrapper is a serial experiment, not a concurrent production web service.

Evidence: protocol.json fixes the four weights; comparison.json contains all aggregate metrics and intervals; minilm_*/evaluation.json contains per-query metrics; minilm_*/rankings.tsv saves all 100 results per query; latency.json contains per-query common and fusion timings plus the standalone checks; fusion_microbenchmark.json contains repeated cached timing; examples.json records concrete rank movements; preservation.json and source_manifest.json record artifact checks.
