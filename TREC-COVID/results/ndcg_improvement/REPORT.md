# TREC-COVID: bounded nDCG@10 improvement experiments

Target: above 0.90 (9/10). **Not reached.** Best actual mean nDCG@10: **0.7796**, versus the previous hybrid + TinyBERT **0.6841**. The practical fast option is new BM25 + the existing TinyBERT: **0.7437**, with **0.517 s median** complete warmed engine latency.

These are exploratory comparisons on all 50 previously reused BEIR topics, using supplied judgments and the full 171,332-paper corpus. Global model selection used these same topics. This is not a fresh held-out test, and the results are not comparable directly with the differently configured Kaggle leaderboard.

## Complete warmed request measurements

Times include retrieval, PostgreSQL paper lookup, IPC, reranking and fusion as applicable. They exclude loading, warm-up and browser rendering. Separate serial runs on this Mac; timing varies with machine load. No cached query answers were used.

| Version | nDCG@10 | Recall@100 | MRR@10 | Median s | p95 s | Maximum s | Requests over 1.5 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous hybrid + TinyBERT, unchanged control | 0.6841 | 0.0996 | 0.9567 | 0.716 | 1.400 | 2.623 | 3/50 |
| New BM25, separate title/abstract | 0.6951 | 0.1230 | 0.9333 | 0.061 | 0.083 | 0.141 | 0/50 |
| New BM25 + original TinyBERT | 0.7437 | 0.1230 | 0.9417 | 0.517 | 0.553 | 0.602 | 0/50 |
| New BM25 + MiniLM + rank fusion | 0.7796 | 0.1230 | 0.9567 | 2.189 | 3.398 | 3.648 | 50/50 |

Recommendation: retain the new BM25 + TinyBERT as the speed/quality candidate. All 50 requests were below 1.5 s in this run. The best-quality MiniLM fusion improves mean nDCG by 0.0955 over the previous combined pipeline, but all 50 requests exceeded 1.5 s. It is an experimental quality option, not a speed improvement. The live Streamlit apps and their defaults have not been changed.

## What changed

1. Built a separate lexical index directly from the verified PostgreSQL snapshot. Used fixed English stop-word filtering, stemming, positive BM25 IDF and length normalization. Title and abstract are scored separately with equal weights in the strongest lexical configuration. These changes together form a new recipe; this is not an exact Lucene/Pyserini reproduction.
2. Compared four fixed lexical recipes. Equal field weights beat doubling title weight. Separating fields improved nDCG from 0.6490 to 0.6951 at the same k1=0.9, b=0.4 settings.
3. Applied a pinned pretrained MiniLM-L6 cross-encoder to three fixed candidate pools of 100 papers. It reads the query alongside each paper title/abstract and scores their relationship. No model training or per-query rules were added.
4. Combined the new lexical ranking and MiniLM ranking with equal-weight reciprocal rank fusion: each paper receives 1/(60 + lexical rank) + 1/(60 + MiniLM rank). Both rankings cover the same 100 papers, so this changes their order rather than candidate membership.
5. Reused the original TinyBERT on the new lexical candidates. This was the strongest measured option within the existing latency goal. A final equal-weight three-way fusion with TinyBERT did not beat the two-way MiniLM fusion.

The lexical winner was selected using the reused topics, followed by the declared reranker comparisons. Results below include all completed configurations, including weaker ones.

## Every completed configuration

Stage times below are **not full request times**. Lexical rows measure scoring/top-1000 selection; neural rows measure reranking. The three-way time is only a sum of separately measured reranker stages, not a jointly timed request.

| Configuration | nDCG@10 | Recall@100 | MRR@10 | Median stage s |
|---|---:|---:|---:|---:|
| positive_flat_default | 0.6627 | 0.1268 | 0.9183 | 0.051 |
| positive_flat_shortnorm | 0.6490 | 0.1252 | 0.8967 | 0.051 |
| positive_multifield | 0.6951 | 0.1230 | 0.9333 | 0.052 |
| positive_titleboost | 0.6794 | 0.1144 | 0.9367 | 0.052 |
| minilm_current_hybrid100_mps | 0.7061 | 0.0996 | 0.8897 | 1.504 |
| minilm_new_hybrid100_mps | 0.7685 | 0.1160 | 0.8757 | 1.820 |
| minilm_new_lexical100_mps | 0.7593 | 0.1230 | 0.8723 | 2.190 |
| fusion_new_lexical_minilm | 0.7796 | 0.1230 | 0.9567 | 2.190 |
| fusion_threeway | 0.7771 | 0.1230 | 0.9283 | 2.666 |
| tinybert_new_lexical100_cpu | 0.7437 | 0.1230 | 0.9417 | 0.461 |

The stronger standalone cross-encoder can improve graded top-10 quality while lowering MRR: a partially relevant paper at rank 1 still earns full reciprocal-rank credit, whereas nDCG rewards placing highly relevant papers first. Rank fusion restored MRR to the previous pipeline level. Reranking a fixed set of 100 preserves Recall@100; its improvement here comes from the new candidate set.

## Real query illustrations

These examples were selected after evaluation to explain behavior; they are not independent evidence or a claim that every query improves. Grades are supplied judgments: 2 highly relevant, 1 partially relevant, 0 nonrelevant. Unjudged is distinct from a grade of 0 even though it earns no metric gain.

### Query 46: what evidence is there for dexamethasone as a treatment for COVID-19?

nDCG@10: previous 0.7884; new BM25 + TinyBERT 0.7802; MiniLM fusion 0.8438.

| Paper | Grade | Previous rank | New TinyBERT rank | MiniLM fusion rank |
|---|---:|---:|---:|---:|
| pec5ezyy: Routine antiemetic prophylaxis with dexamethasone during COVID-19: Should oncologists reconsider? | 2 | 1 | 1 | 24 |
| tw3luwll: The use of dexamethasone in the treatment of COVID-19 | 2 | 2 | >100 | >100 |
| 6q0y3ewu: Dexamethasone for COVID-19? Not so fast | 2 | 3 | 2 | 4 |
| br3ahtf7: Dexamethasone for COVID-19? Not so fast. | 2 | 4 | 3 | 8 |
| ztd7awzv: Short-Term Dexamethasone in Sars-CoV-2 Patients. | 2 | 8 | 8 | 1 |
| fqh77aaa: Short-Term Dexamethasone in Sars-CoV-2 Patients | 2 | 7 | 6 | 2 |
| ocguwlam: Effect of Dexamethasone in Hospitalized Patients with COVID-19: Preliminary Report | 2 | 31 | 31 | 3 |

### Query 8: how has lack of testing availability led to underreporting of true incidence of Covid-19?

nDCG@10: previous 0.4416; new BM25 + TinyBERT 0.3765; MiniLM fusion 0.8268.

| Paper | Grade | Previous rank | New TinyBERT rank | MiniLM fusion rank |
|---|---:|---:|---:|---:|
| 42efk4s5: Covid-19: Lack of testing led to patients being discharged to care homes with virus, say auditors | unjudged | 1 | 1 | 15 |
| 17pav1bg: Covid-19: Lack of testing led to patients being discharged to care homes with virus, say auditors. | unjudged | 2 | 2 | 13 |
| uzrxtgrg: The need for COVID-19 research in low- and middle-income countries | 1 | 3 | >100 | >100 |
| ckecol7i: Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters | 2 | 4 | 3 | 2 |
| hnbatlj0: Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters | 2 | 5 | 4 | 1 |
| kusqyumn: Underreporting of death by COVID-19 in Brazil's second most populous state | 2 | 23 | 21 | 3 |

### Query 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible?

nDCG@10: previous 0.8959; new BM25 + TinyBERT 0.8919; MiniLM fusion 0.5423.

| Paper | Grade | Previous rank | New TinyBERT rank | MiniLM fusion rank |
|---|---:|---:|---:|---:|
| wfftfkam: COVID‐19 is milder in children possibly due to cross immunity | 2 | 1 | 1 | 1 |
| 01q4pu9k: Cross-immunity between respiratory coronaviruses may limit COVID-19 fatalities | 2 | 2 | 2 | 9 |
| 8i1u1a9t: Lack of cross-neutralization by SARS patient sera towards SARS-CoV-2 | 2 | 3 | 3 | 21 |
| 2c4jk2ms: SARS Cov2 infection in a renal transplanted patients. A case report. | 0 | 33 | 16 | 2 |
| ygwdldae: Immunization with the receptor–binding domain of SARS-CoV-2 elicits antibodies cross-neutralizing SARS-CoV-2 and SARS-CoV without antibody-dependent enhancement | 1 | 39 | 19 | 3 |

For testing underreporting, the grade-2 paper about massive underreporting/undertesting moves from rank 4 to 2 with fusion. For cross-immunity (query 3), the fusion moves a grade-0 transplant case report from rank 33 to 2, and quality falls from 0.8959 to 0.5423. These rank movements are observations; they do not expose the neural model’s internal reasoning.

## Reliability and limits

- Metrics were recomputed using the established evaluation library and supplied qrels. Two sentinel -1 judgments are excluded consistently with the existing evaluator.
- Full live verification covered 50 queries each for three new engines: every returned top-100 ID, order and score matched the saved experimental runs exactly. Reloaded lexical results matched all 50 top-1000 rankings and scores exactly.
- Independent synthetic BM25 arithmetic checks passed (2 tests). The MiniLM batching/deduplication check passed (1 test), including reference-score agreement, duplicate IDs retained, long input handling and stable ties.
- Best fusion improved 35 queries, tied 2 and regressed on 13 versus the previous combined pipeline. Fast TinyBERT improved 27, tied 6 and regressed on 17.
- The paired query bootstrap interval for the best fusion’s mean nDCG difference is approximately +0.0482 to +0.1442. It is exploratory, unadjusted for model selection/multiple trials and assumes resampled topics are independent. Shared-paper groups form one connected group, so an independent cluster interval cannot be estimated. Do not present this as independent confirmation.
- Oracle candidate ordering reaches 0.9888 for the new lexical top 100, versus 0.9519 for the old hybrid top 100. This uses judgments only for a diagnostic ceiling and is **not a real search score**. The actual best model achieved 0.7796. A top-200 ceiling of 0.9927 offered little additional diagnostic headroom, so no top-200 inference trial was run.
- No evaluation judgments enter query-time retrieval, reranker inputs, or rank-fusion weights. No per-query manual fixes, label training or hidden query-specific cache was used.

## Model, resources and preservation

MiniLM: cross-encoder/ms-marco-MiniLM-L6-v2, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. Downloaded seven allowed official model/tokenizer files, about 87.6 MiB; no dependency installation. Safetensors are checked against the manifest. Official model reference: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 .

A fixed three-query resource pilot compared CPU and Apple MPS before batching optimization. CPU took 2.47–3.93 s and MPS 2.45–2.66 s for reranking 100. Their rankings matched on those three queries, with maximum score difference below 0.000005. Full experiments then used MPS, batches of 16, at most 512 tokens, length-aware padding and identical-text deduplication within a request. Every original paper ID is retained. These optimizations do not remove candidates or reduce the input limit.

The pilot’s largest process RSS was about 729 MiB; lexical fitting peaked around 897 MiB. These are process observations, not total app/GPU memory measurements. Three-way combined memory was not measured. See minilm_resource_check.json and lexical_summary.json.

Index construction read all 171,332 papers from the verified PostgreSQL snapshot, revision 1. The new selected index is separate from existing index bundles. Original model code, saved rankings, apps and defaults remain preserved; preservation.json records the comparison. Only .gitignore was intentionally updated among the protected pre-existing files to exclude new downloaded/cache artifacts.

## Trying the separate experiment

From the repository root, with the local project PostgreSQL service running:

```sh
SciFact/.venv/bin/python TREC-COVID/search_quality_experiment.py "what evidence is there for dexamethasone as a treatment for COVID-19?" --method tinybert --top-k 10
```

Use --method lexical for the fast lexical-only version or --method fusion for the higher-quality MiniLM fusion. MiniLM methods currently use this Mac’s MPS device. The command is a standalone serial experiment, not a production web service. One-shot invocation includes model preparation; its first request is not comparable to the warmed timing table.

Recompute metrics with SciFact/.venv/bin/python TREC-COVID/evaluate_quality_improvements.py. Run benchmark_quality_search.py for fresh engine measurements (loads models and evaluates all 50 queries; avoid running performance jobs simultaneously). Large downloaded models, selected_lexical.joblib and candidate caches are local ignored artifacts and must be regenerated or copied separately on another machine.

Files: protocol.json (decisions), evaluation.json (all metrics), live_benchmark.json and baseline_live.json (complete request timings), examples.json (rank movements), source_manifest.json (new source hashes), preservation.json (old artifact checks).
