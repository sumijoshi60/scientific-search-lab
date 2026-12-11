# MiniLM FP16 versus FP32 across all50 TREC-COVID queries

FP16 kept the same20 papers for every topic, but changed their order on15 topics. MiniLM nDCG@10 increased by only0.00050229; one topic improved, three declined and46 were unchanged. The larger speed test did not reproduce the earlier five-query20% average benefit: full-run mean improved by1.6%, while p95 became worse and process peak RAM increased. Streamlit remains FP32/batch8, with its existing cache unchanged.

## Fixed comparison

All50 official topics; pinned MiniLM-L6-v2; MPS; batch8;100 identical original BM25 candidates per topic; same titles/abstracts, query-preserving512-token limit, tokenizer, deduplication, length sorting, SDPA, eval/inference mode, seed42, four CPU threads and rank tie policy. Only floating-point model dtype varied. The experimental subclass inherits the production rerank method unchanged. Its FP32 constructor/control reproduced every saved current batch8 score and every100-paper order exactly on all50 topics.

The precisions ran sequentially in separate fresh processes, FP32 then FP16, with the same seed-shuffled query order. Two warm-up queries were excluded. Each topic was timed once per precision; p95 describes these50 measurements, not a repeatability guarantee. A separate five-query forward-hook pass observed memory without adding hook overhead to timing. Timing includes tokenization, padding, model inference, CPU score transfer and sorting, but excludes initial loading, BM25, database retrieval, Haiku, the result cache and browser rendering. These are MiniLM-only measurements.

## Speed

| Measurement | FP32 | FP16 |
|---|---:|---:|
| Mean /100 candidates | 2.128 s | 2.095 s |
| Median | 2.106 s | 1.960 s |
| p95 | 2.438 s | 3.022 s |

Mean saving was only0.033 seconds (1.6%). Median improved6.9%; FP16 was faster on39 of50 individual measurements. Some FP16 measurements were much slower, including a consecutive cluster in the run. All timings, including outliers, were retained. No statement that the complete search is20% faster is supported by this run.

### Recheck of unexpected delays

The three largest FP16 timing outliers (topics3,39,29) were rerun twice with precision order alternated. Two independent model copies preserved the original FP32 weights. Output scores/orders matched the full-run precision-specific records exactly; the recheck was not a different ranking configuration. Both models were loaded together in this timing-only check, so its memory is not compared with the isolated worker measurements.

| Query | Original FP16 | Recheck FP32 mean | Recheck FP16 mean |
|---|---:|---:|---:|
| 3 | 4.941 s | 2.136 s | 2.185 s |
| 39 | 4.329 s | 1.990 s | 1.888 s |
| 29 | 3.187 s | 2.379 s | 2.400 s |

The largest original spikes did not repeat at their original magnitude. Recheck means were2.169s FP32 and2.158s FP16—again almost equal, with mixed per-topic results. This supports treating timing as variable, but does not identify a provider, thermal, scheduler or memory-pressure cause. We do not replace the original50-query figures with these selectively repeated observations. The earlier small pilot's20% gain is not a reliable expectation across this workload.

## Memory

| Measurement | FP32 | FP16 |
|---|---:|---:|
| Model parameters | 86.6 MiB | 43.3 MiB |
| Peak process RSS | 475.7 MiB | 570.5 MiB |
| Observed MPS tensor allocation peak | 87.0 MiB | 43.6 MiB |
| Observed GPU-driver allocation peak | 1.032 GiB | 1.024 GiB |

Weights halve in size, but measured process peak RAM increased by94.9MiB, and observed driver allocation fell by only8MiB. This is not a measured overall memory win. RSS includes imports, fixture loading, model loading/conversion, warm-up and inference; the measurement does not isolate which allocation caused the higher peak. GPU observations occur at query boundaries and after forward calls and include allocator/framework caching; they are not guaranteed instantaneous peaks. Unified-memory figures overlap and must not be summed. Neither precision exceeded the2GiB RSS /3GiB driver guard.

## Rankings and supplied-judgment evaluation

- All50 queries retained exactly the same20 paper IDs; no top20 membership changed.
- Top20 order was identical on35 queries and changed on15.
- Top10 order changed on7 queries; full100-paper order changed on40.
- Scores were not identical. Maximum absolute logit difference was0.01008034.

Same established evaluation libraries, supplied qrels and direct arithmetic checks as before. These are **MiniLM-only** scores before Haiku. All50 topics have been reused in earlier experiments, so this is an engineering comparison on the existing exploratory benchmark, not new held-out confirmation.

| Metric | FP32 | FP16 | Difference |
|---|---:|---:|---:|
| nDCG@10 | 0.75928230 | 0.75978459 | +0.00050229 |
| Recall@100 | 0.12302373 | 0.12302373 | +0.00000000 |
| MRR@10 | 0.87233333 | 0.87233333 | +0.00000000 |

Recall@100 is unchanged because both versions retain the same100 candidates. MRR@10 stayed unchanged: the first relevant rank did not change. nDCG gains/losses were:

| Topic | FP32 nDCG@10 | FP16 | Difference |
|---|---:|---:|---:|
| 24 | 0.704210 | 0.699387 | -0.004823 |
| 45 | 0.788335 | 0.828949 | +0.040615 |
| 5 | 0.569757 | 0.563012 | -0.006745 |
| 14 | 0.703407 | 0.699474 | -0.003933 |

The positive mean is driven by one larger gain outweighing three smaller losses. It is not evidence of newly learned relevance or an overall accuracy upgrade.

### Concrete improvement and regression

For topic45, mental-health impact, the grade1 paper “Impact of the COVID-19 Pandemic on Adult Mental Health” scored8.952066 in FP32, narrowly above the grade2 paper “A population mental health perspective on the impact of COVID-19.” at8.949924. FP16 gave both8.953125. The existing paper-ID tie-break placed the grade2 paper first, increasing nDCG0.788335 →0.828949. This gain came from a numerical tie and unchanged tie-breaking, not a stronger trained model.

For topic24, diabetes complications, a grade2 paper moved4 →5 and a grade1 paper moved5 →4 after both became tied at7.1328125 in FP16. nDCG fell0.704210 →0.699387. Topics5 and14 also moved a highly relevant paper below an unjudged paper; unjudged means no supplied label, not confirmed irrelevance. Full IDs, titles, scores and grades are in `quality_examples.json`.

The15 top20 order changes are:

| Topic | Query | Positions unchanged | Maximum score difference |
|---|---|---:|---:|
| 36 | What is the protein structure of the SARS-CoV-2 spike? | 18/20 | 0.004218 |
| 30 | is remdesivir an effective treatment for COVID-19 | 18/20 | 0.005107 |
| 28 | what evidence is there for the value of hydroxychloroquine in treating Covid-19? | 18/20 | 0.003813 |
| 24 | what kinds of complications related to COVID-19 are associated with diabetes | 16/20 | 0.005163 |
| 45 | How has the COVID-19 pandemic impacted mental health? | 16/20 | 0.006135 |
| 33 | What vaccine candidates are being tested for Covid-19? | 18/20 | 0.006790 |
| 27 | what is known about those infected with Covid-19 but are asymptomatic? | 18/20 | 0.005325 |
| 5 | what drugs have been active against SARS-CoV or SARS-CoV-2 in animal studies? | 18/20 | 0.007288 |
| 25 | which biomarkers predict the severe clinical course of 2019-nCOV infection? | 18/20 | 0.004421 |
| 46 | what evidence is there for dexamethasone as a treatment for COVID-19? | 16/20 | 0.005396 |
| 7 | are there serological tests that detect antibodies to coronavirus? | 18/20 | 0.004940 |
| 14 | what evidence is there related to COVID-19 super spreaders | 16/20 | 0.005939 |
| 44 | How much impact do masks have on preventing the spread of the COVID-19? | 18/20 | 0.003957 |
| 20 | are patients taking Angiotensin-converting enzyme inhibitors (ACE) at increased risk for COVID-19? | 18/20 | 0.006374 |
| 22 | are cardiac complications likely in patients with COVID-19? | 18/20 | 0.004117 |

## Haiku and deployment limits

Offline request construction confirmed identical Haiku request bodies for35 topics and changed bodies for15, because paper order and corresponding opaque-ID assignments changed. No Haiku requests were sent. Its final quality/latency under FP16 therefore remains unmeasured, and its existing output variability still applies. MiniLM-only scores should not be presented as the full cascade's scores.

Recommendation: keep current FP32/batch8 for now. FP16 offers smaller weights and a modest typical-speed improvement, but this full test shows almost no mean saving, worse observed tail latency, higher process peak RAM and some relevance regressions. There is not a clear enough benefit here to deploy it automatically.

Streamlit, all73 protected production/evaluation files and the current persistent-result-cache revision were checked unchanged. Experimental code lives under `resource_pilots/minilm_fp16_full_v1/`, outside the live cache's tracked runtime/model paths. Previous pilot and50-query evaluations remain saved. No dependency installation or model download; API cost:$0.

Evidence: `protocol.json`, `fp32.json`, `fp16.json`, `fp32_rankings.tsv`, `fp16_rankings.tsv`, `summary.json`, `comparisons.json`, `quality_examples.json`, `timing_recheck.json`, `observations.json`, `verification.json`, `protected_before.json`. Use `SciFact/.venv/bin/python TREC-COVID/resource_pilots/minilm_fp16_full_v1/run.py --summarize` to recompute comparisons from saved outputs without rerunning inference.
