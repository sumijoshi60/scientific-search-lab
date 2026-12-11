# Ettin longer-input and passage resource pilot

**Both variants ran within the resource budget.** The 1024-token version is the cheaper next quality experiment; passages cover all abstract text with a larger processing cost. No relevance metrics or full 50-query evaluation were run, and the live Streamlit app is unchanged.

## Fixed setup

Five fixed original queries:1(origin),12(quarantine),18(masks),25(severity biomarkers),50(mRNA vaccines). The mask topic replaces38 from the earlier resource sample because an earlier inspection identified a cut-off findings/conclusion section there. This was fixed before the pilot; no quality scores were used to select a configuration. Each query used the same 100 new-BM25 candidates from the PostgreSQL-built corpus, with cached original titles/abstracts.

Reused the pinned Ettin32 model and existing isolated environment, MPS, float32, SDPA and four CPU threads. Three fresh processes ran sequentially. Each performed two complete synthetic-query warmups and two timed passes over the five actual queries. No model download, retraining, index rebuild or query-result cache was added.

## Reranking speed and memory

Times include live pair/passage construction, tokenization, inference, score aggregation and 100-paper sorting. They exclude retrieval, database lookup, IPC, preparation and browser rendering. Ten timed calls across five unique topics per configuration are descriptive, not a full end-to-end latency study.

| Configuration | Median s | p95 s | Maximum s | OS peak RSS MiB | Observed MPS driver peak MiB |
|---|---:|---:|---:|---:|---:|
| Current 512 tokens, batch 8 | 1.578 | 1.724 | 1.727 | 461.2 | 1056.6 |
| Longer 1024 tokens, batch 4 | 1.707 | 2.211 | 2.403 | 600.8 | 1056.6 |
| Overlapping 512-token passages, batch 8 | 1.839 | 2.217 | 2.225 | 480.9 | 1056.6 |

The 1024-token practical setup takes about 0.13s more at the median than 512; passage scoring takes about 0.26s more.1024 uses batch 4 rather than 8 to control memory, so this compares deployable configurations rather than isolating only sequence length. The observed MPS driver allocation is about 1.03GiB for each configuration. It includes caches/workspace; it overlaps with unified-memory process RSS and must not be added to RSS as an independent total. MPS counters were observed after forwards, not continuously profiled.

All configurations remained below the 2 GiB process-RSS and observed-MPS-driver guards and exited normally. Background apps and the live Streamlit model were not forcibly closed, so this pilot reflects the current machine state with a separate worker. During the baseline process, system-wide occupied swap increased from 4920.75 to 5779.69MiB; the longer process increased it to 5879.44MiB, and passage scoring ended at 5872.88MiB. These are shared counters, not solely attributable to the worker, and stable occupied swap is not proof of zero paging. The 8 GB Mac still has limited headroom. Use one pilot worker at a time.

Model import/loading plus two warmup passes took9.53s for the reference,8.40s for 1024 and 8.21s for passages. These component sums exclude the initial fixture/input-audit work and process launch. Processes were fresh, but OS file/GPU caches were not flushed. Full search latency will include additional work beyond the table; none of these measurements establishes a below 1.5s search route.

## How much text is recovered

| Method | Candidate pairs in one five-query pass | Still truncated by input cap | Neural pairs scored |
|---|---:|---:|---:|
|512-token reference |500 |42 |500 |
|1024-token input |500 |2 |500 |
|Overlapping passages |500 |0 abstract characters omitted |544 |

Counts are query–paper pairs, not500 distinct papers: the same paper can occur under different queries. There were458 inputs that already fit512 tokens. Their scores stayed exactly unchanged across variants in this pilot. The actual neural forward width reached1024 in the longer run, confirming that the larger input was used. Passage forward widths stayed at or below512.

The 1024 limit recovers40 of the42 pairs that were too long for 512, but two still exceed the longer cap. Passage scoring uses544 pairs for the same500 candidate pairs, with at most115 pairs for a query and at most3 passages for a paper. It covers every original abstract character while returning exactly 100 original paper IDs per query.

## Passage rule

Each passage repeats the original title. The abstract is split using tokenizer offsets into windows sized to fit the query/title plus special tokens within512 tokens, with an8-token margin and64 abstract-token overlap. Each final string is rechecked with the actual tokenizer. Character boundaries are verified for complete start-to-end coverage with no gaps. The algorithm rejects an oversized title/query instead of silently dropping a paper.

After scoring all chunks, the **maximum raw logit** becomes that paper’s score. The original paper ID appears only once. This emphasizes its strongest matching passage. Longer papers also receive more scoring opportunities, so higher maxima alone cannot establish better retrieval quality. That trade-off needs evaluation against judgments. There is no hidden passage-count truncation.

## Concrete mask-review example

Paper 8ko7mmu3 is “Physical distancing, face masks, and eye protection to prevent person-to-person transmission of SARS-CoV-2 and COVID-19: a systematic review and meta-analysis.” With the mask query, its full title/abstract pair needs **747 tokens** under Ettin’s tokenizer.

- The current 512-token input cannot contain the whole pair.
- The 1024-token version contains the full pair.
- Passage scoring creates two overlapping abstract sections: character ranges0–1994 and1770–3070, with the title repeated. Together they cover the entire3070-character abstract, including its ending.

This establishes that the missing text can reach the model. No claim is made yet about whether its paper rank or search relevance improves.

## Correctness and preservation

Three tests passed: real-tokenizer coverage and input limits on long Unicode text, short/empty/oversized-title handling, and max aggregation with one result per paper, finite-score validation and stable ties.

The fresh512 reference reproduced the saved full-evaluation ranks and scores exactly on all five topics (maximum score difference 0). Every timed run retained 100 unique paper IDs. Repeated runs produced the same ordering. Already-fitting inputs had maximum score difference 0 across variants. Complete passage character coverage was independently rechecked from saved spans.

Existing model, index, app, source and saved-evaluation files were hash-compared against the pre-pilot snapshot and remained unchanged. Only .gitignore was intentionally extended to exclude the new local candidate fixture. No new package or model weights were installed. The scripts and measurements live entirely in this separate pilot folder.

## Recommended next step

A full 50-topic quality comparison is practical under the tested worker limits. Start with1024 as the lower-cost option and retain passage scoring as the complete-abstract comparison, against current 512 Ettin and the saved best fusion. Freeze these definitions rather than tune on individual topics. Measure nDCG@10, Recall@100, MRR@10 and actual complete request time before considering app promotion. This next stage has **not** been run. All50 TREC topics remain reused exploratory evaluation data.

Evidence:protocol.json fixes inputs/configurations; baseline512.json,whole1024.json andpassages512.json save timings, memory counters, token audits, scores and passage spans; summary.json records coverage/consistency checks; tests.log andrun_status.json record successful checks; protected_before.json andsource_manifest.json record preservation and code hashes.
