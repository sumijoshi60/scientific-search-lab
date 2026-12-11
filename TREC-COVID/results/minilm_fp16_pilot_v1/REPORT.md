# MiniLM FP16 pilot against current FP32

FP16 was approximately19.5% faster in this five-query pilot, saving0.440 seconds in MiniLM reranking. All five queries kept the same20 papers. Four preserved their complete top20 order; the biomarkers query swapped ranks10 and11. The pilot showed no change in measured MiniLM metrics, but it did not preserve all scores or rankings. Streamlit remains FP32, batch8.

## Protocol and measurement

Queries1,12,25,38,50;100 original BM25 candidates each; MiniLM-L6-v2 pinned assets, MPS, batch8,512-token query/paper limit, query-preserving truncation, length sorting, text deduplication, tokenizer, SDPA attention, eval/inference mode, four CPU threads and seed42 all preserved. Only the model floating-point dtype changed.

The experimental subclass inherits the production `rerank` function unchanged. Its constructor mirrors production except for an explicit FP32/FP16 choice. The FP32 control reproduced the saved current batch8 document order and every score exactly for all five queries, validating the control against the actual existing implementation. Both workers checked the same pinned model hashes and returned100 unique finite scores.

Each precision ran in its own fresh process, sequentially FP32 then FP16. Two warm-up queries were excluded. Three timed repetitions per query (15 measured requests per precision) used rotated query orders. More frequent memory observations ran separately after timing. Loading, prior warm-up and memory-hook overhead are excluded from latency. Timing includes tokenization, padding, inference, transferring scores to CPU and final sorting. This is a local reranker test, not complete BM25/MiniLM/Haiku search latency. Separate serial runs can be affected by background load and temperature; the measured gain is a pilot result rather than a guaranteed speedup.

## Speed and memory

| Precision | Mean | Median | p95 | Process peak RSS | Observed GPU-driver peak | Model parameter storage |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 2.256 s | 2.306 s | 2.491 s | 477.5 MiB | 1.032 GiB | 86.6 MiB |
| FP16 | 1.816 s | 1.787 s | 1.969 s | 566.8 MiB | 1.016 GiB | 43.3 MiB |

FP16 reduced model parameter storage by exactly50%. Observed MPS tensor allocation was approximately87.0 → 43.6MiB. However, observed driver allocation fell by only16MiB, while process peak RAM increased by approximately89.3MiB. This is **not an overall RAM-saving result**. The current measurement does not identify which loading/conversion/framework allocation caused the higher process peak.

RSS is the OS lifetime peak including imports, loading, warm-up, timing and the resource pass. GPU figures are observed allocator/framework readings at query boundaries and after forwards, not guaranteed instantaneous peaks. Driver memory includes cached allocations. On unified memory, these figures overlap and must not be added. Neither process exceeded the2GiB RSS /3GiB driver safety guard.

## Top20 comparison

| Query ID | Shared papers | Top20 order | FP32 mean | FP16 mean |
|---|---:|---|---:|---:|
| 1 | 20/20 | Identical | 2.104 s | 1.725 s |
| 12 | 20/20 | Identical | 2.333 s | 1.770 s |
| 25 | 20/20 | Ranks10/11 swapped | 2.354 s | 1.969 s |
| 38 | 20/20 | Identical | 2.243 s | 1.860 s |
| 50 | 20/20 | Identical | 2.246 s | 1.756 s |

No paper entered or left the top20 for any topic. Top10 order also remained unchanged for four queries; biomarkers swapped at the10/11 cutoff. Some lower-ranked positions changed in all five100-paper rankings. Maximum absolute score difference was0.00641203, considerably larger than the approximately0.000002 difference from changing batch size alone. Repeated rankings within each precision were stable across all three repetitions.

### Real near-tie example

For the biomarkers query, two distinct records with the same title were nearly tied in FP32:

| Paper ID | FP32 score/rank | FP16 score/rank | Supplied judgment |
|---|---:|---:|---|
| og92zxnf | 4.671003342 /10 | 4.667968750 /11 | Unjudged |
| vogum3ir | 4.670835495 /11 | 4.671875000 /10 | Unjudged |

The available judgments do not label either paper. Evaluation treats both as zero gain, so their swap did not change nDCG. This does **not** prove they are equally relevant or irrelevant; it is a limitation of the supplied judgments. FP16 changes arithmetic, so a near-tie can reverse even though the trained model and texts are unchanged.

## Measured quality and Haiku implications

| MiniLM-only metric on five topics | FP32 | FP16 |
|---|---:|---:|
| nDCG@10 | 0.65798357 | 0.65798357 |
| Recall@100 | 0.07982166 | 0.07982166 |
| MRR@10 | 0.85000000 | 0.85000000 |

These are before Haiku, not full-cascade scores and not the50-query benchmark. All100 candidate IDs were preserved, so Recall@100 remained unchanged by construction. Exact metric equality on five topics is encouraging, but cannot establish unchanged quality for other queries.

An offline capture of the real Haiku request builder found identical payloads for queries1,12,38 and50. Query25's payload changed because its top20 input order and corresponding opaque-ID assignments changed. No API calls were sent. Consequently the full Haiku cascade's quality has not been evaluated under FP16; the existing generative-output variability also remains.

## Decision and preservation

FP16 is promising for speed, with a measured saving of about0.44 seconds in the local reranker. It is not a drop-in guarantee of identical rankings or reduced total RAM. The next warranted evaluation would compare both precisions across all50 topics and inspect top20 changes before considering a live version. This pilot does not authorize or perform that larger evaluation or deployment.

Streamlit, the current FP32/batch8 configuration, existing result-cache revision, production sources and saved evaluations are unchanged. The pilot lives under `resource_pilots/minilm_fp16_v1/`, outside the live cache's tracked code/model paths; asset-revision checks confirmed existing result-cache keys remain valid. No model download or dependency installation was needed. API cost:$0.

Evidence: `protocol.json`, `fp32.json`, `fp16.json`, `summary.json`, `verification.json`, `biomarker_swap.json`, `protected_before.json`. The command `SciFact/.venv/bin/python TREC-COVID/resource_pilots/minilm_fp16_v1/pilot.py --summarize` rereads saved measurements without rerunning inference.
