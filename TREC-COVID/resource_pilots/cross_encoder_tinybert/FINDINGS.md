# Small cross-encoder resource check

Selected cross-encoder/ms-marco-TinyBERT-L2-v2, a two-layer, 4,386,049-parameter MS MARCO query/passage model. Model snapshot files total18,501,642bytes (~18.5MB). Its official model card is https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2; configuration declares a512-position limit and raw scalar logits. Revision: 81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc.

## Measured results on this Mac

| Device | Batch | Mean seconds / 100 papers | Long-input stress seconds / 100 | Peak process RSS MiB | GPU driver MiB |
|---|---:|---:|---:|---:|---:|
| cpu | 16 | 0.310 | 0.442 | 651.5 | n/a |
| cpu | 32 | 0.333 | 0.443 | 843.1 | n/a |
| mps | 16 | 0.359 | 0.390 | 424.8 | 1040.625 |
| mps | 32 | 0.325 | 0.397 | 460.6 | 1040.625 |

## Recommendation

Use CPU, batch16, float32, max512 paired tokens as the first reranking configuration. CPU and GPU times were close; CPU avoids GPU cache reservation and model transfer overhead. This is a practical resource choice, not a proven universal speed winner or quality comparison. CPU model loading after library imports took about0.13seconds; importing Python/torch/transformers is excluded.

Three predetermined query IDs (1,25,50), each with100 saved hybrid candidates, were measured three times. A separate100-longest-pair stress sample was measured three times. Both batch sizes were run in separate processes on each device. Per-100 timing includes query/paper tokenization, transfer, forward pass and logits transfer/synchronization, after one synthetic full-batch warmup. It excludes imports, model loading, sample preparation, disk I/O and retrieval. Nine regular timing samples and three stress samples per configuration are a small resource sample, not a population latency guarantee.

CPU batch16 averaged0.310seconds per100 candidates, with0.442seconds for the longest-input stress set. A simple extrapolation suggests about15.5seconds of additional inference for50queries, excluding other pipeline costs; that is not a measured full reranking run. Peak process RSS (~651MiB) includes runtime/framework memory, not just model weights, and excludes retrieval processes. MPS driver memory is reported separately; macOS uses unified memory, so process/GPU metrics should not simply be added.

## Input limits

Among all5000 planned hybrid candidate pairs,255 (5.1%) exceed512 tokens; the maximum is1582. Paired-token p50=246 and p95=514. Within the three ordinary query sets,22/300 pairs exceed the limit. The benchmark uses truncation=only_second so the entire query is retained and only paper text is truncated. The source corpus and saved candidate lists remain unchanged. Later relevance evaluation must assess whether truncation loses useful evidence.

## Scope and preservation

This is a resource-only pilot. Raw logits were checked for shape/finite values and discarded. No qrels were read for inference, no relevance metrics computed, no new rankings saved, no pipeline/Streamlit changes made, and no packages installed. The existing isolated .venv-semantic environment was reused. No model quality has been established on this project.

All 118 protected experiment/UI/source files were reverified unchanged, plus the downloaded model checksums. Source and input hashes, the pinned model revision, raw timing trials and suggested configuration are retained here.

If the next experiment is authorized, score and reorder the existing hybrid top100 in a separate run; compare nDCG@10, MRR@10 and added latency. Recall@100 must stay unchanged when the candidate set stays identical. No such integration or evaluation was performed in this pilot.
