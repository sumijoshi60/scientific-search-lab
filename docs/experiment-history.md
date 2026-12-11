# Experiment history and decisions

The project progressed from lexical retrieval to the current fixed application.
Source variants and saved evidence remain available. This page is a learning
guide; an added model or stage did not necessarily improve search.

## Current application

PostgreSQL-built title/abstract BM25 retrieves candidates, publication grouping
selects 100 distinct papers, MiniLM FP32/batch 8 reranks them, and Haiku's clearer
relevance prompt reorders the top 20. Validation allows one corrective retry and
then a complete-MiniLM fallback. Connection reuse, model warm-up and bounded
complete-result caching support the live app. Useful/Not useful feedback is
recorded without automatically changing the ranking.

The selected app balances relevance, latency and duplicate removal. It is not
presented as the highest score among all historical variants. Its
[official-ID comparison](../TREC-COVID/results/publication_dedup_v1/official50_eval_v1/final/REPORT.md)
records nDCG@10 **0.8523**, Recall@100 **0.1136**, MRR@10 **1.0000**, mean warm
uncached latency **5.896 s**, P95 **7.943 s**, and estimated total generation cost
**$0.0560229 for 50 queries**. These describe that recorded run, not future API
pricing or an independent final test.

## Learning sequence

| Stage | What we investigated | Start here |
|---|---|---|
| Baseline and evaluation | TF-IDF/cosine, sparse matrices, query splits and supplied judgments | [SciFact index](../SciFact/experiments/README.md) |
| Better lexical retrieval | BM25, stemming/log TF, length normalization and title/abstract fields | [Lexical and later experiments](../TREC-COVID/experiments/README.md) |
| Feedback | Rocchio, common-term filtering and weaker feedback | [Rocchio report](../TREC-COVID/results/rocchio/REPORT.md), [BM25 feedback](../TREC-COVID/results/bm25_rocchio/REPORT.md) |
| Meaning and fusion | Embeddings, vector similarity and reciprocal rank fusion | [Semantic/hybrid report](../TREC-COVID/results/semantic_hybrid/REPORT.md) |
| Neural reranking | TinyBERT, MiniLM, Ettin-32M/68M, longer context and passage scoring | [TinyBERT report](../TREC-COVID/results/tinybert_rerank/REPORT.md), [later-method catalogue](../TREC-COVID/experiments/README.md) |
| LLM reranking | Nemotron, Haiku, Sonnet, input order, validation, retry/fallback and relevance prompts | [LLM and prompt experiments](../TREC-COVID/experiments/README.md) |
| Latency and resources | Persistent loading, inverted BM25, PostgreSQL, batches 8/16/32, FP16, score transfers and packed inputs | [Catalogue and performance reports](../TREC-COVID/experiments/README.md) |
| Consistency and interaction | Connection reuse, result caching, feedback and fixed public interface | [Cache report](../TREC-COVID/results/complete_result_cache_v1/REPORT.md), [web app](../TREC-COVID/web/README.md) |
| New-question evaluation | 50 human-style questions, AI judging, full-text follow-up and unknown grades | [Three-stage evaluation](../TREC-COVID/results/new_questions_stage_eval_v1/REPORT.md) |
| Unique publications | Early grouping versus late removal; alias judgments and conflicting grades | [Publication-level comparison](../TREC-COVID/results/publication_dedup_v1/official50_publication_v1/final/REPORT.md) |

The [machine-readable catalogue](../TREC-COVID/experiments/catalog.json) links
27 experiment families to their source and reports. It distinguishes five-query
pilots, 50-topic evaluations and system-only checks. Individual parameter variants
remain recorded in their original protocols and reports.

## Decisions worth revisiting

- Clearer-prompt Haiku top 20 was retained. Top 30, the later context prompt and
  Ettin-32M+Haiku were evaluated separately without replacing it.
- FP32 was retained after the full FP16 comparison; batch 8 was adopted after
  speed/memory/ranking checks. Score-transfer and packed-input changes were not
  promoted. Read those reports before assuming a speed optimization is neutral.
- Ettin and Nemotron routes remain references rather than extra stages in normal
  search. Sonnet and hybrid+Haiku comparisons were five-query pilots, not full
  50-query leaderboard entries.
- Early grouping fills 100 distinct candidates. Late removal cannot refill an
  existing 100-record ranking to 100 distinct papers without more retrieval.
  This coverage difference is separate from official-ID scoring effects.

## Reading the results

**Dataset and split:** SciFact's original comparison has a separate 300-query
final test. Its later extensions use 619 development queries. TREC-COVID's
50 original queries were reused for exploratory tuning. The new 50-question
AI-judged pool was later inspected and used in follow-up work, so it is not an
untouched final test or a human-validated answer sheet.

**Judgments:** Official document-ID metrics do not automatically transfer a
relevant grade to another alias. Publication-level analyses count a paper once
and leave conflicting grades unresolved. Missing-grade completion ranges are
not bootstrap confidence intervals. New-question pooled recall does not establish
corpus-wide Recall@100. Unknown does not mean irrelevant.

**Metrics:** nDCG@10 measures graded ranking quality near the top; Recall@100
measures supplied relevant-ID coverage; MRR@10 records where the first relevant
paper appears. A search score or logit is not a probability or confidence measure.

**Timing:** Distinguish cold loading, warm uncached backend requests, cached
requests and browser rendering. Earlier reports sometimes add separately measured
stages; those estimates differ from complete live-search timings. Memory and
CPU/GPU/provider conditions belong to the recorded run.

**Cost and variability:** API costs are historical usage-based estimates, not
current quotes or inclusive infrastructure costs. Cached reads make no new paid
reranking request. A generative reranker can return different valid orders for
identical inputs; one paired run does not remove provider variation. No paid calls
or quality tuning were performed for this repository publication.
