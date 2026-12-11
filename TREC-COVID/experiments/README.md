# TREC-COVID experiment catalogue

The current app uses **BM25 → 100 unique publications → MiniLM FP32/batch8 →
clearer-prompt Haiku top20**. Start the [custom frontend](../web/README.md) for
normal search or the [preserved research interface](../README.md#preserved-research-interface)
for manual comparisons. Experimental runners can download models, build assets
or make paid API calls: inspect the runner and protocol before executing it.

This directory indexes existing implementations rather than copying or moving
them. Their original paths are shared by tests, workers and artifact signatures.
[catalog.json](catalog.json) provides the same families as structured data. Each
report retains its parameters, query scope, metrics, timing/cost definitions and
limitations. Decisions below describe the recorded project choice, not a universal
ranking of algorithms.

| Experiment family | Scope / decision | Entry points | Saved evidence |
|---|---|---|---|
| TF-IDF baseline and lexical variants | 50 reused official topics. **reference**. | [build_full_indexes.py](../build_full_indexes.py) | [evaluation](../results/evaluation/REPORT.md)<br>[exploratory](../results/exploratory/REPORT.md) |
| TF-IDF Rocchio, filtered feedback and BM25 feedback | 50 reused official topics. **preserved experiments**. | [run_rocchio.py](../run_rocchio.py)<br>[run_rocchio_filtered.py](../run_rocchio_filtered.py)<br>[run_bm25_rocchio.py](../run_bm25_rocchio.py) | [rocchio](../results/rocchio/REPORT.md)<br>[rocchio_filtered](../results/rocchio_filtered/REPORT.md)<br>[bm25_rocchio](../results/bm25_rocchio/REPORT.md) |
| Semantic search and BM25/semantic fusion | 50 reused official topics. **preserved experiments**. | [run_semantic_hybrid.py](../run_semantic_hybrid.py) | [semantic_hybrid](../results/semantic_hybrid/REPORT.md) |
| Hybrid top-100 TinyBERT reranking | 50 reused official topics. **earlier reference**. | [run_tinybert_rerank.py](../run_tinybert_rerank.py) | [tinybert_rerank](../results/tinybert_rerank/REPORT.md) |
| PostgreSQL text search, storage and database-built indexes | system/resource and original-topic comparisons. **storage/index source adopted**. | [postgres_pilot.py](../postgres_pilot.py)<br>[build_postgres_full.py](../build_postgres_full.py)<br>[build_postgres_indexes.py](../build_postgres_indexes.py)<br>[finalize_postgres_indexes.py](../finalize_postgres_indexes.py) | [postgres_full](../results/postgres_full/REPORT.md)<br>[postgres_storage](../results/postgres_storage/REPORT.md)<br>[postgres_index_build](../results/postgres_index_build/REPORT.md) |
| Title/abstract BM25 variants and MiniLM | 50 reused official topics. **selected components used by current app**. | [run_quality_lexical.py](../run_quality_lexical.py)<br>[run_quality_minilm.py](../run_quality_minilm.py) | [ndcg_improvement](../results/ndcg_improvement/REPORT.md) |
| Global MiniLM/BM25 fusion weights | 50 reused official topics. **preserved comparison**. | [benchmark_quality_fusion_weights.py](../benchmark_quality_fusion_weights.py)<br>[compare_quality_fusion_weights.py](../compare_quality_fusion_weights.py) | [fusion_weights_v1](../results/ndcg_improvement/fusion_weights_v1/REPORT.md) |
| Ettin-32M and Ettin/BM25 fusion | 50 reused official topics after resource pilot. **preserved reference**. | [run_ettin_full.py](../run_ettin_full.py)<br>[benchmark_ettin_fusion.py](../benchmark_ettin_fusion.py) | [ettin32_full_v1](../results/ndcg_improvement/ettin32_full_v1/REPORT.md)<br>[ettin_fusion_v1](../results/ndcg_improvement/ettin_fusion_v1/REPORT.md) |
| Longer context and passage scoring | 50 reused official topics after resource pilot. **not selected for default**. | [run_ettin_context_full.py](../run_ettin_context_full.py) | [ettin_context_full_v1](../results/ndcg_improvement/ettin_context_full_v1/REPORT.md) |
| Ettin-68M and BM25 fusion | 50 reused official topics after resource pilot. **preserved local reference**. | [run_ettin68_full.py](../run_ettin68_full.py) | [ettin68_full_v1](../results/ndcg_improvement/ettin68_full_v1/REPORT.md) |
| Saved Ettin-68M/32M/BM25 ensemble | saved 50-topic rankings; no new inference. **not promoted**. | [compare_saved_ettin_ensemble.py](../compare_saved_ettin_ensemble.py) | [ettin_ensemble_saved_v1](../results/ndcg_improvement/ettin_ensemble_saved_v1/REPORT.md) |
| Nemotron validation, retry/fallback and two-order consensus | five-query pilots. **validation policy retained; consensus preserved**. | [run_nemotron_top20_pilot.py](../run_nemotron_top20_pilot.py)<br>[run_llm_consensus_pilot.py](../run_llm_consensus_pilot.py) | [llm_nemotron_top20_v1](../resource_pilots/llm_nemotron_top20_v1/REPORT.md)<br>[llm_consensus_top20_v1](../resource_pilots/llm_consensus_top20_v1/REPORT.md) |
| Ettin/BM25 cascade plus single-call Nemotron | 50 reused official topics; resumable free-quota run. **preserved quality reference**. | [run_nemotron_single_full.py](../run_nemotron_single_full.py)<br>[finalize_nemotron_single_full.py](../finalize_nemotron_single_full.py) | [nemotron_single_full_v1](../results/ndcg_improvement/nemotron_single_full_v1/REPORT.md) |
| BM25 → MiniLM → Haiku20 original prompt | 50 reused official topics after pilot. **preserved original prompt comparison**. | [run_minilm_haiku_full.py](../run_minilm_haiku_full.py) | [minilm_haiku_full_v1](../results/ndcg_improvement/minilm_haiku_full_v1/REPORT.md) |
| MiniLM plus Sonnet | five-query pilot only. **not promoted; not a 50-query result**. | [run_minilm_sonnet_pilot.py](../run_minilm_sonnet_pilot.py) | [minilm_sonnet_pilot_v1](../resource_pilots/minilm_sonnet_pilot_v1/REPORT.md) |
| Hybrid → Haiku100 and hybrid → MiniLM → Haiku20 | five-query pilots only. **not promoted; not 50-query results**. | [run_hybrid_haiku_pilot.py](../run_hybrid_haiku_pilot.py)<br>[run_hybrid_minilm_haiku_pilot.py](../run_hybrid_minilm_haiku_pilot.py) | [hybrid_haiku100_pilot_v1](../resource_pilots/hybrid_haiku100_pilot_v1/REPORT.md)<br>[hybrid_minilm_haiku20_pilot_v1](../resource_pilots/hybrid_minilm_haiku20_pilot_v1/REPORT.md) |
| 60% MiniLM /40% BM25 fusion plus Haiku | 50 reused official topics. **preserved comparison**. | [run_minilm_fusion_haiku_full.py](../run_minilm_fusion_haiku_full.py) | [minilm60_bm25_haiku_full_v1](../results/ndcg_improvement/minilm60_bm25_haiku_full_v1/REPORT.md) |
| Clearer Haiku relevance prompt, top20 | 50 reused official topics. **prompt adopted; original retained**. | [run_haiku_relevance_prompt_full.py](../run_haiku_relevance_prompt_full.py) | [minilm_haiku_relevance_prompt_full_v1](../results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1/REPORT.md) |
| Clearer prompt with top30 | 50 reused official topics. **top20 retained**. | [run_haiku_top30_full.py](../run_haiku_top30_full.py) | [minilm_haiku_clearer_top30_full_v1](../results/ndcg_improvement/minilm_haiku_clearer_top30_full_v1/REPORT.md) |
| Ettin-32M plus clearer-prompt Haiku20 | 50 reused official topics. **MiniLM route retained**. | [run_ettin32_haiku_full.py](../run_ettin32_haiku_full.py) | [ettin32_haiku_clearer_top20_full_v1](../results/ndcg_improvement/ettin32_haiku_clearer_top20_full_v1/REPORT.md) |
| Connection reuse and complete-result caching | system/performance checks. **adopted**. | [benchmark_haiku_connections.py](../benchmark_haiku_connections.py)<br>[verify_complete_cache_live.py](../verify_complete_cache_live.py) | [haiku_connection_reuse_v1](../results/haiku_connection_reuse_v1/REPORT.md)<br>[complete_result_cache_v1](../results/complete_result_cache_v1/REPORT.md) |
| MiniLM batches8/16/32 and complete-search timing | 50-query local comparison plus live pilots. **FP32 batch8 adopted**. | [benchmark_minilm_batches.py](../benchmark_minilm_batches.py)<br>[confirm_minilm_batches.py](../confirm_minilm_batches.py)<br>[benchmark_batch8_live.py](../benchmark_batch8_live.py) | [minilm_batch_sizes_v1](../results/minilm_batch_sizes_v1/REPORT.md)<br>[minilm_batch8_live_v1](../results/minilm_batch8_live_v1/REPORT.md) |
| MiniLM FP16 versus FP32 | five-query pilot then50 original topics. **FP32 retained**. | [run.py](../resource_pilots/minilm_fp16_full_v1/run.py) | [minilm_fp16_full_v1](../results/minilm_fp16_full_v1/REPORT.md) |
| GPU score transfers and packed input batches | transfer pilot; packed-input pilot and50-topic comparison. **existing implementation retained**. | [pilot.py](../resource_pilots/minilm_score_transfers_v1/pilot.py)<br>[pilot.py](../resource_pilots/minilm_packed_inputs_full_v1/pilot.py) | [minilm_score_transfers_v1](../results/minilm_score_transfers_v1/REPORT.md)<br>[minilm_packed_inputs_full_v1](../results/minilm_packed_inputs_full_v1/REPORT.md) |
| New questions, AI judging and three-stage evaluation | 50 new questions; incomplete AI judgments; later inspected. **exploratory follow-up, not untouched blind test**. | [run_stages.py](../results/new_questions_stage_eval_v1/run_stages.py)<br>[evaluate_stages.py](../results/new_questions_stage_eval_v1/evaluate_stages.py) | [new_questions_stage_eval_v1](../results/new_questions_stage_eval_v1/REPORT.md)<br>[fulltext_judging_v1](../results/fulltext_judging_v1/REPORT.md) |
| Early unique-publication candidates versus original and late filtering | 50 official topics and separate50 AI-judged questions. **early unique-papers route is current default**. | [build_publication_groups.py](../build_publication_groups.py)<br>[run_publication_dedup_official50.py](../run_publication_dedup_official50.py)<br>[run_publication_dedup_full50.py](../run_publication_dedup_full50.py)<br>[evaluate_publication_dedup.py](../evaluate_publication_dedup.py) | [final](../results/publication_dedup_v1/official50_eval_v1/final/REPORT.md)<br>[final](../results/publication_dedup_v1/official50_publication_v1/final/REPORT.md)<br>[final](../results/publication_dedup_v1/full50_eval_v1/final/REPORT.md) |
| Haiku evidence-context prompt on weak unique-paper queries | five-query pilot then50 reused official topics. **current clearer prompt retained**. | [run.py](../results/publication_dedup_v1/haiku_context_full50_v1/run.py) | [final](../results/publication_dedup_v1/haiku_context_pilot_v1/final/REPORT.md)<br>[final](../results/publication_dedup_v1/haiku_context_full50_v1/final/REPORT.md) |

## Preservation and interpretation

Source variants, completed small reports and useful rankings remain published.
Checkpoints, generated publication maps, corpora, API payloads and redundant local
interface snapshots stay on disk outside Git. See [repository boundaries](../../docs/repository-guide.md)
and [local asset setup](../../docs/setup.md).

The50 official topics were reused during selection. The new-question pool was
judged by AI with unresolved labels and later inspected. Neither is a newly
independent human-judged final test. Pilot averages, official-ID scores and
publication-level missing-grade bounds are different comparisons.
