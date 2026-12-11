# Publication deduplication for TREC-COVID

Added **BM25 + MiniLM + Haiku — unique papers** to the Streamlit search-version selector. The existing default and all previous versions remain available.

The route retrieves up to 1,000 BM25 records, keeps the first/highest-ranked matching record from each verified publication group until 100 distinct publications are selected, runs the existing FP32 / batch size 8 MiniLM and clearer-prompt Haiku top 20, then checks final uniqueness. Original IDs, scores, abstracts, corpus/database rows and relevance files are preserved. The complete-result cache includes the publication-map revision and a v2 namespace. Old and new routes share the same local MiniLM worker.

## Identity evidence

171,332 corpus records form **151,666 verified groups/singletons**; **19,666 redundant entries** are grouped without deleting any records. DOI/PMID/PMCID and matching titles are used with consistent metadata; missing-ID duplicates require distinctive exact titles and corroborated authors/year. Bounded bilingual-title and explicit COVID-title expansion variants additionally require the same recorded source work ID and author/year sets. Conflicting identifiers, known version differences, generic titles and unsupported similarities remain separate.

The final map matches the PostgreSQL-built index dataset. Detailed metadata evidence is separate from the compact runtime map. Map SHA256: `4363369e2f121556628551ab96f72a71a5a806e878625ce6b3fd8fe66c9e8033`.

## Verification

- **48 focused tests passed**, including candidate backfill, identity/version/bridge guards, old-route delegation, shared-worker lifetime, persistent-cache invalidation, feedback and Streamlit hot-reload handling.
- **100 queries** (50 original plus 50 accepted new questions) each produced100 distinct verified BM25 publication candidates. Selection preserves original IDs, scores and order; average grouping-only time **0.139ms**.
- The first pilot exposed additional verified bilingual/expanded-title duplicates; its code, map and results remain preserved. The final v2 rule was fixed prospectively before the second pilot. No best-of response selection or relevance-label tuning was performed.
- All **2,740 protected old files** remain byte-identical. App integration and one feedback-test mock target are intentional edits with backups. The unrelated legacy model-heavy integration suite was interrupted; its completion is not claimed.

## Final paired five-query pilot

Queries: DRAFT-01, DRAFT-12, DRAFT-22, DRAFT-25, DRAFT-50. Original/new order alternated; both share one warmed local model and provider transport. Compare and complete-result caching were disabled for timing. Each search used its first validated response; no retries or fallbacks occurred.

| Measurement | Original | Unique-publication route |
|---|---:|---:|
| Repeated verified-publication slots across 50 top10 positions | 13 | 0 |
| Mean warmed uncached backend latency | 4.421s | 3.992s |
| Publication nDCG@10 bounds | 0.5475–0.8144 | 0.4841–0.8601 |
| Publication MRR@10 bounds | 1.0000–1.0000 | 0.9000–1.0000 |
| Recorded API usage cost for 5 searches | $0.0055311 | $0.0058101 |

The timing sample is small and provider latency varies; a general speedup is not established. Accuracy improvement is also **not established**: the changed candidate pool contains additional ungraded publications. Both quality comparisons count each publication once and use the same expanded judgment pool. These bounds are missing-label bounds, not confidence intervals, and are not directly comparable with the earlier50-question paper-ID scores. Existing AI judgments remain unchanged; conflicting known alias labels would remain unknown. No corpus-wide recall claim is made from this incomplete pool.

Across both preserved pilots, 20 generations cost an estimated **$0.0226849** from returned usage. No paid warm-up, automatic replay, model training or new model download occurred. The conservative reservation cap remained $0.12.

## Trying it

Open the TREC-COVID app and select **BM25 + MiniLM + Haiku — unique papers**. For the epidural question, the known timing duplicate and bilingual 17-case duplicate each occupy at most one result. The original default is retained while the quality comparison remains uncertain.

Sources/results: `grouping_v2/manifest.json`, `grouping_v2/audit.json`, `grouping_v2/member_evidence.json`, `local_100_query_audit_v2.json`, `pilot_v2/evaluation.json`, `pilot_v2/evaluation.md`, `examples_v2.json`, `tests_v2.json`. Raw original labels and baseline comparisons are unchanged.
