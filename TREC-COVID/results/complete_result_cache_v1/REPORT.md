# Complete TREC-COVID search-result cache

Implemented a persistent disk cache around Streamlit's unchanged search engine. It stores complete successful responses for all app search versions, including requested paper records and Compare data. No time expiry. No ranking, model, prompt, candidate count, batch, token, validation, retry or spending settings changed.

## Limits and invalidation

- At most100 entries and16MiB of serialized result payloads; least recently used entries are evicted first. An oversized result is returned without storage.
- SQLite main database capped at32MiB including overhead. Stored at `.cache/search_results.sqlite3`, with private file permissions and the entire directory ignored by Git. Journal files may exist briefly during writes.
- Identical trimmed query text, method, result count, Compare setting and backend flags are required. Case and internal whitespace are retained to avoid silently changing query meaning.
- Runtime model/prompt/API/batch identifiers, code/configuration and corpus/index/model asset signatures participate in the key. The fingerprint is conservative: other tracked code or asset changes can also invalidate entries. Files are identified by size, nanosecond modification/change timestamps and inode; they are not fully rehashed on each hit.
- PostgreSQL-backed requests read the small verified corpus manifest/version before using the cache. An unverified changed database is rejected; a different verified dataset revision cannot hit the old entry. This metadata check does not fetch paper records or run retrieval.
- A cache entry is stored only if the revision is still the same after computation. Exceptions and LLM fallbacks are never stored. Successful corrected outputs can be stored after validation.
- Disk I/O/SQLite cache errors fall back to fresh search. A malformed JSON entry is discarded. The live shared engine lock prevents concurrent identical clicks in that engine from triggering duplicate searches. Separate server processes do not coordinate a cache-miss inference lock.

## Measured verification

A real query, “what is the origin of COVID-19”, was run through PostgreSQL → BM25 → MiniLM batch8 → Haiku using the normal unchanged policy, Compare disabled,10 displayed results. Preparation ran first and made no paid calls. The miss includes revision/cache overhead and all search stages, but excludes prior preparation and browser rendering.

| Request | Time |
|---|---:|
| First complete search | 5.088 s |
| Repeated cached search1 | 130.3 ms |
| Repeated cached search2 | 46.3 ms |
| Repeated cached search3 | 46.2 ms |
| Disk hit from a newly created engine | 260.7 ms |

Every cached response returned identical paper IDs, ordering, titles, abstracts and scores. During hits, the underlying search and preparation methods were replaced with assertions that fail if executed; API calls were also forbidden. The reopened engine hit did not load MiniLM or reserve Claude budget. This proves persistence across engine recreation; the app was separately restarted and health-checked afterward.

The initial fill made1 paid call, with no corrective retry. Estimated usage cost was$0.0009552; hits made zero paid calls. Provider billing is authoritative.

A real BM25-only cache test also matched all papers and scores. That single pair measured72.2ms on the miss and97.3ms on the hit. It did not show a speed improvement: cache lookup/version-check overhead and timing variation can outweigh savings for already-fast methods. The large measured benefit applies to the expensive Haiku pipeline, not a guaranteed speedup for every version.

## App behavior and checks

The Search click checks the complete cache before any preparation or pipeline call. Initial model-selection preparation remains available as before. Cache hits have a visible Saved search result message and zero new API-charge message. Original API traces/costs are labeled as originating from the saved search; the current request timer measures the actual cache read. A previous database lookup is not displayed as a newly performed lookup.

Nineteen automated tests passed, covering persistence without time expiry, LRU and byte limits, oversized responses, independent payload copies, settings/version invalidation, failure recovery, database revision rejection, concurrent duplicate clicks, UI cache-hit labeling/results and preserved retry/fallback/Compare behavior. All existing client/ranking-policy source files and saved evaluations in the protected manifest remained unchanged. No secret was found in cache or generated artifacts.

Caching fixes the selected validated ranking for repeats. It preserves that result's relevance, including any weaknesses; it does not improve the first ranking or make fresh Haiku generation deterministic. A first search after invalidation, eviction or cache deletion is computed anew. Historical uncached engine classes and evaluations remain available for genuine repeated-inference experiments.

Evidence: `verification.json`, `first_search.json`, `live_attempts.json`, `bm25_verification.json`, `preservation.json`, `protected_before.json`, `previous/`. Implementation: `streamlit_result_cache.py`, `app.py`; tests: `test_result_cache.py`, `test_haiku_streamlit.py`. Streamlit runs at http://127.0.0.1:8503.
