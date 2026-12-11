# Offline deduplication evaluation input

Run from the project root:

```sh
SciFact/.venv/bin/python -B TREC-COVID/evaluate_publication_dedup.py \
  --input TREC-COVID/results/publication_dedup_v1/pilot/input.json \
  --output TREC-COVID/results/publication_dedup_v1/pilot/evaluation.json
```

The evaluator makes no API calls, loads no search models, and does not modify
judgments or saved runs. It also writes `evaluation.md` beside the output JSON.

Input shape (IDs and numbers below are placeholders):

```json
{
  "label_source": "TREC-COVID/results/top10_fulltext_followup_v1/ai_relevance_judgments_v3.json",
  "groups": "TREC-COVID/results/publication_dedup_v1/grouping/groups.json",
  "queries": [
    {
      "query_id": "DRAFT-22",
      "query": "Frozen question text",
      "reference_rankings": {
        "bm25": ["original-corpus-id"],
        "minilm": ["original-corpus-id"],
        "haiku": ["original-corpus-id"]
      },
      "deduplicated_rankings": {
        "bm25": ["original-corpus-id"],
        "minilm": ["original-corpus-id"],
        "haiku": ["original-corpus-id"]
      },
      "reference_measurements": {
        "source": "fresh paired control, warmed uncached backend",
        "request_latency_seconds": 0.0,
        "grouping_seconds": 0.0,
        "api_cost_usd": "0.0",
        "api_generations": 1,
        "retried": false,
        "fallback": false
      },
      "deduplicated_measurements": {
        "source": "fresh paired unique-publication route, warmed uncached backend",
        "request_latency_seconds": 0.0,
        "grouping_seconds": 0.0,
        "api_cost_usd": "0.0",
        "api_generations": 1,
        "retried": false,
        "fallback": false
      }
    }
  ]
}
```

Supply complete ordered corpus-ID lists (normally 100 IDs), not just the displayed
top ten. Every query must have the same nonempty stage inventory. Reference and
new lists may contain different candidates; they need not share an ID set.
Corpus IDs must be unique within each list. New-route publication groups must
also be unique; repeated new publications cause an error rather than being hidden.

The first five-query pilot is explicitly selected in advance: DRAFT-01,
DRAFT-12, DRAFT-22, DRAFT-25 and DRAFT-50. Historical runs can be retained as
additional provenance, but fresh paired measurements should populate the
reference fields when comparing runtime across the two implementations.

## Meaning of the comparison

- **Primary quality:** collapse both complete lists by verified publication
  identity, keeping the first occurrence. This treats the reference as a cheap,
  post-hoc deduplicated display control. Duplicate papers receive credit once.
- **Display coverage:** separately count duplicate positions in the actual raw
  top ten, and unique publications at the returned depth.
- **Judgments:** agreeing known alias grades supply one group label. If known
  grades disagree, leave the group unknown and report the conflict. Do not take
  the highest grade. Unknown aliases do not erase an agreeing known grade from
  the same verified publication.
- **Shared pool:** each query uses all its frozen labeled groups plus the union
  of every group returned by either method at any included stage. Newly returned
  papers with no grade remain unknown. Earlier nDCG numbers used a different
  pool/unit and are not directly comparable to these numbers.
- **Bounds:** use the preserved exact nDCG@10 and MRR@10 missing-label completion
  calculations. Exact paired differences share the same hypothetical labels.
  If the union of top-ten unknowns exceeds the enumeration guard, report the
  paired result unavailable; do not invent a delta or select a subset.
- **Secondary sensitivity:** corpus-ID nDCG/MRR bounds are included, with no alias
  label propagation. These can change merely because a different duplicate ID
  was selected and are not the primary publication-quality measure.
- **Recall:** no corpus-wide Recall@100 is claimed from the incomplete fresh AI
  judgment pool.
- **Latency/cost:** preserve supplied measurement objects; summarize numeric
  coverage and sum only recorded, known `api_cost_usd` values. Missing costs are
  flagged. The evaluator never initiates generations or reads credentials.

This is an exploratory follow-up using the existing AI judgments. It is not a new
human-validated or independent blind-test result.
