# Saved-ranking publication comparison

This is a separate analysis of the original50 official TREC-COVID topics. It
does not replace the original document-ID benchmark, edit official judgments,
change an application default or make any model/network/API call.

```sh
SciFact/.venv/bin/python -B \
  TREC-COVID/results/publication_dedup_v1/official50_publication_v1/evaluate.py \
  --input TREC-COVID/results/publication_dedup_v1/official50_v1/input.json \
  --protected-manifest TREC-COVID/results/publication_dedup_v1/official50_publication_v1/protected_before.json \
  --initialize-only
# Run the same command without --initialize-only after reviewing protocol.json.
```

The protocol and source hashes are frozen before metric calculation. Outputs
remain under this folder's `final/`. `self_check.py` contains small exhaustive
fixtures, including an independent Recall-bound check against every binary
completion and nDCG/MRR checks against ternary completions.

Late filtering stable-collapses the entire saved original100-ID ranking,
retaining its first actual record per publication, and takes the first10 unique
publications for display. The early route uses its saved100 unique publications.
Late filtering has fewer than100 available publications; there is no invented
backfill or additional search to equalize the distinct-publication depth.

One query–publication grade is derived from agreeing supplied alias grades.
Any known disagreement becomes unresolved over0/1/2, even an observed1versus2
disagreement; entirely unjudged returned groups also stay unknown. No maximum
or minimum alias grade is selected and no new AI relevance grade is produced.

Both routes share the exact same pool: all nonnegative official qrel publication
groups plus the union of their returned publication sets. nDCG@10, MRR@10 and
pooled publication Recall@100 are bounded over all completions. Paired bounds
share the same unknown labels. These are missing-label bounds, not confidence
intervals. Unjudged, unreturned corpus publications are outside this pool, so
the Recall bounds are not corpus-wide recall.

Saved backend latency and API cost are historical observations from the same
preserved paired run. Pure late-filter CPU processing is measured separately;
no new complete-request latency or model cost is claimed. Additional API cost
for this analysis is zero. Previous official metrics and application versions
remain unchanged.
