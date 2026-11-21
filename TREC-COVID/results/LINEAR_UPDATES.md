# Suggested Linear updates (not posted)

## ENG-26 / 15.1 — Run search on TREC-COVID

Suggested status: **Done** for the technical run.

> Completed full-corpus TREC-COVID comparison on 171,332 papers and all 50 packaged
> queries. Original -> SciFact-selected log-TF + stemming: nDCG@10 0.3992 -> 0.3117;
> Recall@100 0.0804 -> 0.0614; MRR@10 0.5739 -> 0.5085. Saved top-100 rankings,
> per-query/aggregate metrics, comparable retrieval latency, build/evaluation runtime,
> peak memory, configurations and hashes. Every ranking reproduced after reload;
> library metrics agreed with direct arithmetic. Raw -1 entries handled as unjudged.
> Original indexes and SciFact/Country Search preserved. Separately, Sumit authorized
> three exploratory variants on the reused queries; their results are labeled as
> exploratory and do not replace the frozen comparison.

## ENG-27 / 15.2 — Explain results and limitations

Suggested status: **In Progress / ready for feedback**.

> Draft reports and separate SciFact/TREC-COVID tables are ready. The SciFact-selected
> improvement did not transfer. Three weakest fixed-improved queries (1, 2, 3) were
> inspected with actual titles, labels and ranks. The weather query exposes
> metaphorical "weathering the storm" matches; unjudged coverage and cutoff effects
> are recorded. Paired query-bootstrap intervals use 5,000 draws, seed 20261116.
> All 50 queries form one shared-relevant-paper connected component, so cluster
> intervals are not estimable. Exploratory BM25 had the strongest observed scores
> (nDCG@10 0.5755, Recall@100 0.0937, MRR@10 0.7580), with substantially higher
> latency/memory. Selection remains exploratory; independent confirmation is needed.
> Awaiting feedback on findings and limitations.

## ENG-28 / 15.3 — Present and hand over

Suggested status: **In Progress** if tracking preparation; **not Done**.

> Prepared a saved-model search CLI, pinned dependencies, reproduction/audit
> instructions, frozen and exploratory model artifacts, rankings, per-query results,
> leaderboard and short summary report. Eight tests pass. The initial stop-word
> sparse-mask validation failure and its representation-only repair are retained.
> Remaining: live demonstration, feedback/questions and Hritika/Dipesh handover
> acceptance. No external review or acceptance is claimed.
