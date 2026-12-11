# Partial evaluation — full50 not yet complete

Completed and evaluated **19/50 queries**. Remaining queries are unrun, not fallbacks. Progress is checkpointed and the current best/Streamlit are unchanged.

This run uses one fixed free Nemotron model after a fresh live current-best68M/BM25 pipeline. Original top20 title/abstracts, strict JSON schema, ID validation, at most one corrective retry, then original-ranking fallback. No labels enter API requests; ranks21–100 remain unchanged.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete request s | Median s | p95 s |
|---|---:|---:|---:|---:|---:|---:|
| current_best | 0.7489 | 0.1026 | 0.8728 | 4.294 | 4.313 | 4.601 |
| nemotron_single | 0.8415 | 0.1026 | 1.0000 | 6.410 | 6.117 | 8.480 |

nDCG wins/ties/regressions on the completed queries: 15/2/2. Retries:0; fallbacks:0; reported cost:$0.00.

Added LLM stage mean:2.115s. Complete timings are paired actual elapsed measurements, not summed from old sessions. Preparation, administrative quota checks and browser rendering are excluded. Multiple free-quota sessions may have different machine/provider load, so their session IDs and dates are retained.

Metric rules: existing ir_measures providers and independent direct arithmetic; supplied graded relevance for nDCG, positive threshold>=1 for Recall/MRR, unjudged zero credit without declaring scientific irrelevance. These queries have been reused, so results remain exploratory.

No final all50 conclusion is available yet. These partial averages must not be compared directly with the previous all50 score0.8336.

Resume after free quota is available:

```sh
SciFact/.venv/bin/python TREC-COVID/run_nemotron_single_full.py --resume
```

The runner verifies existing files, skips completed query checkpoints and reserves two free calls before starting another query. It never purchases credits or selects a paid/model fallback. It stops for inspection on interrupted HTTP requests instead of silently duplicating them.

Latest free quota check: **1 request remaining**. A resumed session with insufficient quota sent **0** requests and left all19 completed checkpoints intact. Next query: **20**. User chose to remain free and resume later. No automated paid continuation or all50 completion is claimed.
