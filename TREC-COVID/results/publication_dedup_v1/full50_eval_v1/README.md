# Full-50 offline evaluator

The helper makes no network/model calls and never changes rankings or judgments.
Run only after all 100 fixed query/mode results and the v4 evidence amendment are
ready:

```sh
SciFact/.venv/bin/python -B \
  TREC-COVID/results/publication_dedup_v1/full50_eval_v1/evaluate_full50.py \
  --input TREC-COVID/results/publication_dedup_v1/full50_v1/input.json \
  --after-labels TREC-COVID/results/publication_dedup_v1/full50_judging_v1/ai_relevance_judgments_v4.json \
  --protected-manifest TREC-COVID/results/publication_dedup_v1/full50_v1/protected_before.json
```

The default before-label version is the preserved v3 file. All 50 question IDs,
question texts, three stages, and both 100-ID variants are required. Previous
known judgment dictionaries and all old pairs must survive exactly. Judging may
only refine the common returned-publication pool. A new contradiction to a
previously known group label stops evaluation for explicit review.

Primary quality collapses each full ranking to distinct publications before
selecting its top ten. This gives the original a strong display-only deduplication
control; actual raw duplicate slots are reported separately. The approved
secondary actual-display metric keeps the original screen positions and gives
later copies zero additional gain. Its temporary zero slots are never written
as qrels. Both use the same publication-pool ideal ranking.

Outputs go to `final/`: before/after metric JSON, combined `comparison.json`,
`REPORT.md`, and `verification.json`. Exact paired differences use shared unknown
labels; an exceeded enumeration guard is reported unavailable. Win/loss counts
use only decidable interval signs. There is no midpoint selection, subset
substitution, confidence-interval claim, or corpus-wide recall claim.

Latency includes mean, median, linear empirical P95, maximum and coverage. Known
API usage costs, missing billing coverage, retries and fallbacks stay explicit.
Input/evidence/protection hashes are checked before and after recomputation.

`self_check.py` contains seven small in-memory guard/math checks;
`readiness_audit.json` records the independent code review before final results.
