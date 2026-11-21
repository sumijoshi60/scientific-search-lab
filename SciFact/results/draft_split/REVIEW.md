# Draft SciFact query split for ENG-16 review

Prepared by Codex on 2026-11-13 at the user's request. This is an agent-reviewed
proposal, not independent human validation or approval by Hritika/Dipesh.

Current workflow update: the user clarified that Linear is flexible guidance and
deferred review until the end. Earlier checkpoint language below records the
original proposal; it does not block current work. The full corpus has since been
downloaded and its qrel ID references validated successfully; see
`../data_validation.json`. The query groups and review decisions are unchanged.

## Proposed groups

| Group | Queries | Policy |
| --- | ---: | --- |
| Development | 619 | Original train queries without a reviewed related/uncertain path to final |
| Final | 300 | Official test query IDs preserved exactly |
| Set aside: related | 163 | Original train queries connected to final through related textual variants |
| Set aside: uncertain | 27 | Additional train queries connected through at least one uncertain link |

619 + 300 + 163 + 27 = 1,109 original queries. Every query has exactly one draft
role. No original text, qrel or split file has been changed. Set-aside queries are
excluded from tuning and evaluation under this proposal; they are not added to
the final test. Both eventual evaluation groups search all 5,183 corpus documents.
The corpus is now downloaded and checked locally (5,183 documents; no missing qrel references).

This is a custom reduced-development protocol. Report it explicitly when comparing
with work using all 809 official train queries. Preserving the official test IDs
does not make different tuning procedures equivalent.

## What was reviewed

1. All 156 cross-split pairs scoring at least 0.50 by word-set Jaccard.
2. Each of the 300 test queries' highest-scoring train matches, including below
   0.50. Combined with step 1, this yields 324 distinct cross-split pairs. Ties
   select the lowest numeric train ID; not every tied or second-best pair was read.
3. Within-train propagation checks: compare remaining development candidates to
   set-aside train queries. Review the highest match per remaining query if it
   scores at least 0.50; repeat after adding exclusions. This added 12 reviewed
   pairs across two passes. A final check found no unreviewed pair at or above
   0.50 connecting retained development to set-aside train queries.

Total: 336 pairs. Agent decisions: 176 related, 31 uncertain, 129 different.
These are pair counts, not numbers of queries. All decisions have a textual
reason in `reviewed_pairs.tsv`. Original candidate files retain their historical
pending fields; use `draft_split/reviewed_pairs.tsv` for the completed agent review.

## Decision rule

Related means a textual claim family: duplicates, paraphrases, negation or numeric
variants, reversed comparisons, and highly specific claim templates with entities,
contexts or endpoints substituted. This is broader than semantic equivalence:
contradictory versions can be related. It does not assert verified common source
provenance or scientific truth.

Sharing only a disease, protein, generic sentence template or outcome is not enough
to confirm a family. Where a specific mechanism, study context or endpoint relation
looked plausible but could not be established from text, mark uncertain. Uncertain
links conservatively trigger exclusion, not confirmed-family membership.

Connected components of related edges produce the confirmed textual families.
Reachability from final queries over related and uncertain edges produces the
precautionary exclusions. The manifest provides an ID path from final to each
set-aside query; each step can be looked up in the reviewed-pairs table.

## Examples for discussion

- Train 871 and test 870 have identical obesity/life-quality text: related.
- Train 638 and test 637 differ by negation in the same professional-input and
  homelessness claim: related.
- Train 178 and test 208 concern different breast-cancer factors (birth weight
  and CHEK2): different, despite Jaccard 0.50. Train 178 is nevertheless set aside
  because it relates to test 179 through another reviewed pair.
- Train 267 and test 641 rephrase the same cognitive-therapy/insomnia question
  with opposite effectiveness claims: related despite Jaccard about 0.286.
- Train 1269 and test 1270 exchange the roles in a comparison and have Jaccard 1.
  They are not identical sentences; word sets ignore order.
- Train 822 and test 823 share a mutation but concern different drugs. This is
  uncertain, so train 822 is set aside provisionally; its close train variant 825
  is also excluded through a related link.

## Checks and reproducibility

Run from the SciFact project root with
`.venv/bin/python prepare_draft_split.py`.

The builder verifies raw SHA-256 hashes, complete decision coverage, recomputed
pair scores, coverage of every original candidate and test query, exact preservation
of the official test IDs, disjoint draft roles, accounting for all input queries,
and absence of reviewed related/uncertain paths crossing development/final.
The summary records hashes of review inputs as well as raw data.

- `split_ids.json`: development, final and set-aside ID lists.
- `query_manifest.tsv`: all 1,109 queries, original split, proposed role and reason.
- `reviewed_pairs.tsv`: 336 explicit agent decisions, both texts, scores and reasons.
- `confirmed_textual_families.json`: components using related edges only.
- `summary.json`: counts, validation and provenance.

## Limitations and checkpoint

Jaccard ignores word order and repetitions, splits punctuation and decimal numbers,
and can miss synonyms, abbreviations and paraphrases. The additional nearest-match
review improved coverage but is not an exhaustive semantic comparison of all
242,700 pairs. Within-train coverage below 0.50 was not exhaustive either. The
retained development set is not certified free of all related final queries.

No retrieval results or evaluation metrics were used to select exclusions. Final
qrels were read only for query membership during this review. No results were
used for tuning, and no search experiment was run.

Related/uncertain decisions, especially entity/endpoint substitutions, remain useful
topics for the eventual review. The full corpus is loaded and its document IDs now
validate against qrels. Three complete query-to-document examples remain useful for
learning and presentation. The user has deferred review until the end; no Linear
checkpoint completion or external approval is claimed by this package.
