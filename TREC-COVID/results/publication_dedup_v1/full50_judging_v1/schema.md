# Full-50 top-ten judging workflow

Only files in this new folder are written. Existing v3 labels, guides, sources,
rankings and runtime code remain read-only. No network or paid model calls occur.

Run from the workspace root:

```sh
SciFact/.venv/bin/python -B TREC-COVID/results/publication_dedup_v1/full50_judging_v1/workflow.py build
SciFact/.venv/bin/python -B TREC-COVID/results/publication_dedup_v1/full50_judging_v1/workflow.py validate
# After all 100 fixed search files and source attempts are finalized:
SciFact/.venv/bin/python -B TREC-COVID/results/publication_dedup_v1/full50_judging_v1/workflow.py build --finalize
SciFact/.venv/bin/python -B TREC-COVID/results/publication_dedup_v1/full50_judging_v1/workflow.py assemble
```

## Eligibility and artifacts

`inventory.json` is a list of unknown query-publication groups in the union of
raw Haiku top10 and top10 after stable collapse of each complete100 ranking,
for both variants. Each item has `target_key`, `query_id`, `publication_group`,
`returned_paper_ids`, `publication_alias_ids`, `eligibility_positions`,
`eligible_pairs` and selected-source/packet fields. Known agreeing aliases skip;
conflicting known labels remain unknown in `conflicting_groups.json`.

`retrieval_targets.json` contains `publication_group`, `query_id`, `title`, full
original corpus `aliases` records, `target_key`, reason and prior override. The
same publication can appear for several questions; retrieve once and reuse it.

`private_packet_mapping.json` maps an opaque packet to its target group, query,
eligible pairs and verified source binding. Judges must not read this mapping.
`source_index.json` maps target keys to source path/hash/scope and source proof.
`judge_packets/JG-*.json` contains only title, source completeness, located blocks
and the unchanged question guide. One immutable packet per source/query avoids
mutating packets while late runner queries arrive. `source_locks.json` preserves
any published non-null decision; a null abstract decision may be supplemented
with verified full text. Old packet artifacts remain saved.

## Parent-owned new full-text override

Root owns `retrieve_additional_sources.py` and `metadata/public_source_fetches/`.
An override file is named:

```
retrieval_records/{sha256(publication_group.encode()).hexdigest()[:24]}.json
```

Accessible override shape:

```json
{
  "publication_group": "pub:opaque-group-key",
  "status": "accessible",
  "source_path": "TREC-COVID/results/publication_dedup_v1/full50_judging_v1/sources/source.json",
  "source_sha256": "actual-file-sha256",
  "source_url": "https://verified-primary-source/...",
  "source_document_id": "original-corpus-id-or-null",
  "identity_verified": true,
  "version_verified": true,
  "provenance": {}
}
```

The source must be JSON inside this folder's `sources/`, with `title`,
`completeness.substantive_body=true`, no nonempty `version_risks`, and `blocks`:
each block has `locator`, `kind`, `section_path`, `text`, optional table fields.
Root attests exact identity/version. A failed override has the same group plus
`status: unavailable/ambiguous`, `reason`, and attempted-route provenance. It
does not force a grade. A blocked/paywalled route need not be repeated merely
because another query references the same publication.

Prior verified full text is preferred and remains at its protected old path;
its old binding and retrieval-record hashes are checked. Otherwise the longest
usable original abstract among verified aliases is supplied. Abstract length
selects evidence only and never determines the relevance grade.

## Judgments and output

`judge_instructions.txt` defines exact output format. `validate` requires one
decision per supplied query,0/1/2/null, exact short evidence and unique locators.
Abstract quotations are allowed only for abstract packets. A source scope of
full text requires body/table/caption evidence. No title-only or reference-only
grading is allowed.

Assembly writes `ai_relevance_judgments_v4.json/.csv`, `ai_qrels_v4.tsv` (known
grades only), `ungraded_v4.csv`, `judgment_changes.json`, and
`source_and_merge_verification.json`. Every existing non-null dictionary and
every non-target row is preserved exactly. Existing null aliases can receive
the same verified-publication decision, and newly returned IDs are appended;
corpus identities are never merged. New unavailable pairs remain null.

Collection finalization seals inventory, mapping, sources and ranking hashes.
Every current packet must be validated before assembly. No metric is computed
by these helpers; root's evaluator compares both methods against the same v4
publication pool and can verify interval refinement separately.
