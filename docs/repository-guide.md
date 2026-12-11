# Repository guide

## Product code and research evidence

The default app is `TREC-COVID/web/server.py`. Its HTML/CSS/JavaScript is in
`TREC-COVID/web/public/`; `web/service.py` adapts the fixed `DedupCachedSearch`
engine without implementing a second retrieval algorithm.

The root Python modules inside `TREC-COVID/` are shared implementation and
experiment entry points. Older modules are still imported through the engine
inheritance chain, subprocess workers and source-signature checks. Moving them
would be a code refactor, invalidate artifact/cache signatures and require a
separate regression review. This publication keeps their paths and bytes intact.
`TREC-COVID/experiments/` provides a curated index and machine-readable catalogue;
`SciFact/experiments/` indexes the earlier dataset work.

| Folder or file | Purpose |
|---|---|
| `TREC-COVID/web/` | Current fixed-algorithm custom application |
| `TREC-COVID/app.py` | Preserved fixed-algorithm Streamlit application |
| `TREC-COVID/app_lab.py` | Preserved multi-version research interface |
| `TREC-COVID/experiments/` | Navigable experiment catalogue, not duplicate implementations |
| `TREC-COVID/results/` | Reports, metrics, rankings, judging labels and small provenance records |
| `TREC-COVID/resource_pilots/` | Resource and small-query pilot code/reports; checkpoints excluded |
| `SciFact/` | Earlier baseline, split review, held-out comparison and extensions |
| `Country Search/` | Earlier project, preserved separately |
| `docs/` | Current setup, experiment history and repository boundaries |

## What is published

Source and tests; dependency/version records; model/data provenance manifests;
completed evaluation reports and useful rankings; AI-judgment labels with their
limitations; local font/icon assets and attribution; the selected app screenshot.
Reports record the runs that happened, not a promise that every historical script
can rerun in an empty checkout. Some scripts intentionally refuse to overwrite
completed outputs. Old absolute paths describe the original workstation.

## What stays local

`.gitignore` excludes credentials and environment files, environments, downloaded
corpora/metadata/full text, model weights, serialized indexes/embeddings, PostgreSQL
storage, result/feedback databases, API payloads and paper fixtures, assistant tool
state/binaries, unrelated `output/` files, and redundant interface snapshots.
Bulk new-question paper captures, original comparison paper fixtures and raw
provider response directories also remain local; ID/rank tables and completed
comparison reports are retained. The 50 official deduplicated paper records used
by the web regression checks are included as selected test evidence.
Large `groups.json` / `member_evidence.json` publication maps are generated assets;
their build recipe and small manifests/audits remain published.

Excluded files are retained locally. In particular, `results/**/previous/`,
`streamlit_saved/` and `interface_before*/` are local rollback snapshots, not a
second copy of the application for GitHub. The actual baseline/current/research
source remains in Git, and existing commits preserve earlier published code.
The standalone interactive presentation in `presentations/` has a separate local
Git workspace and remains there; it is not embedded as a broken submodule. The
earlier tracked PowerPoint remains available.
Some old reports refer to these excluded local files; restore their matching
local artifacts before attempting that particular historical reproduction.

Do not use `git add .` blindly. Review staged filenames and sizes, scan the exact
staged contents for credentials, run the relevant checks, inspect the diff, then
commit and push. Never force-push to rewrite experiment history as cleanup.

## Evaluation integrity

Preserve dataset/split, query count, judgment convention, candidate depth, prompt,
model revision, timing boundary and cost definition with each report. Do not
combine five-query pilots with 50-query runs or missing-grade bounds with ordinary
point scores. Do not call the reused TREC-COVID topics an untouched final test.
No rankings, grades or performance figures were regenerated for repository cleanup.
