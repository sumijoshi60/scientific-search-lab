# Publication verification — 2026-12-11

This update publishes the current custom application and preserved experiment
implementations, with indexes for 27 TREC-COVID experiment families and the
earlier SciFact work. Shared runtime modules keep their existing paths. No
retrieval algorithm, model, prompt, search setting, saved grade or ranking was
changed for publication.

## Checks performed

- Compared 282 source/app files against their pre-cleanup hashes: unchanged.
- Exported the exact staged files to a separate temporary directory; the checks
  below ran there using the prepared workstation's existing Python environment.
  This validates included files, not a clean dependency installation on another OS.
- All 12 custom web tests passed, including exact preservation of 50 saved
  official-query rankings, fixed settings, cache/fallback display, sessions,
  feedback provenance and HTTP boundaries. The server tests use a fake engine.
- Another 36 publication-identity, result-cache, feedback and fixed Streamlit
  interface checks passed. Their model/network calls are mocked or forbidden.
- JavaScript syntax check passed for the published custom frontend.
- The prepared local server's `/api/status` endpoint reported `ready`.
  No new paid inference or quality evaluation was performed.
- New overview/setup/catalogue documentation links resolve to included paths.
- Scanned exact staged contents for recognizable provider/API tokens and private
  keys, and checked staged paths for private/generated directories: no findings.
- The excluded local files were not deleted. No environment file, private PDF,
  downloaded corpus/metadata, model weights, database storage, API payload
  directory, assistant binary or nested presentation Git workspace is included.

## Interpretation

See [setup](setup.md) for excluded local assets and operating-system assumptions.
Cloning the source does not restore the database, indexes, checkpoints or keys.
Historical reports may reference excluded local payloads or interface snapshots;
the completed reports/rankings, build recipes and relevant manifests remain.

The current README's quality/latency/cost values come from the cited completed
experiment. Reused official topics and AI-judged follow-ups are explicitly
identified; neither is represented as a new independent final test.
