# Running the local application

The existing demo was tested on an Apple Silicon Mac with project-specific local
Python environments and PostgreSQL. The repository is source plus research
evidence, not a self-contained deployment bundle. The current database startup
script expects the existing project-owned Homebrew PostgreSQL installation;
porting infrastructure to another OS is separate work.

## Existing prepared workstation

From the repository root:

```sh
# Start the existing database; its private Unix socket has TCP disabled.
SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start

# Custom HTML frontend and local JSON server.
SciFact/.venv/bin/python TREC-COVID/web/server.py
```

Open http://127.0.0.1:8512/. Stop the web process with Ctrl+C.
`GET /api/status` reports `preparing`, `ready` or `unavailable` without running
inference. Model preparation includes local warm-up and a model-access metadata
check, not a paid reranking request. An uncached Search may send the question
and candidate titles/abstracts to Anthropic. Existing validation, retry/fallback
and per-engine spending limits remain in force; see the [app guide](../TREC-COVID/web/README.md).

The preserved fixed Streamlit app is `TREC-COVID/app.py` (port8503). Its research
comparison interface is `TREC-COVID/app_lab.py` (port8504). See the
[TREC-COVID guide](../TREC-COVID/README.md) for their commands. Running more than
one server creates separate in-memory engines and spending reservations.

## Fresh checkout: required local assets

A clone does **not** contain the following. Restore matching trusted artifacts
or follow the recorded builders and acquisition records before starting search.
Do not regenerate artifacts over existing results without inspecting the script.

| Requirement | Source / recipe / record |
|---|---|
| Main Python environment | [SciFact dependencies](../SciFact/requirements-experiments.txt), [locked packages](../SciFact/requirements-experiments-lock.txt) |
| Separate neural environment | [Recorded neural dependencies](../TREC-COVID/results/tinybert_rerank/requirements-neural-lock.txt); persistent worker code specifies the environment path |
| PostgreSQL worker environment | [Recorded PostgreSQL dependencies](../TREC-COVID/results/postgres_full/requirements-postgres-lock.txt) |
| Full TREC-COVID corpus, queries and qrels | [Acquisition manifest](../TREC-COVID/results/download_manifest.json), [dataset guide](../TREC-COVID/README.md) |
| Project PostgreSQL database | `postgres_pilot.py --start`, `build_postgres_full.py`; [full-corpus report](../TREC-COVID/results/postgres_full/REPORT.md) |
| PostgreSQL-built index assets | `prepare_postgres_index_source.py`, `build_postgres_indexes.py`, `finalize_postgres_indexes.py`; [build report](../TREC-COVID/results/postgres_index_build/REPORT.md) |
| Selected title/abstract BM25 model | `run_quality_lexical.py`; [fixed experiment protocol](../TREC-COVID/results/ndcg_improvement/protocol.json) and [selection summary](../TREC-COVID/results/ndcg_improvement/lexical_summary.json) |
| Pinned MiniLM checkpoint | `download_quality_minilm.py`; [checkpoint manifest](../TREC-COVID/resource_pilots/cross_encoder_minilm/model_manifest.json) |
| Publication identity map | `build_publication_groups.py`; [manifest](../TREC-COVID/results/publication_dedup_v1/grouping_v2/manifest.json). Requires the recorded CORD-19 metadata snapshot plus original corpus and verified index identity |
| Private Claude configuration | `SciFact/.venv/bin/python TREC-COVID/claude_credentials.py setup` (interactive hidden input; never put a real key in Git) |

Several download/build scripts refuse to overwrite existing manifests or output
directories. A published manifest is evidence of a pinned artifact, not the
artifact itself. Historical result files may be required by an evaluator. A
fresh reproduction therefore needs the corresponding assets and an intentionally
prepared output location; it is not a one-command install. Keep provider/model
versions and recorded checksums when reproducing a particular result.

## Checks without paid calls

```sh
SciFact/.venv/bin/python -m unittest discover -s TREC-COVID/web -p test_web.py -v
node --check TREC-COVID/web/public/app.js
```

These tests use a fake engine and the published 50 saved unique-publication
rankings. A separate live readiness/cached-search check verifies the prepared
local installation. Tests never need a real API key. Downloaded models, local
feedback, cached searches and private credentials must remain outside Git.
