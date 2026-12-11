# ENG-31: native PostgreSQL local resource pilot

## Outcome and scope

Installed postgres (PostgreSQL) 18.6 (Homebrew) through Homebrew and ran a separate 1,000-paper
PostgreSQL text-search pilot. Existing SciFact, Country Search and TREC-COVID
search applications, datasets, saved models and previous evaluations were not
modified. This is the installation/resource checkpoint for ENG-31; the full
corpus comparison and Streamlit integration are not implemented yet.

The data sample is the first 1,000 records in corpus source order, chosen without
queries or relevance judgments. Full-corpus SHA-256 was checked before reading it.
Every imported paper ID, title and abstract matched its source. All
42 empty abstracts were retained as empty strings.
The original source and its 171,332 papers remain intact.

## Installation and isolation

- PostgreSQL formula: `postgresql@18`, installed bottle version 18.6_1.
- Homebrew installed its required dependencies and updated ICU 78, libunistring
  and gettext; old versions were retained with automatic install cleanup disabled.
  Package metadata is in `installation.json`. No unrelated tap was trusted.
- Homebrew also initialized `/opt/homebrew/var/postgresql@18`; it remains unused.
- This lab cluster is separately stored in `TREC-COVID/data/postgres-eng31/pgdata`.
- Database: `search_bench_eng31_pilot`; table: `pilot.papers`.
- Connection: private local Unix socket `/private/tmp/search-bench-eng31-pg-501`,
  socket port label 55431, OS account `sumitjoshi`.
- TCP listening is disabled (`listen_addresses=''`). Local authentication uses
  OS-user peer authentication. No passwords or cloud credentials are required.
- No login/background launch service was registered. Only this explicitly started
  lab server remains running; Docker and existing search servers were not changed.

## Configuration and resource observations

| Item | Value |
| --- | ---: |
| Shared-buffer cache budget | 128MB |
| Work memory per applicable query operation | 8MB |
| Maintenance memory setting | 64MB |
| Maximum connections | 10 |
| Parallel query workers per gather | 0 |
| Pilot database, including catalogs | 11.92 MiB |
| Papers table and its indexes | 4.23 MiB |
| GIN text-search index | 1.17 MiB |
| Whole isolated cluster, allocated disk at snapshot | 51.74 MiB |
| Highest sampled sum of PostgreSQL process RSS | 24.27 MiB |

The table/index sizes are contained within the database size; they should not be
added together. Whole-cluster usage includes system databases and WAL and can grow
with later activity. Installation files, dependency bottles and the unused
Homebrew default cluster are additional disk costs.

Memory settings are budgets, not a total process-memory cap. The 0.5-second RSS
samples can miss short-lived peaks, count shared mappings multiple times and
reflect compressed/paged-out memory on macOS. They do not establish unique physical
RAM usage or full-corpus requirements. The small pilot did not fill the 128 MB
shared cache. Resource and latency results are limited to this local workload.

The successful import/vectorization took 0.289 s;
the GIN build took 0.081 s. These timers include
the psql client process used to submit each operation, not Homebrew installation
or cluster initialization.

## How search works in this pilot

Each row stores the original paper ID, title and abstract. PostgreSQL creates a
stored English `tsvector` from title plus abstract, indexed using GIN. The query
uses `plainto_tsquery('english', ...)`; surviving normalized words are combined
with AND. Matching rows are ranked by `ts_rank_cd` (normalization 0), then paper
ID under C collation for deterministic ties. There is no title boost or BM25
extension. This ranking differs from our BM25; identical relevance scores/order
are not the acceptance criterion for this new backend.

The query **dexamethasone** returned the actual sample paper:

- ID: `c8snsa4z`
- Title: Relapsing macrophage activating syndrome in a 15-year-old girl with Still's disease: a case report
- PostgreSQL rank score: 0.1

This is a keyword-match example, not a judgment that the paper answers an official
COVID-19 claim. Saved plans confirm PostgreSQL actually used the GIN index for
selective searches. The planner was not forced to use it; common queries may
choose a sequential scan on a small table.

The import initially revealed that empty CSV cells become NULL by default.
`FORCE_NOT_NULL(title,abstract)` corrected this while keeping all papers. The retry
was allowed only after confirming the owned pilot table contained zero rows;
no existing data or other database was dropped or replaced. The initial failure
is retained in `initial_import_issue.log`.

## Timing checks

All 50 official topics were exercised three times against the 1,000-paper sample.
Only 1/50 topics returned any rows in the first round. This reflects the small
sample and strict AND matching, so those mostly empty-result times should not
be interpreted as evidence of full-corpus search quality or speed.

Concurrent Streamlit/neural-model load was not part of this pilot. At the final
health check, neither Streamlit port (8502/8503) was accepting connections; those
apps were not started or restarted as part of this database task. The PostgreSQL
socket was accepting connections and confirmed exactly 1,000 imported rows.

A separate matching-term workload used 10 terms for three rounds (30 searches).
Every term matched papers: candidate counts ranged from
32 to 433.
For example, “study” matched 433 papers and “infection”
matched 419.

| Matched-query timing | Median | 95th percentile |
| --- | ---: | ---: |
| Client wall time, including fresh psql process/connection | 23.27 ms | 26.36 ms |
| Separate EXPLAIN ANALYZE server execution | 2.981 ms | 3.398 ms |

Server timings come from separate subsequent instrumented executions; they are
not a component to subtract from the client timing to obtain exact network time.
Both runs use local sockets. The client measure includes program startup, new
connection, query execution, output transfer and JSON parsing. A persistent Python
connection would have a different overhead; it has not been implemented yet.

No nDCG, Recall or MRR evaluation was performed on this incomplete corpus. These
latencies should not be compared with the existing full-corpus BM25/hybrid timings.

## Next review checkpoint

The native PostgreSQL pilot runs within a modest local resource budget, so a
larger experiment is feasible to investigate. Before loading all 171,332 papers,
agree on query matching (strict AND versus broader matching), text configuration
and ranking settings. Then perform a separately recorded full-corpus build,
measure actual storage/RAM and evaluate quality and speed using the supplied
judgments. No full-corpus indexing or automatic tuning was started here.

## Run and stop

From the workspace root, these affect only the owned lab cluster:

```sh
SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start
SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --stop
```

To connect manually:

```sh
/opt/homebrew/opt/postgresql@18/bin/psql -h /private/tmp/search-bench-eng31-pg-501 -p 55431 -d search_bench_eng31_pilot
```

Runtime data, CSV and logs under `data/postgres-eng31/` are ignored by Git.
The pilot and matched-query scripts refuse to overwrite completed reports or a
populated database. Start a separately named experiment for future measurements.

## Preservation and evidence

Hashes matched for 838 previously existing project/model/result files;
the only changed pre-existing file is `.gitignore`, adding the new runtime folder.
New scripts and this report are separate additions. The existing Streamlit apps
were not edited or restarted. No Linear update or GitHub push was made.

`pilot.json`, `matched_checks.json`, `installation.json`, `comparison.json`, logs,
query plans and `preservation_check.json` contain raw evidence. PostgreSQL guidance:
[macOS installation](https://www.postgresql.org/download/macosx/),
[stored text vectors and GIN indexes](https://www.postgresql.org/docs/18/textsearch-tables.html),
[query and ranking controls](https://www.postgresql.org/docs/18/textsearch-controls.html).
