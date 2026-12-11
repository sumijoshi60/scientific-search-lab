"""Summarize native PostgreSQL pilot and verify existing project artifacts."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;OUT=ROOT/'results/postgres_pilot'
def read(name):return json.loads((OUT/name).read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

before=read('protected_before.json')
changed=[n for n,h in before.items() if sha(WORKSPACE/n)!=h]
assert changed==['.gitignore'],changed
preservation=dict(files_checked=len(before),changed_files=changed,existing_source_models_data_results_unchanged=True,
    scifact_country_search_streamlit_apps_unchanged=True)
(OUT/'preservation_check.json').write_text(json.dumps(preservation,indent=2)+'\n')
p=read('pilot.json');matched=read('matched_checks.json')
assert p['sample_records']==1000 and p['imported_ids_titles_text_match'] and p['index_valid']
assert len(p['query_records'])==150 and len(matched['records'])==30
settings=matched['settings'];sizes=p['sizes']
example=next(e for e in p['examples'] if e['query']=='dexamethasone')['top_results'][0]
def nodes(plan):
    yield plan.get('Node Type','')
    for child in plan.get('Plans',[]):yield from nodes(child)
index_seen=any('Bitmap Index Scan' in list(nodes(x['plan']['Plan'])) for x in p['plans'])
assert index_seen
hits=sum(r['hits_returned']>0 for r in p['query_records'] if r['round']==1)
summary=dict(pilot=p,matched_workload=matched,preservation=preservation,gin_observed_in_actual_plan=True)
(OUT/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
text=f'''# ENG-31: native PostgreSQL local resource pilot

## Outcome and scope

Installed {p['server_version']} through Homebrew and ran a separate 1,000-paper
PostgreSQL text-search pilot. Existing SciFact, Country Search and TREC-COVID
search applications, datasets, saved models and previous evaluations were not
modified. This is the installation/resource checkpoint for ENG-31; the full
corpus comparison and Streamlit integration are not implemented yet.

The data sample is the first 1,000 records in corpus source order, chosen without
queries or relevance judgments. Full-corpus SHA-256 was checked before reading it.
Every imported paper ID, title and abstract matched its source. All
{p['empty_abstracts_preserved']} empty abstracts were retained as empty strings.
The original source and its 171,332 papers remain intact.

## Installation and isolation

- PostgreSQL formula: `postgresql@18`, installed bottle version 18.6_1.
- Homebrew installed its required dependencies and updated ICU 78, libunistring
  and gettext; old versions were retained with automatic install cleanup disabled.
  Package metadata is in `installation.json`. No unrelated tap was trusted.
- Homebrew also initialized `/opt/homebrew/var/postgresql@18`; it remains unused.
- This lab cluster is separately stored in `TREC-COVID/data/postgres-eng31/pgdata`.
- Database: `{p['database']}`; table: `pilot.papers`.
- Connection: private local Unix socket `{p['running_connection']['socket']}`,
  socket port label {p['running_connection']['port']}, OS account `{p['running_connection']['user']}`.
- TCP listening is disabled (`listen_addresses=''`). Local authentication uses
  OS-user peer authentication. No passwords or cloud credentials are required.
- No login/background launch service was registered. Only this explicitly started
  lab server remains running; Docker and existing search servers were not changed.

## Configuration and resource observations

| Item | Value |
| --- | ---: |
| Shared-buffer cache budget | {settings['shared_buffers']['value']} |
| Work memory per applicable query operation | {settings['work_mem']['value']} |
| Maintenance memory setting | {settings['maintenance_work_mem']['value']} |
| Maximum connections | {settings['max_connections']['value']} |
| Parallel query workers per gather | {settings['max_parallel_workers_per_gather']['value']} |
| Pilot database, including catalogs | {sizes['database_bytes']/1024**2:.2f} MiB |
| Papers table and its indexes | {sizes['table_and_indexes_bytes']/1024**2:.2f} MiB |
| GIN text-search index | {sizes['gin_index_bytes']/1024**2:.2f} MiB |
| Whole isolated cluster, allocated disk at snapshot | {p['cluster_allocated_bytes']/1024**2:.2f} MiB |
| Highest sampled sum of PostgreSQL process RSS | {p['peak_sum_process_rss_bytes']/1024**2:.2f} MiB |

The table/index sizes are contained within the database size; they should not be
added together. Whole-cluster usage includes system databases and WAL and can grow
with later activity. Installation files, dependency bottles and the unused
Homebrew default cluster are additional disk costs.

Memory settings are budgets, not a total process-memory cap. The 0.5-second RSS
samples can miss short-lived peaks, count shared mappings multiple times and
reflect compressed/paged-out memory on macOS. They do not establish unique physical
RAM usage or full-corpus requirements. The small pilot did not fill the 128 MB
shared cache. Resource and latency results are limited to this local workload.

The successful import/vectorization took {p['build']['copy_and_vectorize_seconds']:.3f} s;
the GIN build took {p['build']['gin_build_seconds']:.3f} s. These timers include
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

- ID: `{example['document_id']}`
- Title: {example['title']}
- PostgreSQL rank score: {example['score']}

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
Only {hits}/50 topics returned any rows in the first round. This reflects the small
sample and strict AND matching, so those mostly empty-result times should not
be interpreted as evidence of full-corpus search quality or speed.

Concurrent Streamlit/neural-model load was not part of this pilot. At the final
health check, neither Streamlit port (8502/8503) was accepting connections; those
apps were not started or restarted as part of this database task. The PostgreSQL
socket was accepting connections and confirmed exactly 1,000 imported rows.

A separate matching-term workload used 10 terms for three rounds (30 searches).
Every term matched papers: candidate counts ranged from
{min(matched['candidates'].values())} to {max(matched['candidates'].values())}.
For example, “study” matched {matched['candidates']['study']} papers and “infection”
matched {matched['candidates']['infection']}.

| Matched-query timing | Median | 95th percentile |
| --- | ---: | ---: |
| Client wall time, including fresh psql process/connection | {matched['client_timings']['median_ms']:.2f} ms | {matched['client_timings']['p95_ms']:.2f} ms |
| Separate EXPLAIN ANALYZE server execution | {matched['server_timings']['median_ms']:.3f} ms | {matched['server_timings']['p95_ms']:.3f} ms |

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
/opt/homebrew/opt/postgresql@18/bin/psql -h {p['running_connection']['socket']} -p {p['running_connection']['port']} -d {p['database']}
```

Runtime data, CSV and logs under `data/postgres-eng31/` are ignored by Git.
The pilot and matched-query scripts refuse to overwrite completed reports or a
populated database. Start a separately named experiment for future measurements.

## Preservation and evidence

Hashes matched for {len(before)} previously existing project/model/result files;
the only changed pre-existing file is `.gitignore`, adding the new runtime folder.
New scripts and this report are separate additions. The existing Streamlit apps
were not edited or restarted. No Linear update or GitHub push was made.

`pilot.json`, `matched_checks.json`, `installation.json`, `comparison.json`, logs,
query plans and `preservation_check.json` contain raw evidence. PostgreSQL guidance:
[macOS installation](https://www.postgresql.org/download/macosx/),
[stored text vectors and GIN indexes](https://www.postgresql.org/docs/18/textsearch-tables.html),
[query and ranking controls](https://www.postgresql.org/docs/18/textsearch-controls.html).
'''
(OUT/'REPORT.md').write_text(text)
print('Pilot report saved. Protected files:',len(before),'matched-query median ms:',matched['client_timings']['median_ms'])
