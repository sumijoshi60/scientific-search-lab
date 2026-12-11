"""Summarize the separate storage-integration measurements without ranking tuning."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/postgres_storage'


def main():
    pg=json.loads((OUT/'postgres_verification.json').read_text())
    files=json.loads((OUT/'files_verification.json').read_text())
    lines=['# PostgreSQL storage with the existing TREC-COVID search', '',
        'All 171,332 IDs, titles, abstracts and metadata records were verified against the source corpus. '
        'PostgreSQL supplies normal BM25, semantic, hybrid and TinyBERT paper records. '
        'The frozen local indexes and models still calculate rankings. Original files and all saved rankings remain available.', '',
        'For hybrid + TinyBERT: local BM25 top 1,000 + semantic top 1,000 → unchanged RRF → '
        'batch-fetch the top 100 paper records from PostgreSQL → unchanged TinyBERT reranking → display results. '
        'The database text is supplied before reranking, rather than just replacing titles afterwards.', '',
        '## Quality and warmed normal-search time', '',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Files median | PostgreSQL median | PostgreSQL p95 | PostgreSQL max |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in pg:
        p=pg[name];f=files[name];m=p['metrics'];t=p['normal_top10_request_ms']
        assert p['metrics']==f['metrics']
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | "
            f"{f['normal_top10_request_ms']['median']:.1f} ms | {t['median']:.1f} ms | {t['p95']:.1f} ms | {t['maximum']:.1f} ms |")
    lines += ['', 'Every method was checked on all 50 official queries against its saved top-100 IDs, order and scores. '
        'The nDCG@10, Recall@100 and MRR@10 values were recomputed using the existing ir_measures evaluation. '
        'All rankings matched; maximum absolute score differences are recorded in the verification JSON files. '
        'The official queries have already been reused, so these are regression checks and exploratory measurements, not a fresh final test.', '',
        'Times cover a normal top-10 engine request, including database snapshot checks, record-worker communication '
        'and lookups; they exclude prior preparation and browser rendering. Compare was unused. '
        'Each store ran in its own process, sequentially, with one warmed request per query per method. '
        'A separate top-100 request verified each full ranking and was excluded from the reported top-10 timing. '
        'TinyBERT still reranks 100 candidates. These timings vary with machine load; database storage is not a relevance improvement or a promise of lower latency.', '',
        '## Storage and recovery', '',
        'One read-only persistent PostgreSQL connection is isolated in `.venv-postgres`; the Streamlit environment was not changed. '
        'Each request holds one repeatable-read snapshot and batches its lookups by paper ID. '
        'Only request-local fetched records are memoized; the default indexed PostgreSQL path does not load the full paper text corpus into the app. '
        'Models, embeddings, queries, judgments and saved result files remain separate.', '',
        'Paper-table writes invalidate a verified corpus revision. An unverified revision or missing ranked paper produces a visible failure. '
        'The application role cannot update papers. The worker can restart after an exit. '
        'Uncheck **Use PostgreSQL paper storage** to use the original file-backed pipeline. '
        'Legacy methods and Compare retain file storage and their existing ranking rules.', '',
        'The project database uses only its private Unix socket, with TCP disabled. Start it from the workspace root:', '',
        '```sh', 'SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start', '```', '',
        '## Evidence', '',
        '- `migration.json`: full source-record verification, including metadata.',
        '- `postgres_verification.json` / `files_verification.json`: per-query timings and recomputed metrics.',
        '- `*_lifecycle.json`: one encoder, index and reranker load per process.',
        '- `database_boundaries.json`: read-only role and corpus invalidation checks; mutation check rolled back.',
        '- `interface_smoke.json`: actual Streamlit test of PostgreSQL search and file fallback.',
        '- `tests.log`, `preservation.json`: regression tests and preservation checks.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print('Wrote',OUT/'REPORT.md')


if __name__=='__main__':main()
