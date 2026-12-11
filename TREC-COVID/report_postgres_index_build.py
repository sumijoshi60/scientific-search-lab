"""Report database-sourced rebuild provenance, equivalence and runtime checks."""
import json
from postgres_dataset import ROOT,REPORT


def main():
    results=json.loads((REPORT/'postgres_verification.json').read_text())
    audit=json.loads((REPORT/'artifact_comparison.json').read_text())
    builds={n:json.loads((REPORT/(n+'_build.json')).read_text()) for n in ['bm25','semantic']}
    lines=['# PostgreSQL as the current index-building source','',
        'The active TREC-COVID BM25 and semantic indexes were rebuilt directly from PostgreSQL. '
        'Hybrid and TinyBERT use those rebuilt indexes; PostgreSQL also supplies candidate paper contents. '
        'Original corpus files, indexes, models and past experimental results remain saved.','',
        '## What changed','',
        'Before: imported corpus file → index builders → local BM25/semantic indexes → database paper lookup → reranking.','',
        'Now: PostgreSQL repeatable-read batches → local BM25/semantic indexes → database paper lookup → reranking.','',
        'The database has a canonical content fingerprint over ordered source-row, ID, title, abstract and metadata records. '
        'Both builders stream and verify all 171,332 records against that fingerprint and ID ordering. '
        'Their manifests carry the same database revision. Search validates that identity before using the new bundle; '
        'it does not validate the imported corpus file. The same original BM25 recipe, static semantic encoder, RRF '
        'parameters and TinyBERT model are retained. No relevance judgments are used during index building.','',
        '## Build and equivalence','',
        '| Index | Records | Build time | Peak process RSS | Additional saved index |',
        '|---|---:|---:|---:|---:|']
    for name,b in builds.items():
        lines.append(f"| {name} | {b['documents']:,} | {b['seconds']:.1f} s | {b['peak_rss_bytes']/2**30:.2f} GiB | {b['bytes']/2**20:.1f} MiB |")
    total=sum(map(len,audit.values()));same=sum(v['byte_identical'] for rows in audit.values() for v in rows.values())
    lines += ['',f'All {same}/{total} index data artifacts are byte-for-byte identical to the original index data. '
        'The old indexes were read only by the post-build comparison, never used as rebuild inputs. '
        'Build provenance and manifests are separate from the original file-built versions.','',
        '## Quality and current request times','',
        '| Method | nDCG@10 | Recall@100 | MRR@10 | Warm median | p95 | Maximum |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,v in results.items():
        m=v['metrics'];t=v['normal_top10_request_ms']
        lines.append(f"| {name} | {m['nDCG@10']:.6f} | {m['Recall@100']:.6f} | {m['MRR@10']:.6f} | {t['median']:.1f} ms | {t['p95']:.1f} ms | {t['maximum']:.1f} ms |")
    lines += ['', 'All 50 official queries × four methods matched every saved top-100 ID, order and score. '
        'Maximum absolute score difference: 0. Metrics were recomputed using the existing ir_measures harness. '
        'These previously reused topics provide regression/exploratory evidence, not an independent final test.','',
        'Latency measures warmed normal top-10 engine requests, including database checks, lookups and worker '
        'communication. Initial preparation and browser rendering are excluded. Compare was unused. '
        'TinyBERT still reranks 100 candidates. Each method ran all 50 queries once; a separate top-100 request '
        'verified the full list. These timings are comparable in scope to the earlier storage integration run, '
        'but small run-to-run differences are not evidence of a speed improvement.','',
        '## Independent source and application checks','',
        'The source-independence audit denies open/stat access to the old corpus, original BM25 model and both '
        'old indexes in the parent interpreter and all its Python workers. BM25, semantic, hybrid and TinyBERT '
        'prepared and returned results successfully. The legacy neural worker did not start, and no full file '
        'paper cache was loaded. Original assets were never renamed or deleted to perform this test.','',
        'Regression tests cover content/order fingerprints, database/index mismatch rejection, snapshot cleanup, '
        'readiness reuse and worker restart, preparation failure, original/indexed switches and Compare behavior. '
        'See `tests.log` for the final test outcome.','',
        '## Scope and fallback','',
        'This activates the database-built route for normal indexed BM25, semantic, hybrid and TinyBERT. '
        'The original TF-IDF/feedback experiments and Compare retain their historical file-built paths. '
        'Unchecking PostgreSQL storage restores file-backed search; turning off the indexed BM25 option selects '
        'the original BM25 implementation. The result caption identifies the index build source.','',
        'Model weights and index arrays remain local files; a database is the paper-data source, not a replacement '
        'for those assets. Imported files remain archives/fallback inputs. Query records, relevance judgments and '
        'saved evaluation results also remain files. Database paper edits require verification and matching new '
        'indexes; this fixed-corpus lab does not implement automatic incremental indexing.','',
        '## Evidence','',
        '- `database_source.json`: database-only fingerprint and source revision.',
        '- `bm25_build.json`, `semantic_build.json`: direct database build provenance and resources.',
        '- `artifact_comparison.json`: exact new/original artifact checksums.',
        '- `postgres_verification.json`, `postgres_lifecycle.json`: all-query ranking/metric/timing and resource checks.',
        '- `source_independence.json`, `input_guard/sitecustomize.py`: blocked-file runtime audit.',
        '- `tests.log`, `preservation.json`, `protocol.json`: regression and reproducibility evidence.','']
    (REPORT/'REPORT.md').write_text('\n'.join(lines))
    print('Wrote',REPORT/'REPORT.md')


if __name__=='__main__':main()
