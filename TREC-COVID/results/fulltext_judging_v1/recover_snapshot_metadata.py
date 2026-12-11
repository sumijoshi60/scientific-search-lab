"""Recover only target CORD-UID metadata from the official July2020 snapshot."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from prepare_inventory import norm

HERE = Path(__file__).resolve().parent
URL = 'https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2020-07-16/metadata.csv'
MAX_BYTES = 300 * 1024 * 1024


def main():
    inventory = json.loads((HERE / 'inventory.json').read_text())
    targets = {r['paper_id']: r for r in inventory}
    path = HERE / 'metadata/cord19_2020-07-16_metadata.csv'
    if not path.exists():
        temp = path.with_suffix('.csv.partial')
        count = 0
        with urllib.request.urlopen(URL, timeout=30) as response, temp.open('wb') as output:
            expected = int(response.headers['Content-Length'])
            assert expected <= MAX_BYTES
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                count += len(block)
                assert count <= MAX_BYTES
                output.write(block)
            assert count == expected
        temp.replace(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    csv.field_size_limit(sys.maxsize)
    found = {}
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            uid = row['cord_uid']
            if uid in targets:
                found.setdefault(uid, []).append(row)
    records = []
    for uid, original in targets.items():
        rows = found.get(uid, [])
        exact = [r for r in rows if norm(r['title']) == norm(original['title'])]
        records.append(dict(paper_id=uid, original_title=original['title'],
                            title_verified=bool(exact), snapshot_rows=rows,
                            original_snapshot_uid_present=bool(rows)))
    (HERE / 'cord_metadata_targets.json').write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n')
    report = dict(source_url=URL, release='2020-07-16', fetched_utc=datetime.now(timezone.utc).isoformat(),
                  source_bytes=path.stat().st_size, source_sha256=digest.hexdigest(),
                  target_papers=424, matched_uids=len(found), exact_title_papers=sum(r['title_verified'] for r in records),
                  with_archived_fulltext_paths=sum(any(x.get('pdf_json_files') or x.get('pmc_json_files') for x in r['snapshot_rows']) for r in records),
                  official_source_documentation='https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/historical_releases.html',
                  corpus_or_search_settings_changed=False, paper_fulltexts_downloaded=0)
    (HERE / 'cord_metadata_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
