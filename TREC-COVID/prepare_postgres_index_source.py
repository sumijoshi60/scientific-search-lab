"""Fingerprint the database itself under a lock; never read an import corpus file."""
import json
from time import perf_counter

from postgres_dataset import DatasetDigest,REPORT
from postgres_search import connect


def main():
    tick=perf_counter();digest=DatasetDigest()
    with connect() as conn, conn.transaction():
        conn.execute('LOCK TABLE lab.papers IN SHARE MODE')
        row=conn.execute('SELECT documents,revision,verified_revision,ordered_ids_sha256 FROM lab.corpus_manifest').fetchone()
        if row is None or row[1]!=row[2]:raise ValueError('Database dataset revision is not verified')
        conn.execute('ALTER TABLE lab.corpus_manifest ADD COLUMN IF NOT EXISTS content_sha256 text')
        with conn.cursor(name='fingerprint_database') as cursor:
            cursor.itersize=1000
            cursor.execute('SELECT source_row,paper_id,title,abstract,metadata FROM lab.papers ORDER BY source_row')
            for source_row,paper_id,title,abstract,metadata in cursor:
                digest.add(dict(source_row=source_row,_id=paper_id,title=title,text=abstract,metadata=metadata))
        result=digest.result()
        if (result['documents'],result['ordered_ids_sha256'])!=(row[0],row[3]):
            raise ValueError('Database records and verified ID manifest differ')
        old=conn.execute('SELECT content_sha256 FROM lab.corpus_manifest').fetchone()[0]
        if old is not None and old!=result['content_sha256']:raise ValueError('Verified database content changed')
        conn.execute('UPDATE lab.corpus_manifest SET content_sha256=%s',(result['content_sha256'],))
        result.update(revision=row[1],seconds=perf_counter()-tick,
            fingerprint='SHA-256 of canonical ordered [source_row, ID, title, abstract, metadata] records',
            original_corpus_file_read=False)
    REPORT.mkdir(exist_ok=True)
    (REPORT/'database_source.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
