"""Add record metadata and a verified corpus version; preserve existing rankings."""
import hashlib
import json
from time import perf_counter

from psycopg.types.json import Jsonb
from postgres_search import ROOT, connect

OUT = ROOT / 'results/postgres_storage'


def main():
    started = perf_counter()
    corpus = ROOT / 'data/raw/corpus.jsonl'
    source_hash = hashlib.file_digest(corpus.open('rb'), 'sha256').hexdigest()
    expected = json.loads((ROOT / 'results/postgres_full/build.json').read_text())['corpus_sha256']
    if source_hash != expected:
        raise ValueError('Source corpus changed')
    with connect() as conn, conn.transaction():
        conn.execute('LOCK TABLE lab.papers IN SHARE ROW EXCLUSIVE MODE')
        if conn.execute("SELECT to_regclass('lab.corpus_manifest')").fetchone()[0]:
            raise ValueError('Storage migration already exists; refusing replacement')
        conn.execute("ALTER TABLE lab.papers ADD COLUMN metadata jsonb NOT NULL DEFAULT '{}'::jsonb")
        conn.execute('CREATE TEMP TABLE imported_metadata(paper_id text PRIMARY KEY, metadata jsonb) ON COMMIT DROP')
        with conn.cursor().copy('COPY imported_metadata FROM STDIN') as copy:
            for line in corpus.open():
                d = json.loads(line)
                copy.write_row((d['_id'], Jsonb(d.get('metadata') or {})))
        conn.execute('UPDATE lab.papers p SET metadata=m.metadata FROM imported_metadata m '
                     'WHERE p.paper_id=m.paper_id AND p.metadata IS DISTINCT FROM m.metadata')
        ids = []
        with conn.cursor(name='verify_storage') as cursor, corpus.open() as source:
            cursor.execute('SELECT source_row,paper_id,title,abstract,metadata FROM lab.papers ORDER BY source_row')
            for i, row in enumerate(cursor, 1):
                d = json.loads(next(source))
                if row != (i,d['_id'],d.get('title') or '',d.get('text') or '',d.get('metadata') or {}):
                    raise ValueError('Database record differs from source: '+d['_id'])
                ids.append(d['_id'])
            if source.readline() or len(ids) != 171332:
                raise ValueError('Corpus count differs')
        ids_hash = hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
        conn.execute('''CREATE TABLE lab.corpus_manifest(
            singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
            corpus_sha256 text NOT NULL, ordered_ids_sha256 text NOT NULL,
            documents integer NOT NULL, revision bigint NOT NULL, verified_revision bigint NOT NULL)''')
        conn.execute('INSERT INTO lab.corpus_manifest VALUES(true,%s,%s,%s,1,1)',(source_hash,ids_hash,len(ids)))
        conn.execute('''CREATE FUNCTION lab.invalidate_storage() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN UPDATE lab.corpus_manifest SET revision=revision+1; RETURN NULL; END $$''')
        conn.execute('''CREATE TRIGGER invalidate_storage AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE
            ON lab.papers FOR EACH STATEMENT EXECUTE FUNCTION lab.invalidate_storage()''')
        # A dedicated NOLOGIN role limits this app connection to SELECT only.
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='search_bench_reader'").fetchone():
            conn.execute('CREATE ROLE search_bench_reader NOLOGIN')
        conn.execute('GRANT USAGE ON SCHEMA lab TO search_bench_reader')
        conn.execute('GRANT SELECT ON lab.papers,lab.corpus_manifest TO search_bench_reader')
    report = dict(documents=len(ids),corpus_sha256=source_hash,ordered_ids_sha256=ids_hash,
                  all_ids_titles_abstracts_metadata_verified=True,seconds=perf_counter()-started)
    OUT.mkdir(exist_ok=True)
    (OUT/'migration.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
