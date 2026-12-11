"""Load and validate all source papers in a new database; retain the pilot."""
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from postgres_pilot import start,MemorySampler,sha
from postgres_search import ROOT,DB,connect

OUT=ROOT/'results/postgres_full'

def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    if (OUT/'build.json').exists():raise SystemExit('Full build report already exists; refusing replacement')
    corpus=ROOT/'data/raw/corpus.jsonl'
    manifest=json.loads((ROOT/'results/download_manifest.json').read_text())
    expected=next(r['sha256'] for r in manifest['archive_members'] if r['local_path']=='data/raw/corpus.jsonl')
    assert sha(corpus)==expected
    ids=set();empty_title=empty_text=0;max_text=0
    with corpus.open() as f:
        for line in f:
            d=json.loads(line);assert d['_id'] not in ids;ids.add(d['_id'])
            title=d.get('title') or '';text=d.get('text') or ''
            assert '\x00' not in title+text,'PostgreSQL text cannot contain a NUL byte'
            empty_title+=not title;empty_text+=not text;max_text=max(max_text,len(text))
    assert len(ids)==171332
    if shutil.disk_usage(ROOT).free<3*1024**3:raise ValueError('Insufficient local disk headroom for the new build')
    save('source_validation.json',dict(documents=len(ids),corpus_sha256=expected,empty_titles=empty_title,
        empty_abstracts=empty_text,max_abstract_characters=max_text))
    start();admin=connect('postgres')
    if admin.execute('SELECT 1 FROM pg_database WHERE datname=%s',(DB,)).fetchone():
        admin.close();raise SystemExit('Full database already exists; refusing replacement')
    admin.execute('CREATE DATABASE '+DB);admin.close()
    conn=connect();notices={}
    def notice(item):notices[item.message_primary]=notices.get(item.message_primary,0)+1
    conn.add_notice_handler(notice)
    source_sql=ROOT/'postgres_full_schema.sql'
    conn.execute(source_sql.read_text(),prepare=False)
    timings={}
    with MemorySampler() as memory:
        tick=perf_counter()
        with conn.cursor() as cursor:
            with cursor.copy('COPY lab.papers(source_row,paper_id,title,abstract) FROM STDIN') as copy:
                with corpus.open() as f:
                    for i,line in enumerate(f,1):
                        d=json.loads(line)
                        copy.write_row((i,d['_id'],d.get('title') or '',d.get('text') or ''))
                        if i%20000==0:
                            if shutil.disk_usage(ROOT).free<2*1024**3:raise ValueError('Disk headroom below 2 GiB during import')
                            print('Streaming full corpus',i,'/ 171332',flush=True)
        timings['copy_and_vectorize_seconds']=perf_counter()-tick
        print('All papers imported; building one shared GIN index',flush=True)
        tick=perf_counter();conn.execute('CREATE INDEX papers_search_gin ON lab.papers USING GIN(search_vector)')
        timings['gin_build_seconds']=perf_counter()-tick
        tick=perf_counter();conn.execute('VACUUM (ANALYZE) lab.papers')
        timings['vacuum_analyze_seconds']=perf_counter()-tick
        print('Validating every imported ID, title and abstract against the source',flush=True)
        tick=perf_counter();checked=0
        with conn.transaction():
            with conn.cursor(name='verify_source',withhold=False) as cursor:
                cursor.itersize=1000
                cursor.execute('SELECT source_row,paper_id,title,abstract FROM lab.papers ORDER BY source_row')
                with corpus.open() as f:
                    for i,row in enumerate(cursor,1):
                        d=json.loads(next(f));assert row==(i,d['_id'],d.get('title') or '',d.get('text') or '')
                        checked=i
                    assert f.readline()==''
        assert checked==171332;timings['full_text_verification_seconds']=perf_counter()-tick
        stats=conn.execute('''SELECT count(*),count(*) FILTER (WHERE title=''),count(*) FILTER (WHERE abstract=''),
            count(*) FILTER (WHERE search_vector=''::tsvector) FROM lab.papers''').fetchone()
        assert stats[:3]==(171332,empty_title,empty_text)
        sizes=conn.execute("SELECT pg_database_size(current_database()),pg_total_relation_size('lab.papers'),pg_relation_size('lab.papers_search_gin')").fetchone()
        valid=conn.execute("SELECT indisvalid AND indisready FROM pg_index WHERE indexrelid='lab.papers_search_gin'::regclass").fetchone()[0]
        assert valid
        settings=conn.execute("SELECT name,current_setting(name),unit FROM pg_settings WHERE name IN ('server_version','shared_buffers','work_mem','maintenance_work_mem','max_connections','max_parallel_workers_per_gather','jit','listen_addresses')").fetchall()
    save('build.json',dict(database=DB,corpus_sha256=expected,documents=stats[0],empty_titles=stats[1],empty_abstracts=stats[2],
        empty_search_vectors=stats[3],all_source_fields_verified=True,index_valid=True,timings=timings,
        database_bytes=sizes[0],table_and_indexes_bytes=sizes[1],gin_bytes=sizes[2],settings=settings,notices=notices,
        schema_sha256=sha(source_sql),ranker_sha256=sha(ROOT/'postgres_search.py'),memory_samples=memory.samples,
        peak_sum_process_rss_bytes=max(s['total_rss_bytes'] for s in memory.samples),
        rss_limit='Sampled RSS sum double-counts shared mappings and may miss short-lived peaks; not unique physical RAM.',
        disk_free_after_bytes=shutil.disk_usage(ROOT).free))
    conn.close();print('Full corpus and GIN index verified',flush=True)
