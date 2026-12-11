"""Isolated native PostgreSQL resource pilot; no full-corpus or relevance claims."""
import argparse
import csv
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
from time import perf_counter,sleep

ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT/'data/postgres-eng31'
PGDATA=RUNTIME/'pgdata'
OUT=ROOT/'results/postgres_pilot'
BIN=Path('/opt/homebrew/opt/postgresql@18/bin')
SOCKET=Path('/private/tmp')/f'search-bench-eng31-pg-{os.getuid()}'
PORT='55431'
DB='search_bench_eng31_pilot'
USER=getpass.getuser()

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def env():
    result=os.environ.copy()
    for k in list(result):
        if k.startswith('PG'):result.pop(k)
    result.update(PGCONNECT_TIMEOUT='5',PGCLIENTENCODING='UTF8')
    return result

def command(args,input=None,timeout=90):
    p=subprocess.run([str(a) for a in args],input=input,text=True,capture_output=True,env=env(),timeout=timeout)
    if p.returncode:raise RuntimeError(p.stderr.strip() or p.stdout.strip())
    return p.stdout

def sql(query,database=DB):
    return command([BIN/'psql','-X','-q','-A','-t','--no-password','-h',SOCKET,'-p',PORT,'-U',USER,'-d',database,
                    '-v','ON_ERROR_STOP=1'],input=query)

def literal(value):return "'"+str(value).replace("'","''")+"'"

def config_text():
    return f"""
# Search Bench ENG-31: this separate cluster is local-socket only.
listen_addresses = ''
port = {PORT}
unix_socket_directories = '{SOCKET}'
unix_socket_permissions = 0700
shared_buffers = '128MB'
work_mem = '8MB'
maintenance_work_mem = '64MB'
max_connections = 10
max_parallel_workers_per_gather = 0
jit = off
"""

def start():
    if not (BIN/'postgres').is_file():raise RuntimeError('Native Homebrew PostgreSQL 18 is required')
    RUNTIME.mkdir(parents=True,exist_ok=True)
    marker=RUNTIME/'owner.json'
    identity=dict(project=str(ROOT),pgdata=str(PGDATA),socket=str(SOCKET),port=PORT,owner=USER)
    if marker.exists():
        if json.loads(marker.read_text())!=identity:raise ValueError('Lab cluster ownership marker differs')
    else:
        if PGDATA.exists():raise ValueError('Unrecognized existing cluster; refusing to change it')
        if SOCKET.exists() and any(SOCKET.iterdir()):raise ValueError('Socket directory already occupied')
        marker.write_text(json.dumps(identity,indent=2)+'\n')
    SOCKET.mkdir(mode=0o700,parents=True,exist_ok=True)
    if SOCKET.stat().st_uid!=os.getuid():raise ValueError('Socket directory belongs to another user')
    SOCKET.chmod(0o700)
    if not (PGDATA/'PG_VERSION').exists():
        output=command([BIN/'initdb','-D',PGDATA,'--locale=en_US.UTF-8','-E','UTF8','--auth-local=peer','--auth-host=reject'])
        (OUT/'initdb.log').write_text(output)
        with (PGDATA/'postgresql.conf').open('a') as f:f.write(config_text())
    status=subprocess.run([str(BIN/'pg_ctl'),'-D',str(PGDATA),'status'],capture_output=True,text=True,env=env())
    if status.returncode:
        print(command([BIN/'pg_ctl','-D',PGDATA,'-l',RUNTIME/'server.log','-w','-t','30','start']),flush=True)
    actual=json.loads(sql("SELECT json_build_object('data_directory',current_setting('data_directory'),'port',current_setting('port'),'listen',current_setting('listen_addresses'));",'postgres'))
    if actual!=dict(data_directory=str(PGDATA),port=PORT,listen=''):raise ValueError('Connected to an unexpected cluster')

def stop():
    marker=RUNTIME/'owner.json'
    if not marker.exists() or json.loads(marker.read_text()).get('pgdata')!=str(PGDATA):raise ValueError('Not an owned pilot cluster')
    print(command([BIN/'pg_ctl','-D',PGDATA,'-m','fast','-w','stop']),flush=True)

def search_query(query,limit=10):
    return f"""WITH q AS (SELECT plainto_tsquery('english',{literal(query)}) AS value)
SELECT paper_id AS document_id,title,abstract,ts_rank_cd(search_vector,q.value,0) AS score
FROM pilot.papers CROSS JOIN q WHERE search_vector @@ q.value
ORDER BY score DESC,paper_id COLLATE "C" LIMIT {int(limit)}"""

def search(query):
    inner=search_query(query)
    return json.loads(sql(f"SELECT coalesce(json_agg(r),'[]'::json) FROM ({inner}) AS r;"))

def summary(values):
    return dict(n=len(values),median_ms=statistics.median(values),mean_ms=statistics.mean(values),
                p95_ms=sorted(values)[math.ceil(.95*len(values))-1],max_ms=max(values))

class MemorySampler:
    def __init__(self):
        self.pid=int((PGDATA/'postmaster.pid').read_text().splitlines()[0]);self.samples=[];self.done=threading.Event()
        self.thread=threading.Thread(target=self.loop,daemon=True)
    def read(self):
        p=subprocess.run(['ps','-ax','-o','pid=,ppid=,rss=,comm='],capture_output=True,text=True,timeout=5)
        selected=[]
        for line in p.stdout.splitlines():
            fields=line.split(None,3)
            if len(fields)!=4:continue
            pid,parent,rss=map(int,fields[:3])
            if pid==self.pid or parent==self.pid:selected.append(dict(pid=pid,rss_bytes=rss*1024))
        if selected:self.samples.append(dict(processes=selected,total_rss_bytes=sum(p['rss_bytes'] for p in selected),
            postmaster_rss_bytes=next(p['rss_bytes'] for p in selected if p['pid']==self.pid)))
    def loop(self):
        while not self.done.is_set():
            self.read();self.done.wait(.5)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.done.set();self.thread.join();self.read()

def run(resume_empty=False):
    if (OUT/'pilot.json').exists():raise ValueError('Pilot report already exists; refusing to overwrite it')
    corpus=ROOT/'data/raw/corpus.jsonl'
    source=json.loads((ROOT/'results/download_manifest.json').read_text())
    expected=next(r['sha256'] for r in source['archive_members'] if r['local_path']=='data/raw/corpus.jsonl')
    if sha(corpus)!=expected:raise ValueError('Original corpus checksum mismatch')
    papers=[]
    with corpus.open() as f:
        for line in f:
            d=json.loads(line);papers.append(dict(_id=d['_id'],title=d.get('title') or '',text=d.get('text') or ''))
            if len(papers)==1000:break
    assert len(papers)==len({p['_id'] for p in papers})==1000
    start();print('Separate local PostgreSQL cluster is ready',flush=True)
    exists=sql(f"SELECT 1 FROM pg_database WHERE datname={literal(DB)};",'postgres').strip()
    if exists:
        if not resume_empty:raise ValueError('Pilot database already exists; refusing to replace it')
        tables=json.loads(sql("SELECT coalesce(json_agg(tablename ORDER BY tablename),'[]'::json) FROM pg_tables WHERE schemaname='pilot';"))
        if tables!=['papers'] or sql('SELECT count(*) FROM pilot.papers;').strip()!='0':
            raise ValueError('Resume is allowed only for the owned, empty pilot table')
    else:sql(f'CREATE DATABASE {DB};','postgres')
    sample=RUNTIME/'papers.csv'
    with sample.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['source_row','paper_id','title','abstract'])
        for i,p in enumerate(papers,1):w.writerow([i,p['_id'],p['title'],p['text']])
    timings={};query_records=[];plans=[]
    with MemorySampler() as memory:
        if not exists:sql("""CREATE SCHEMA pilot;
CREATE TABLE pilot.papers(source_row integer NOT NULL UNIQUE,paper_id text PRIMARY KEY,title text NOT NULL,abstract text NOT NULL,
search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english',title || ' ' || abstract)) STORED);""")
        tick=perf_counter();sql(f"\\copy pilot.papers(source_row,paper_id,title,abstract) FROM {literal(sample)} WITH (FORMAT csv,HEADER true,FORCE_NOT_NULL(title,abstract))\n")
        timings['copy_and_vectorize_seconds']=perf_counter()-tick
        tick=perf_counter();sql('CREATE INDEX papers_search_gin ON pilot.papers USING GIN(search_vector);')
        timings['gin_build_seconds']=perf_counter()-tick
        sql('VACUUM (ANALYZE) pilot.papers;')
        imported=json.loads(sql("SELECT json_agg(json_build_object('_id',paper_id,'title',title,'text',abstract) ORDER BY source_row) FROM pilot.papers;"))
        assert imported==papers,'Paper IDs or UTF-8 text changed in import'
        mapping={p['_id']:p for p in papers}
        examples=[]
        for query in ['coronavirus transmission','dexamethasone','mortality','zzzxxyyunknown','the and of',"children's coronavirus"]:
            rows=search(query)
            if query in ['zzzxxyyunknown','the and of']:assert not rows
            for row in rows:assert row['title']==mapping[row['document_id']]['title'] and row['abstract']==mapping[row['document_id']]['text']
            examples.append(dict(query=query,top_results=[{k:v for k,v in r.items() if k!='abstract'} for r in rows]))
            plan=json.loads(sql('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+search_query(query)+';'))[0]
            plans.append(dict(query=query,plan=plan))
        official=json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())
        for round_number in range(3):
            for q in official:
                tick=perf_counter();rows=search(q['text']);client_ms=(perf_counter()-tick)*1000
                for row in rows:assert row['document_id'] in mapping
                plan=json.loads(sql('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+search_query(q['text'])+';'))[0]
                query_records.append(dict(round=round_number+1,query_id=q['_id'],hits_returned=len(rows),
                    client_psql_ms=client_ms,server_execution_ms=plan['Execution Time'],server_planning_ms=plan['Planning Time']))
            print('Pilot search timing round',round_number+1,'complete',flush=True)
        settings=json.loads(sql("SELECT json_object_agg(name,setting) FROM pg_settings WHERE name IN ('server_version','shared_buffers','work_mem','maintenance_work_mem','max_connections','max_parallel_workers_per_gather','jit','listen_addresses','unix_socket_directories');"))
        sizes=json.loads(sql("SELECT json_build_object('database_bytes',pg_database_size(current_database()),'table_and_indexes_bytes',pg_total_relation_size('pilot.papers'),'gin_index_bytes',pg_relation_size('pilot.papers_search_gin'),'rows',(SELECT count(*) FROM pilot.papers));"))
        index_valid=sql("SELECT i.indisvalid AND i.indisready FROM pg_index i WHERE i.indexrelid='pilot.papers_search_gin'::regclass;").strip()
        assert index_valid=='t'
        backend_memory=int(sql('SELECT sum(total_bytes) FROM pg_backend_memory_contexts;').strip())
    allocated=sum(p.stat().st_blocks*512 for p in PGDATA.rglob('*') if p.is_file() and not p.is_symlink())
    report=dict(server_version=command([BIN/'postgres','--version']).strip(),database=DB,settings=settings,
        source_corpus_sha256=expected,sample_records=1000,sample_selection='First 1000 records in corpus source order; no query/qrel selection',
        source_ids_sha256=hashlib.sha256(json.dumps([p['_id'] for p in papers]).encode()).hexdigest(),
        imported_ids_titles_text_match=True,empty_abstracts_preserved=sum(not p['text'] for p in papers),
        empty_titles_preserved=sum(not p['title'] for p in papers),index_valid=True,index_type='GIN',configuration='english',
        ranking='ts_rank_cd normalization 0; descending score then paper ID C collation',query_semantics='plainto_tsquery: AND of surviving English lexemes',
        build=timings,sizes=sizes,cluster_allocated_bytes=allocated,backend_memory_context_bytes=backend_memory,
        memory_samples=memory.samples,peak_postmaster_rss_bytes=max(s['postmaster_rss_bytes'] for s in memory.samples),
        peak_sum_process_rss_bytes=max(s['total_rss_bytes'] for s in memory.samples),
        rss_limit='Sum of process RSS double-counts shared mappings; not unique physical memory. Sampled every 0.5 seconds, not a strict memory cap.',
        disk_free_after_bytes=shutil.disk_usage(ROOT).free,
        client_timings=summary([r['client_psql_ms'] for r in query_records]),
        server_timings=summary([r['server_execution_ms'] for r in query_records]),
        timing_limit='1000-paper pilot only. Client timer includes a fresh psql process/connection; EXPLAIN server times are separate subsequent executions with instrumentation overhead.',
        query_records=query_records,examples=examples,plans=plans,
        relevance_evaluation_performed=False,full_corpus_loaded=False,login_service_registered=False,
        running_connection=dict(socket=str(SOCKET),port=PORT,user=USER))
    save('pilot.json',report)
    print(json.dumps({k:report[k] for k in ['server_version','sample_records','build','sizes','peak_sum_process_rss_bytes','client_timings','server_timings']},indent=2),flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser();modes=parser.add_mutually_exclusive_group();modes.add_argument('--stop',action='store_true');modes.add_argument('--start',action='store_true');parser.add_argument('--resume-empty',action='store_true');args=parser.parse_args()
    if args.stop:stop()
    elif args.start:start()
    else:run(resume_empty=args.resume_empty)
