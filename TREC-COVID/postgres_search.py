"""Native PostgreSQL full-corpus search; OR main version and AND comparison."""
from pathlib import Path
import getpass
import os
from time import perf_counter

import psycopg
from psycopg.rows import dict_row

ROOT=Path(__file__).resolve().parent
DB='search_bench_eng31_full'
SOCKET=Path('/private/tmp')/f'search-bench-eng31-pg-{os.getuid()}'
PORT=55431

SEARCH_SQL='''WITH q AS MATERIALIZED (SELECT lab.make_query(%s, %s) AS value)
SELECT paper_id AS document_id, title, abstract AS text,
       ts_rank_cd(search_vector,q.value,0)::double precision AS score
FROM lab.papers CROSS JOIN q
WHERE search_vector @@ q.value
ORDER BY score DESC,paper_id COLLATE "C"
LIMIT %s'''

def connect(database=DB):
    conn=psycopg.connect(host=str(SOCKET),port=PORT,dbname=database,user=getpass.getuser(),
        autocommit=True,prepare_threshold=None,connect_timeout=5,
        options='-c statement_timeout=120000 -c application_name=search_bench_eng31_full')
    actual=conn.execute("SELECT current_setting('data_directory'),current_database()").fetchone()
    if actual!=(str(ROOT/'data/postgres-eng31/pgdata'),database):
        conn.close();raise ValueError('Connected to an unexpected database cluster')
    return conn

class PostgresSearch:
    def __init__(self,mode='or'):
        if mode not in ('or','and'):raise ValueError('Choose or/and matching')
        self.mode=mode;self.conn=connect()

    def search(self,query,top_k=100):
        if not isinstance(query,str):raise TypeError('Query must be text')
        if not isinstance(top_k,int) or not 1<=top_k<=1000:raise ValueError('top_k must be between 1 and 1000')
        with self.conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(SEARCH_SQL,(query,self.mode,top_k))
            rows=cursor.fetchall()
        return [dict(rank=i,**row) for i,row in enumerate(rows,1)]

    def explain(self,query,top_k=100):
        return self.conn.execute('EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) '+SEARCH_SQL,
                                 (query,self.mode,top_k)).fetchone()[0][0]

    def candidate_count(self,query):
        return self.conn.execute('''WITH q AS MATERIALIZED (SELECT lab.make_query(%s,%s) AS value)
            SELECT count(*) FROM lab.papers CROSS JOIN q WHERE search_vector @@ q.value''',(query,self.mode)).fetchone()[0]

    def close(self):self.conn.close()
