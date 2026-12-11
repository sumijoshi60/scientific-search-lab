"""Saved top100 rankings and repeat latency measurements, one method at a time."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/postgres_full'

def summary(values):return dict(n=len(values),mean_ms=statistics.mean(values),median_ms=statistics.median(values),
    p95_ms=sorted(values)[math.ceil(.95*len(values))-1],max_ms=max(values),under_1500_ms=sum(v<1500 for v in values))

def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def read_saved(folder):
    result={}
    with (folder/'rankings.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):result.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('method',choices=['pg_or','pg_and','bm25_inverted']);args=p.parse_args()
    method=args.method;folder=OUT/method
    if folder.exists():raise SystemExit('Method output already exists; refusing replacement')
    folder.mkdir()
    queries=[json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()];queries.sort(key=lambda q:int(q['_id']))
    assert len(queries)==50
    corpus_ids=set()
    with (ROOT/'data/raw/corpus.jsonl').open() as f:
        for line in f:corpus_ids.add(json.loads(line)['_id'])
    start=perf_counter();engine=None
    if method.startswith('pg_'):
        from postgres_search import PostgresSearch
        engine=PostgresSearch(method.split('_')[1]);search=engine.search
    else:
        from streamlit_inverted_engine import InvertedSearch
        engine=InvertedSearch();search=lambda query,top_k:engine.normal_search('bm25',query,top_k,use_inverted=True)['results']
        original=read_saved(ROOT/'results/semantic_hybrid/bm25_control')
    load_and_connect_ms=(perf_counter()-start)*1000
    tick=perf_counter();search('coronavirus treatment and patient outcomes',100);warmup_ms=(perf_counter()-tick)*1000
    records=[];rankings={}
    try:
        for round_number in range(1,4):
            for q in queries:
                tick=perf_counter();rows=search(q['text'],100);elapsed=(perf_counter()-tick)*1000
                pairs=[(r['document_id'],float(r['score'])) for r in rows]
                assert len(pairs)<=100 and len({d for d,s in pairs})==len(pairs)
                assert all(d in corpus_ids and math.isfinite(s) for d,s in pairs)
                assert pairs==sorted(pairs,key=lambda x:(-x[1],x[0]))
                if round_number==1:rankings[q['_id']]=pairs
                else:assert pairs==rankings[q['_id']],('Ranking changed across rounds',method,q['_id'])
                if method=='bm25_inverted':assert pairs==original[q['_id']],('BM25 baseline changed',q['_id'])
                records.append(dict(query_id=q['_id'],round=round_number,client_ms=elapsed,returned=len(rows)))
                if int(q['_id'])%10==0:print(method,'round',round_number,'query',q['_id'],f'{elapsed:.1f}ms',flush=True)
            save(method+'/timing_progress.json',dict(records=records,client_latency=summary([r['client_ms'] for r in records])))
        with (folder/'rankings.tsv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['query_id','document_id','rank','score'],delimiter='\t');w.writeheader()
            for q in queries:
                for i,(doc,score) in enumerate(rankings[q['_id']],1):w.writerow(dict(query_id=q['_id'],document_id=doc,rank=i,score=score))
        save(method+'/rankings.json',rankings)
        details=[]
        if method.startswith('pg_'):
            for q in queries:
                candidate_count=engine.candidate_count(q['text']);plan=engine.explain(q['text'],100)
                details.append(dict(query_id=q['_id'],candidates=candidate_count,server_execution_ms=plan['Execution Time'],
                    server_planning_ms=plan['Planning Time'],plan=plan))
            save(method+'/server_plans.json',details)
        result=dict(method=method,queries=50,rounds=3,top_k=100,ranking_rows=sum(map(len,rankings.values())),
            client_latency=summary([r['client_ms'] for r in records]),timing_records=records,
            load_and_connect_ms=load_and_connect_ms,excluded_warmup_ms=warmup_ms,
            ranking_stable_all_rounds=True,bm25_matches_saved_original=method=='bm25_inverted',
            queries_with_no_results=[q for q,rows in rankings.items() if not rows],
            server_execution_latency=summary([d['server_execution_ms'] for d in details]) if details else None,
            boundary='Retained index or persistent SQL connection: query processing, top100 scoring/selection, title+abstract fetch and Python result assembly. Initial load/connect and one warmup excluded; no Streamlit/browser time.')
        save(method+'/retrieval.json',result)
    finally:
        if engine:engine.close()
