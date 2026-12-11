"""Five bounded live searches through the unchanged Streamlit search engine."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path
import statistics

from streamlit_haiku_engine import HaikuStreamlitSearch,METHOD,MINILM_BATCH_SIZE
from haiku_live_client import HaikuUnavailable
from evaluation_support import read_inputs,library_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/minilm_batch8_live_v1'
REFERENCE=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1'
BEFORE=ROOT/'results/haiku_connection_reuse_v1'
QUERIES=['1','12','25','38','50']


def save(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize():
    records=json.loads((OUT/'queries.json').read_text());attempts=json.loads((OUT/'attempts.json').read_text())
    prior=[r for r in json.loads((BEFORE/'live_records.json').read_text()) if r['mode']=='after']
    if len(records)!=5 or {r['query_id'] for r in records}!=set(QUERIES):raise ValueError('Incomplete run')
    _,judgments,_=read_inputs();judgments={q:judgments[q] for q in QUERIES}
    summaries={}
    for name,rows in [('before_batch16',prior),('after_batch8',records)]:
        _,metrics=library_metrics(judgments,{r['query_id']:r['ranking_ids'] for r in rows})
        times=[r['seconds'] for r in rows];unknown=sum(r['trace']['estimated_cost_usd'] is None for r in rows)
        summaries[name]=dict(queries=5,mean_seconds=statistics.mean(times),median_seconds=statistics.median(times),
            fastest_seconds=min(times),slowest_seconds=max(times),
            mean_local_seconds=statistics.mean(r['local_seconds'] for r in rows),
            mean_access_seconds=statistics.mean(r['trace'].get('access_check_seconds',0) for r in rows),
            mean_counter_seconds=statistics.mean(r['trace']['token_count_seconds'] for r in rows),
            mean_generation_seconds=statistics.mean(r['trace']['generation_seconds'] for r in rows),
            api_calls=sum(r['trace']['api_calls'] for r in rows),retries=sum(r['trace']['retried'] for r in rows),
            fallbacks=sum(r['trace']['fallback'] for r in rows),
            invalid_outputs=sum(not a.get('valid',False) for r in rows for a in r['trace']['validation_attempts']),
            metrics=metrics,known_cost_usd=str(sum(Decimal(r['trace']['known_cost_usd']) for r in rows)),
            unknown_cost_queries=unknown)
    comparisons=[]
    for q in QUERIES:
        a=next(r for r in prior if r['query_id']==q);b=next(r for r in records if r['query_id']==q)
        comparisons.append(dict(query_id=q,before_seconds=a['seconds'],after_seconds=b['seconds'],
            seconds_saved=a['seconds']-b['seconds'],final_ranking_identical=a['ranking_ids']==b['ranking_ids']))
    manifest=json.loads((OUT/'protected_before.json').read_text())
    assert all(sha(Path(p))==h for p,h in manifest.items())
    summaries.update(per_query=comparisons,settings_unchanged=True,Compare_disabled=True,
        protected_files_unchanged=True,paid_calls_during_prepare=0,attempts_recorded=len(attempts),
        scope='Same five queries and warmed actual Streamlit engine; historical batch16 comparison, not interleaved A/B. Engine response time excludes browser rendering and initial loading. No extra API warm-up.')
    save('summary.json',summaries);print(json.dumps(summaries,indent=2),flush=True)


def main():
    OUT.mkdir(exist_ok=False)  # Refuse duplicate paid execution.
    files=[ROOT/n for n in ['app.py','haiku_live_client.py','haiku_relevance_prompt.py','streamlit_haiku_engine.py',
        'quality_experiment_search.py','quality_model_worker.py','quality_cross_encoder.py']]
    files+=[BEFORE/'live_records.json',BEFORE/'live_comparison.json']
    save('protected_before.json',{str(p):sha(p) for p in files})
    attempts=[];records=[];active={};engine=HaikuStreamlitSearch();client=engine.haiku_client
    native_request=client._request;native_rerank=client.rerank
    expected_hashes=json.loads((ROOT/'results/minilm_batch_sizes_v1/haiku_payload_equivalence.json').read_text())['generation_request_hashes']['16']

    def request(key,session,path,body):
        if path!='/v1/messages':return native_request(key,session,path,body)
        if len(attempts)>=10:raise HaikuUnavailable('Verification maximum ten paid attempts reached')
        body_hash=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest()
        initial=not any(a['query_id']==active['query_id'] for a in attempts)
        if initial and body_hash!=expected_hashes[active['query_id']]:raise HaikuUnavailable('Initial request differed from verified settings')
        entry=dict(query_id=active['query_id'],attempt=1+sum(a['query_id']==active['query_id'] for a in attempts),
            request_sha256=body_hash,initial_request_matches_batch16=initial,status='reserved',reserved_usd='0.005512')
        attempts.append(entry);save('attempts.json',attempts)
        try:
            response=native_request(key,session,path,body)
            entry.update(status='completed',usage=response.get('usage'));save('attempts.json',attempts)
            return response
        except BaseException:
            entry['status']='request_failed_or_interrupted';save('attempts.json',attempts);raise

    def rerank(query,papers):
        saved=active['fixture']['papers'];ids=[p['document_id'] for p in papers]
        if ids!=[p['document_id'] for p in saved]:raise ValueError('Local candidate order changed')
        active['max_score_delta']=max(abs(p['score']-q['score']) for p,q in zip(papers,saved))
        if active['max_score_delta']>0.000002:raise ValueError('Scores exceeded measured batch8 variation')
        output=native_rerank(query,papers);active['ranking_ids']=output['ranking_ids'];return output

    client._request=request;client.rerank=rerank
    try:
        assert MINILM_BATCH_SIZE==8
        preparation=engine.prepare(METHOD);assert client.reserved==0
        stats=engine.minilm_engine.minilm.stats();assert stats['batch_size']==8 and stats['loaded']
        save('preparation.json',dict(report=preparation,worker=stats,paid_calls=0))
        for q in QUERIES:
            active.clear();active.update(query_id=q,fixture=json.loads((REFERENCE/'fixtures'/f'{q}.json').read_text()))
            result=engine.search(METHOD,active['fixture']['query'],20,compare_versions=False)
            assert not result['comparison_requested'] and 'comparisons' not in result
            record=dict(query_id=q,query=active['fixture']['query'],seconds=result['request_latency_seconds'],
                local_seconds=result['baseline_request_seconds'],trace=result['haiku_trace'],
                ranking_ids=active['ranking_ids'],local_order_unchanged=True,max_local_score_delta=active['max_score_delta'],
                Compare_disabled=True)
            records.append(record);save('queries.json',records)
            print(json.dumps(dict(query=q,seconds=record['seconds'],api_calls=record['trace']['api_calls'],
                retried=record['trace']['retried'],fallback=record['trace']['fallback'])),flush=True)
        summarize()
    finally:engine.close()


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--summarize']:summarize()
    else:main()
