"""Bounded paired UI benchmark; never repeats an already-started paid run."""
import hashlib
import json
import statistics
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from streamlit_haiku_engine import HaikuStreamlitSearch,METHOD
from test_haiku_connection_reuse import legacy_module,OUT
from evaluation_support import read_inputs,library_metrics

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1'
QUERIES=['1','12','25','38','50']


def save(name,value):
    path=OUT/name;temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    ledger_path=OUT/'live_attempts.json'
    with ledger_path.open('x') as f:json.dump([],f)  # Refuse paid duplicate execution.
    attempts=[];records=[];initial={};network=[]
    engine=HaikuStreamlitSearch();legacy=legacy_module();old=legacy.HaikuLiveClient();new=engine.haiku_client
    clients={'before':old,'after':new};active={}

    def instrument(name,client):
        native=client._request;preflight=client._preflight
        def check():
            tick=perf_counter()
            try:return preflight()
            finally:active['access_seconds']=perf_counter()-tick
        def request(key,session,path,body):
            paid=path=='/v1/messages';entry=None
            if paid:
                if len(attempts)>=20:raise RuntimeError('Benchmark conservative $0.11024 cap reached')
                entry=dict(mode=name,query=active['query'],status='reserved',reserved_usd='0.005512')
                attempts.append(entry);save('live_attempts.json',attempts)
                initial.setdefault((name,active['query']),body)
            tick=perf_counter()
            try:
                response=native(key,session,path,body)
                if entry is not None:
                    entry.update(status='completed',usage=response.get('usage'))
                    save('live_attempts.json',attempts)
                return response
            finally:
                field='generation_seconds' if paid else 'counter_seconds'
                active[field]=active.get(field,0)+perf_counter()-tick
        client._request=request;client._preflight=check
    for name,client in clients.items():instrument(name,client)

    class Capture:
        def __init__(self,client):self.client=client
        def rerank(self,query,papers):
            self.papers=papers;self.output=self.client.rerank(query,papers);return self.output

    try:
        active.update(query='preparation')
        preparation=engine.prepare(METHOD)
        if new.reserved:raise ValueError('Paid preparation detected')
        save('preparation.json',preparation)
        for index,q in enumerate(QUERIES):
            fixture=json.loads((REFERENCE/'fixtures'/f'{q}.json').read_text())
            for name in (['before','after'] if index%2==0 else ['after','before']):
                active.clear();active.update(query=q)
                proxy=Capture(clients[name]);engine.haiku_client=proxy
                result=engine.search(METHOD,fixture['query'],20,compare_versions=False)
                papers=proxy.papers
                if [p['document_id'] for p in papers]!=[p['document_id'] for p in fixture['papers']]:
                    raise ValueError('Local MiniLM candidates changed')
                if max(abs(a['score']-b['score']) for a,b in zip(papers,fixture['papers']))>1e-5:
                    raise ValueError('Local MiniLM scores changed')
                trace=result['haiku_trace']
                record=dict(mode=name,query_id=q,query=fixture['query'],seconds=result['request_latency_seconds'],
                    local_seconds=result['baseline_request_seconds'],timings=dict(active),trace=trace,
                    ranking_ids=proxy.output['ranking_ids'],local_candidates_and_scores_unchanged=True)
                records.append(record);save('live_records.json',records)
                print(json.dumps(dict(mode=name,query=q,seconds=record['seconds'],fallback=trace['fallback'])),flush=True)
                if trace['fallback']:raise RuntimeError('Fallback observed; inspect saved trace before continuing')
        for q in QUERIES:
            if initial['before',q]!=initial['after',q]:raise ValueError('Generation request changed')
        # Free counter calls isolate connection/access overhead from variable generation time.
        for index in range(10):
            q=QUERIES[index%5];body=initial['before',q]
            count_body={k:body[k] for k in ['model','system','messages','output_config']}
            for name in (['before','after'] if index%2==0 else ['after','before']):
                active.clear();active.update(query=q)
                client=clients[name];tick=perf_counter();key,session=client._preflight()
                counted=client._request(key,session,'/v1/messages/count_tokens',count_body)
                network.append(dict(pair=index,mode=name,seconds=perf_counter()-tick,input_tokens=counted['input_tokens']))
                save('free_network_records.json',network)
            if network[-1]['input_tokens']!=network[-2]['input_tokens']:raise ValueError('Token counter mismatch')
        summarize()
    finally:
        engine.haiku_client=new;old_session=getattr(old,'session',None)
        if old_session is not None:old_session.close()
        engine.close()



def summarize():
    records=json.loads((OUT/'live_records.json').read_text())
    network=json.loads((OUT/'free_network_records.json').read_text())
    attempts=json.loads((OUT/'live_attempts.json').read_text())
    _,judgments,_=read_inputs();summary={}
    for name in ['before','after']:
        rows=[r for r in records if r['mode']==name];times=[r['seconds'] for r in rows]
        _,metrics=library_metrics({q:judgments[q] for q in QUERIES},{r['query_id']:r['ranking_ids'] for r in rows})
        # library_metrics receives only these five topics; verify its aggregation query count.
        summary[name]=dict(queries=len(rows),mean_seconds=statistics.mean(times),median_seconds=statistics.median(times),
            mean_local_seconds=statistics.mean(r['local_seconds'] for r in rows),
            mean_access_seconds=statistics.mean(r['timings']['access_seconds'] for r in rows),
            mean_counter_seconds=statistics.mean(r['timings']['counter_seconds'] for r in rows),
            mean_generation_seconds=statistics.mean(r['timings']['generation_seconds'] for r in rows),
            free_network_mean_seconds=statistics.mean(r['seconds'] for r in network if r['mode']==name),
            metrics=metrics,cost_usd=str(sum(Decimal(r['trace']['estimated_cost_usd']) for r in rows)),
            fallbacks=sum(r['trace']['fallback'] for r in rows))
    summary.update(initial_paid_request_bodies_identical=True,paid_calls=len(attempts),
        ranking_identical_pairs=sum(next(r['ranking_ids'] for r in records if r['mode']=='before' and r['query_id']==q)==
            next(r['ranking_ids'] for r in records if r['mode']=='after' and r['query_id']==q) for q in QUERIES),
        free_network_pairs=10,scope='Five paired live queries, not a new full50 evaluation')
    save('live_comparison.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--summarize']:summarize()
    else:main()
