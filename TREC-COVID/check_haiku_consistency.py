"""Bounded identical-input Haiku stability pilot; no live search changes."""
from decimal import Decimal
import hashlib
import itertools
import json
from pathlib import Path
import statistics

from haiku_live_client import HaikuLiveClient,HaikuUnavailable,MODEL
from quality_experiment_search import ROOT
from evaluation_support import read_inputs,library_metrics

OUT=ROOT/'results/haiku_consistency_v1'
FIXTURES=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1/fixtures'
QUERIES=['1','25','50']
REPEATS=3


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def summarize():
    records=json.loads((OUT/'queries.json').read_text());attempts=json.loads((OUT/'attempts.json').read_text())
    if len(records)!=9:raise ValueError('Incomplete pilot')
    _,judgments,_=read_inputs();summaries={}
    by_repeat={}
    for repeat in range(1,REPEATS+1):
        rows=[r for r in records if r['repeat']==repeat]
        scores,mean=library_metrics({q:judgments[q] for q in QUERIES},{r['query_id']:r['ranking_ids'] for r in rows})
        by_repeat[str(repeat)]=dict(metrics=mean)
        for row in rows:row['metrics']=scores[row['query_id']]
    for q in QUERIES:
        rows=[r for r in records if r['query_id']==q];comparisons=[]
        first=[]
        for row in rows:
            rank=next((i for i,d in enumerate(row['ranking_ids'],1) if judgments[q].get(d,0)>=1),None)
            first.append(rank);row['first_relevant_rank']=rank
        for a,b in itertools.combinations(rows,2):
            aa,bb=a['ranking_ids'][:10],b['ranking_ids'][:10]
            comparisons.append(dict(repeats=[a['repeat'],b['repeat']],top10_common_papers=len(set(aa)&set(bb)),
                top10_matching_positions=sum(x==y for x,y in zip(aa,bb)),top10_identical_order=aa==bb,
                ndcg_difference=b['metrics']['nDCG@10']-a['metrics']['nDCG@10']))
        values=[r['metrics']['nDCG@10'] for r in rows]
        summaries[q]=dict(query=rows[0]['query'],ndcg_values=values,ndcg_min=min(values),ndcg_max=max(values),
            ndcg_range=max(values)-min(values),ndcg_mean=statistics.mean(values),first_relevant_ranks=first,
            unique_top10_orders=len({tuple(r['ranking_ids'][:10]) for r in rows}),
            unique_top10_sets=len({frozenset(r['ranking_ids'][:10]) for r in rows}),
            mean_top10_common_papers=statistics.mean(p['top10_common_papers'] for p in comparisons),
            min_top10_common_papers=min(p['top10_common_papers'] for p in comparisons),
            unique_full_orders=len({tuple(r['ranking_ids']) for r in rows}),comparisons=comparisons)
    manifest=json.loads((OUT/'protected_before.json').read_text())
    assert all(sha(Path(p))==h for p,h in manifest.items())
    unknown=sum(r['trace']['estimated_cost_usd'] is None for r in records)
    report=dict(queries=3,repeats=3,results=summaries,macro_by_repeat=by_repeat,
        initial_request_hashes_identical_per_query=all(len({a['request_sha256'] for a in attempts if a['query_id']==q and a['attempt']==1})==1 for q in QUERIES),
        paid_calls=len(attempts),retries=sum(r['trace']['retried'] for r in records),fallbacks=sum(r['trace']['fallback'] for r in records),
        invalid_outputs=sum(not a['valid'] for r in records for a in r['trace']['validation_attempts']),
        known_cost_usd=str(sum(Decimal(r['trace']['known_cost_usd']) for r in records)),unknown_cost_queries=unknown,
        conservative_max_reservation_usd='0.099216',
        mean_haiku_stage_seconds=statistics.mean(r['trace']['seconds'] for r in records),
        production_and_saved_results_unchanged=True,
        scope='Three fixed topics, three repetitions; descriptive pilot, not full50 or held-out evaluation. No model settings, input ordering or production search changed.')
    save('scored_queries.json',records);save('summary.json',report);print(json.dumps(report,indent=2),flush=True)


def main():
    OUT.mkdir(exist_ok=False);(OUT/'responses').mkdir()
    protected=[ROOT/n for n in ['app.py','streamlit_haiku_engine.py','haiku_live_client.py','haiku_relevance_prompt.py',
        'haiku_pilot_support.py','llm_consensus.py','quality_model_worker.py','quality_cross_encoder.py','quality_experiment_search.py']]
    protected+=list((ROOT/'results/ndcg_improvement').rglob('evaluation.json'))+list((ROOT/'results/ndcg_improvement').rglob('rankings.tsv'))
    save('protected_before.json',{str(p):sha(p) for p in protected})
    save('protocol.json',dict(query_ids=QUERIES,repeats=REPEATS,order='Round robin:1,25,50 repeated three times',
        selection='Fixed spread of topics from the previous pilot, not selected by measured stability',
        model=MODEL,settings='Current live client unchanged; clearer prompt, top20, max output1024, thinking disabled; no added seed/temperature',
        repeat_inputs='Frozen same100 MiniLM-ranked papers and query; exact current Streamlit top20 request construction',
        max_paid_calls=18,max_reservation_usd='0.099216',paid_prepare_calls=0))
    data={q:json.loads((FIXTURES/f'{q}.json').read_text()) for q in QUERIES}
    hashes=json.loads((ROOT/'results/minilm_batch_sizes_v1/haiku_payload_equivalence.json').read_text())['generation_request_hashes']['8']
    client=HaikuLiveClient();native=client._request;attempts=[];records=[];active={}

    def request(key,session,path,body):
        if path!='/v1/messages':return native(key,session,path,body)
        if len(attempts)>=18:raise HaikuUnavailable('Consistency pilot maximum18 paid attempts reached')
        number=1+sum(a['query_id']==active['query_id'] and a['repeat']==active['repeat'] for a in attempts)
        digest=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest()
        if number==1 and digest!=hashes[active['query_id']]:raise HaikuUnavailable('Input differs from the fixed live request')
        entry=dict(query_id=active['query_id'],repeat=active['repeat'],attempt=number,
            request_sha256=digest,status='reserved',reserved_usd='0.005512')
        attempts.append(entry);save('attempts.json',attempts)
        try:
            response=native(key,session,path,body)
            save(f"responses/{active['query_id']}_{active['repeat']}_{number}.json",response)
            entry.update(status='completed',usage=response.get('usage'));save('attempts.json',attempts)
            return response
        except BaseException:
            entry['status']='request_failed_or_interrupted';save('attempts.json',attempts);raise

    client._request=request
    try:
        preparation=client.prepare();assert client.reserved==0;save('preparation.json',preparation)
        for repeat in range(1,REPEATS+1):
            for q in QUERIES:
                active.update(query_id=q,repeat=repeat);item=data[q]
                result=client.rerank(item['query'],item['papers'])
                assert result['ranking_ids'][20:]==[p['document_id'] for p in item['papers'][20:]]
                row=dict(query_id=q,query=item['query'],repeat=repeat,ranking_ids=result['ranking_ids'],trace=result['trace'])
                records.append(row);save('queries.json',records)
                print(json.dumps(dict(query=q,repeat=repeat,api_calls=row['trace']['api_calls'],retried=row['trace']['retried'],fallback=row['trace']['fallback'])),flush=True)
        summarize()
    finally:client.close()


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--summarize']:summarize()
    else:main()
