"""Read-only local50 profiling plus analysis of existing paid-call timings.

No Claude client or credentials are used. Production search code is unchanged.
"""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from quality_experiment_search import QualitySearch,ROOT
from streamlit_warm_engine import LOAD_QUERY,PRACTICE_QUERY

OUT=ROOT/'results/minilm_haiku_stage_profile_v1'
REF=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1'


def write(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(mean_seconds=float(a.mean()),median_seconds=float(np.median(a)),
                p95_seconds=float(np.quantile(a,.95)),max_seconds=float(a.max()))


def main():
    OUT.mkdir(exist_ok=False)
    protected=[ROOT/n for n in ['quality_experiment_search.py','quality_cross_encoder.py',
        'quality_model_worker.py','haiku_live_client.py','streamlit_haiku_engine.py','app.py']]
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    write('protected_before.json',manifest)
    engine=QualitySearch();rows=[];active={}
    try:
        tick=perf_counter();engine.search(LOAD_QUERY,'minilm',100);engine.search(PRACTICE_QUERY,'minilm',100)
        write('preparation.json',dict(seconds=perf_counter()-tick,paid_calls=0,excluded_from_warm_timings=True))
        original_lexical=engine.lexical.search;original_records=engine.records.request;original_rerank=engine.minilm.rerank

        def lexical(*args,**kwargs):
            tick=perf_counter()
            try:return original_lexical(*args,**kwargs)
            finally:active['bm25_seconds']=perf_counter()-tick

        def records(operation,**kwargs):
            tick=perf_counter()
            try:return original_records(operation,**kwargs)
            finally:active['postgres_'+operation+'_seconds']=perf_counter()-tick

        def rerank(*args,**kwargs):
            tick=perf_counter();result=original_rerank(*args,**kwargs)
            active['minilm_worker_roundtrip_seconds']=perf_counter()-tick
            active['minilm_scoring_seconds']=result['trace']['seconds']
            active['minilm_unique_texts']=result['trace']['unique_texts']
            return result

        engine.lexical.search=lexical;engine.records.request=records;engine.minilm.rerank=rerank
        for i in range(1,51):
            q=str(i);fixture=json.loads((REF/'fixtures'/f'{q}.json').read_text())
            active.clear();result=engine.search(fixture['query'],'minilm',100)
            expected=fixture['papers'];ids=[p['document_id'] for p in expected]
            same_order=result['ranking_ids']==ids
            delta=max(abs(a-b['score']) for a,b in zip(result['ranking_scores'],expected)) if same_order else None
            if not same_order or delta>1e-5:raise ValueError(f'MiniLM output changed for query {q}')
            row=dict(query_id=q,query=fixture['query'],total_seconds=result['request_seconds'],
                retrieval_and_lookup_seconds=result['retrieval_and_lookup_seconds'],**active,
                ranking_ids=result['ranking_ids'],saved_order_matches=True,max_score_difference=delta)
            rows.append(row);write('local_queries.json',rows)
            if i%10==0:print(json.dumps(dict(completed=i,queries=50,last_seconds=row['total_seconds'])),flush=True)
        timing_keys=[k for k in rows[0] if k.endswith('_seconds')]
        summary=dict(queries=50,paid_calls=0,all_saved_MiniLM_orders_match=True,
            max_score_difference=max(r['max_score_difference'] for r in rows),
            stages={key:stats([r[key] for r in rows]) for key in timing_keys},
            minilm_unique_texts=dict(min=min(r['minilm_unique_texts'] for r in rows),
                max=max(r['minilm_unique_texts'] for r in rows)))
        live=ROOT/'results/haiku_connection_reuse_v1'
        traces=[r for r in json.loads((live/'live_records.json').read_text()) if r['mode']=='after']
        attempts=[r for r in json.loads((live/'live_attempts.json').read_text()) if r['mode']=='after']
        summary['previous_five_live_queries']=dict(queries=5,new_paid_calls=0,
            stages={key:stats([r['timings'][key] for r in traces]) for key in ['access_seconds','counter_seconds','generation_seconds']},
            input_tokens_mean=float(np.mean([r['usage']['input_tokens'] for r in attempts])),
            output_tokens_mean=float(np.mean([r['usage']['output_tokens'] for r in attempts])),
            note='Existing paired run; generation includes upload, provider queue/inference, download and JSON decoding. Not pure model compute.')
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest.items())
        summary['production_sources_unchanged']=True
        write('summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
