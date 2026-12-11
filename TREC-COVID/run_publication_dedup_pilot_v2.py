"""Checkpointed paired five-query pilot, using one shared local reranker.

No completed search or interrupted generation is silently repeated. The existing
Haiku validation/retry/fallback policy and hard native budgets remain in force.
"""
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

from haiku_live_client import HaikuUnavailable
from quality_experiment_search import QualitySearch
from streamlit_dedup_engine import DedupCachedSearch,METHOD

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OUT=ROOT/'results/publication_dedup_v1'
PILOT=OUT/'pilot_v2'
RESERVE=Decimal('0.005512')

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');t.replace(p)

def main():
    protocol=read(OUT/'revision2_protocol.json')
    prior_attempts=read(OUT/'pilot/attempts.json')
    assert len(prior_attempts)==protocol['previous_generations']==10
    ids=protocol['pilot_query_ids']
    assert ids==['DRAFT-01','DRAFT-12','DRAFT-22','DRAFT-25','DRAFT-50']
    assert protocol['pilot_paid_generation_cap']==20 and protocol['pilot_reservation_cap_USD']=='0.12'
    PILOT.mkdir(exist_ok=True)
    for n in ['queries','payloads','responses']:(PILOT/n).mkdir(exist_ok=True)
    ledger_path=PILOT/'attempts.json'
    attempts=read(ledger_path) if ledger_path.exists() else []
    if not ledger_path.exists():save(ledger_path,attempts)
    for a in attempts:
        if not (PILOT/'queries'/f"{a['query_id']}_{a['mode']}.json").exists():
            raise ValueError('An interrupted paid attempt needs offline recovery; it will not be repeated.')
    code=['run_publication_dedup_pilot_v2.py','publication_identity.py','publication_dedup_search.py','streamlit_dedup_engine.py',
          'quality_experiment_search.py','haiku_live_client.py','haiku_relevance_prompt.py',
          'quality_model_worker.py','quality_cross_encoder.py']
    frozen={str((ROOT/n).relative_to(BASE)):sha(ROOT/n) for n in code}
    frozen.update({str((OUT/'revision2_protocol.json').relative_to(BASE)):sha(OUT/'revision2_protocol.json'),
        str((OUT/'grouping_v2/groups.json').relative_to(BASE)):sha(OUT/'grouping_v2/groups.json'),
        str((OUT/'grouping_v2/manifest.json').relative_to(BASE)):sha(OUT/'grouping_v2/manifest.json')})
    if (PILOT/'frozen_inputs.json').exists():
        assert read(PILOT/'frozen_inputs.json')==frozen,'Pilot settings changed after its first invocation'
    else:save(PILOT/'frozen_inputs.json',frozen)
    engine=DedupCachedSearch(cache_path=PILOT/'unused_result_cache.sqlite3')
    native=engine.haiku_client._request
    active={}

    def request(key,session,path,body):
        if path!='/v1/messages':return native(key,session,path,body)
        total=perf_counter()
        if len(prior_attempts)+len(attempts)>=20 or RESERVE*(len(prior_attempts)+len(attempts)+1)>Decimal('0.12'):
            raise HaikuUnavailable('Prospective paired-pilot generation budget reached.')
        qid,mode=active['query_id'],active['mode']
        n=1+sum(a['query_id']==qid and a['mode']==mode for a in attempts)
        if n>2:raise HaikuUnavailable('Two attempts already recorded for this pilot request.')
        token=f'{qid}_{mode}_{n}'
        entry=dict(query_id=qid,mode=mode,attempt=n,status='reserved_before_request',
            reservation_USD=str(RESERVE),payload_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
        attempts.append(entry);save(ledger_path,attempts);save(PILOT/'payloads'/f'{token}.json',body)
        started=perf_counter()
        try:
            response=native(key,session,path,body)
        except BaseException:
            duration=perf_counter()-started
            entry.update(status='failed_or_interrupted',native_seconds=duration)
            save(ledger_path,attempts)
            active['checkpoint_overhead']+=perf_counter()-total-duration
            raise
        duration=perf_counter()-started
        entry.update(status='response',native_seconds=duration,usage=response.get('usage'),model=response.get('model'))
        save(PILOT/'responses'/f'{token}.json',response);save(ledger_path,attempts)
        active['checkpoint_overhead']+=perf_counter()-total-duration
        return response

    engine.haiku_client._request=request
    try:
        preparation=engine.prepare(METHOD)
        assert engine.haiku_client.reserved==0
        assert engine.minilm_engine.minilm is engine.dedup_engine.minilm
        assert engine.publication_groups.revision==read(OUT/'grouping_v2/manifest.json')['groups_sha256']
        save(PILOT/'preparation.json',dict(preparation=preparation,paid_generations=0,
            shared_worker=engine.dedup_engine.minilm.stats()))
        groups=engine.publication_groups
        for number,qid in enumerate(ids):
            historical=read(ROOT/'results/new_questions_stage_eval_v1/queries'/f'{qid}.json')
            query=historical['query']
            modes=['reference','deduplicated'] if number%2==0 else ['deduplicated','reference']
            for mode in modes:
                destination=PILOT/'queries'/f'{qid}_{mode}.json'
                if destination.exists():continue
                for path,digest in frozen.items():assert sha(BASE/path)==digest,('Pilot input changed',path)
                active.clear();active.update(query_id=qid,mode=mode,checkpoint_overhead=0.)
                tick=perf_counter()
                if mode=='reference':
                    local=QualitySearch.search(engine.dedup_engine,query,'minilm',100)
                    local_seconds=perf_counter()-tick
                    output=engine.haiku_client.rerank(query,local['results'])
                    ranks=dict(bm25=[p['document_id'] for p in sorted(local['results'],key=lambda p:p['hybrid_rank'])],
                        minilm=local['ranking_ids'],haiku=output['ranking_ids'])
                    trace=output['trace'];extra={}
                else:
                    result=engine.normal_search(METHOD,query,100)
                    ranks=result['stage_rankings'];trace=result['haiku_trace']
                    local_seconds=result['baseline_request_seconds'];extra=dict(dedup_trace=result['publication_dedup'])
                raw_seconds=perf_counter()-tick
                for name,ranking in ranks.items():
                    assert len(ranking)==100 and len(set(ranking))==100,(qid,mode,name,'candidate count')
                    if mode=='deduplicated':assert len({groups.group_for(d)for d in ranking})==100
                assert ranks['haiku'][20:]==ranks['minilm'][20:]
                assert set(ranks['haiku'][:20])==set(ranks['minilm'][:20])
                if trace['fallback']:assert ranks['haiku']==ranks['minilm']
                row=dict(query_id=qid,query=query,mode=mode,rankings=ranks,
                    measurements=dict(source='fresh paired warmed uncached backend; Compare disabled',
                        request_latency_seconds=raw_seconds-active['checkpoint_overhead'],raw_request_seconds=raw_seconds,
                        checkpoint_wrapper_overhead_seconds=active['checkpoint_overhead'],local_seconds=local_seconds,
                        api_cost_usd=trace['estimated_cost_usd'],api_generations=trace['api_calls'],
                        retried=trace['retried'],fallback=trace['fallback']),
                    haiku_trace=trace,worker_pid=engine.dedup_engine.minilm.stats()['pid'],
                    historical_haiku_ids=historical['rankings']['haiku'],**extra)
                save(destination,row)
                print(json.dumps(dict(query_id=qid,mode=mode,seconds=row['measurements']['request_latency_seconds'],
                    duplicate_top10=10-len({groups.group_for(d)for d in ranks['haiku'][:10]}),
                    retried=trace['retried'],fallback=trace['fallback'])),flush=True)
        rows=[]
        for qid in ids:
            a=read(PILOT/'queries'/f'{qid}_reference.json');b=read(PILOT/'queries'/f'{qid}_deduplicated.json')
            rows.append(dict(query_id=qid,query=a['query'],reference_rankings=a['rankings'],
                deduplicated_rankings=b['rankings'],reference_measurements=a['measurements'],
                deduplicated_measurements=b['measurements']))
        save(PILOT/'input.json',dict(label_source='TREC-COVID/results/top10_fulltext_followup_v1/ai_relevance_judgments_v3.json',
            groups='TREC-COVID/results/publication_dedup_v1/grouping_v2/groups.json',queries=rows))
        for path,digest in frozen.items():assert sha(BASE/path)==digest
        save(PILOT/'completion.json',dict(status='passed',queries=5,searches=10,paid_generations=len(attempts),
            maximum_reservation_usd=str(RESERVE*len(attempts)),global_generations_including_first_pilot=len(prior_attempts)+len(attempts),global_maximum_reservation_usd=str(RESERVE*(len(prior_attempts)+len(attempts))),one_shared_minilm_worker=True,
            all_new_rankings_have100_unique_publications=True,settings_frozen=True,query_order=ids,
            alternating_mode_order=True,complete_result_cache_used=False,Compare_used=False))
    finally:engine.close()

if __name__=='__main__':main()
