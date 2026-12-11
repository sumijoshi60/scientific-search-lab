"""Five live MiniLM->Haiku requests, bounded paid calls and frozen controls."""
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from claude_credentials import load_key,MODEL,API_VERSION,NoRedirect,check_key
from haiku_pilot_support import PilotBudget,usage_cost,schema,as_permutation_response
from llm_consensus import validated_order
from quality_experiment_search import QualitySearch,ROOT
from ettin68_quality_search import Ettin68QualitySearch
from ettin_rank_fusion import apply_ettin_fusion
from run_gemma_top20_pilot import SYSTEM

OUT=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
BASE=ROOT/'results/ndcg_improvement'
IDS=['1','12','25','38','50']


def write(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def saved(path):
    runs={}
    for r in csv.DictReader(path.open(),delimiter='\t'):runs.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return runs


def main():
    if (OUT/'attempts.json').exists() or (OUT/'measurements.json').exists():
        raise FileExistsError('Pilot already attempted; inspect before any additional paid requests')
    for n in ['payloads','responses','token_counts']:(OUT/n).mkdir(exist_ok=False)
    key=load_key();write(OUT/'model_access.json',check_key(key))
    opener=urllib.request.build_opener(NoRedirect)
    headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
    budget=PilotBudget();attempts=[]
    protocol=json.loads((OUT/'protocol_proposal.json').read_text())
    protocol.update(status='running',generation_api='https://api.anthropic.com/v1/messages',
        thinking='disabled',temperature='omitted as required byHaiku5.5 API',
        model_seed='Not offered by this Claude API; temporary IDs use prior queryID seed',
        schema='Supported JSON schema with20-ID enum; array length/uniqueness checked in app',
        price_per_million={'input':'0.10','output':'0.50'},
        budget='Reserve50000 input+1024 output tokens before each generation; counter must be<=40000; max10 calls; reserve never released',
        price_sources=['https://platform.claude.com/docs/en/about-claude/pricing'],
        started_at_utc=datetime.now(timezone.utc).isoformat())
    write(OUT/'protocol.json',protocol)
    files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+[ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore']
    files += [p for p in (BASE/'nemotron_single_full_v1').rglob('*') if p.is_file()]
    files += [p for p in (ROOT/'resource_pilots/llm_consensus_top20_v1').rglob('*') if p.is_file()]
    write(OUT/'run_protected_before.json',{str(p):sha(p) for p in files})
    queries={q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
    references=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv')
    results={};fixtures={};estimated_cost=0
    engine=QualitySearch()
    try:
        tick=perf_counter()
        engine.search('scientific coronavirus treatment','minilm',100)
        engine.search('coronavirus origins and initial symptoms','minilm',100)
        preparation=perf_counter()-tick
        for q in IDS:
            tick_total=perf_counter();base=engine.search(queries[q],'minilm',100)
            baseline_seconds=perf_counter()-tick_total
            wanted=references[q]
            if base['ranking_ids']!=[d for d,_ in wanted] or max(abs(a-b) for a,(_,b) in zip(base['ranking_scores'],wanted))>1e-5:
                raise ValueError('MiniLM control changed; stop before paid reranking')
            labels=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+int(q)).shuffle(labels)
            mapping=dict(zip(labels,base['ranking_ids'][:20]))
            fixtures[q]=dict(query=queries[q],papers=base['results'],mapping=mapping)
            write(OUT/'candidates.json',fixtures)
            user=json.dumps(dict(query=queries[q],papers=[dict(id=l,title=p['title'],abstract=p['text'])
                for l,p in zip(labels,base['results'][:20])]),ensure_ascii=False)
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)]
            count_seconds=[];tick_stage=perf_counter()

            def request_json(path,body):
                request=urllib.request.Request('https://api.anthropic.com'+path,
                    data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                try:
                    with opener.open(request,timeout=60) as r:data=json.load(r)
                except urllib.error.HTTPError as error:
                    raise RuntimeError(f'Claude HTTP{error.code}; pilot stopped, no automatic repeat or model switch') from None
                except (urllib.error.URLError,TimeoutError,OSError):
                    raise RuntimeError('Claude network failure; inspect saved ledger before any retry') from None
                return json.loads(json.dumps(data).replace(key,'[REDACTED]'))

            def send(messages,attempt):
                nonlocal estimated_cost
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=1024,
                    thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                tag=q+'_'+str(attempt)
                write(OUT/'payloads'/(tag+'.json'),body)
                count_body={k:body[k] for k in ['model','system','messages','output_config']}
                tick=perf_counter();count=request_json('/v1/messages/count_tokens',count_body)
                count_seconds.append(perf_counter()-tick)
                write(OUT/'token_counts'/(tag+'.json'),count)
                reserved=budget.authorize(count['input_tokens'])
                row=dict(query_id=q,attempt=attempt,call_number=len(attempts)+1,status='authorized',
                    counted_input_tokens=count['input_tokens'],maximum_reserved_usd=reserved,
                    cumulative_reserved_usd=str(budget.reserved),request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
                attempts.append(row);write(OUT/'attempts.json',attempts)
                tick=perf_counter()
                response=request_json('/v1/messages',body)
                row['api_seconds']=perf_counter()-tick
                write(OUT/'responses'/(tag+'.json'),response)
                if response.get('model')!=MODEL:raise RuntimeError('Returned model differs; no further calls')
                cost=usage_cost(response['usage']);estimated_cost+=cost
                row.update(status='response',usage=response['usage'],estimated_cost_usd=str(cost))
                write(OUT/'attempts.json',attempts)
                if estimated_cost>budget.cap:raise RuntimeError('Usage cost exceeded cap; no further calls')
                return as_permutation_response(response)

            outcome=validated_order(messages,mapping,send)
            rank=[mapping[d] for d in outcome['ranking']]+base['ranking_ids'][20:] if outcome['valid'] else base['ranking_ids']
            results[q]=dict(query_id=q,ranking_ids=rank,minilm_ids=base['ranking_ids'],minilm_scores=base['ranking_scores'],
                validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],
                baseline_seconds=baseline_seconds,haiku_stage_seconds=perf_counter()-tick_stage,
                request_seconds=perf_counter()-tick_total,token_count_seconds=sum(count_seconds))
            write(OUT/'measurements.partial.json',results)
            print(q,'/5','fallback',not outcome['valid'],'retry',outcome['retried'],
                  'total',round(results[q]['request_seconds'],3),'seconds; estimated cost',str(estimated_cost),flush=True)
    finally:engine.close()
    #Fresh same-session baseline only: no extra paid calls for the controls.
    control=Ettin68QualitySearch();control_rows={}
    refs=saved(BASE/'ettin68_full_v1/ettin68_fusion75/rankings.tsv')
    try:
        control.search('scientific coronavirus treatment',100);control.search('coronavirus origins and initial symptoms',100)
        for q in IDS:
            tick=perf_counter();raw=control.search(queries[q],100);fused=apply_ettin_fusion(raw,75,100)
            seconds=perf_counter()-tick
            if fused['ranking_ids']!=[d for d,_ in refs[q]]:raise ValueError('Current best control changed')
            control_rows[q]=dict(ranking_ids=fused['ranking_ids'],request_seconds=seconds)
    finally:control.close()
    write(OUT/'current_best_fresh.json',control_rows)
    write(OUT/'measurements.json',dict(queries=results,preparation_seconds=preparation,
        generation_calls=len(attempts),estimated_total_cost_usd=str(estimated_cost),
        total_reserved_usd=str(budget.reserved),cap_usd=str(budget.cap)))
    for p,h in json.loads((OUT/'run_protected_before.json').read_text()).items():
        if sha(Path(p))!=h:raise ValueError('Protected file changed: '+p)
    write(OUT/'run_status.json',dict(status='complete',queries=5,generation_calls=len(attempts),
        estimated_cost_usd=str(estimated_cost),full50_not_run=True,streamlit_unchanged=True))


if __name__=='__main__':main()
