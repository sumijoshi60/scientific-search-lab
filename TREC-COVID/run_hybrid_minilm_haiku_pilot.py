"""Original hybrid100 -> pinned MiniLM100 -> frozen Haiku20, five fixed topics."""
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from claude_credentials import load_key,check_key,MODEL,API_VERSION,NoRedirect
from haiku_pilot_support import PilotBudget,usage_cost,schema,as_permutation_response
from llm_consensus import validated_order
from quality_experiment_search import QualitySearch,ROOT
from run_gemma_top20_pilot import SYSTEM
from run_minilm_haiku_pilot import saved

BASE=ROOT/'results/ndcg_improvement'
OUT=ROOT/'resource_pilots/hybrid_minilm_haiku20_pilot_v1'
OLD=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
IDS=['1','12','25','38','50']


def write(path,data):
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preserved():
    for p,h in json.loads((OUT/'protected_before.json').read_text()).items():
        if not Path(p).is_file() or sha(Path(p))!=h:raise ValueError('Protected artifact changed: '+p)


def matches(result,reference):
    return (len(result['ranking_ids'])==len(reference)==100 and result['ranking_ids']==[d for d,_ in reference]
        and len(result['ranking_scores'])==100 and max(abs(s-t) for s,(_,t) in zip(result['ranking_scores'],reference))<=1e-5)


def main():
    OUT.mkdir(exist_ok=False)
    for n in ['queries','fixtures','payloads','responses','token_counts']:(OUT/n).mkdir()
    write(OUT/'protocol.json',dict(model=MODEL,api_version=API_VERSION,query_ids=IDS,
        scope='Five fixed pilot queries only; no full50 or live app changes',
        route='Existing original hybrid BM25+semantic RRF100 -> current_hybrid_minilm100 -> Haiku20, unchanged MiniLM tail80',
        control='Existing newer multifield BM25100 -> identical MiniLM100 -> Haiku20',
        constants='Same pinned MiniLM MPS/float32/batch16/512-token pair cap; same Haiku model,system prompt,schema,max1024,thinking disabled,one corrective retry,whole-MiniLM fallback',
        prompt=SYSTEM,temperature='omitted',seed='Opaque IDs only:20261126+queryID; no model seed',
        cap_usd='0.10',max_generation_calls=10,prices_per_million=dict(input='.10',output='.50'),
        price_source='https://platform.claude.com/docs/en/about-claude/pricing',
        latency='Actual live hybrid+MiniLM+Haiku requests including counter/retry/fallback, exclude preparation/browser; saved comparator LLM requests historical. Fresh local multifield BM25+MiniLM check before each new request.',
        transport='No automatic paid transport retries or model switches; save ledger before calls and each completed query',
        evaluation='Separate evaluator reads qrels after inference; reused exploratory queries, different retrieval candidate pools',
        started_at_utc=datetime.now(timezone.utc).isoformat()))
    files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+list((ROOT.parent/'Country Search').rglob('*.py'))
    files += [ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore',ROOT/'data/raw/queries.jsonl',ROOT/'data/raw/qrels/test.tsv']
    files += list(BASE.rglob('rankings.tsv'))
    for folder in [OLD,ROOT/'resource_pilots/minilm_sonnet_pilot_v1',ROOT/'resource_pilots/hybrid_haiku100_pilot_v1',
                   BASE/'minilm_haiku_full_v1',BASE/'nemotron_single_full_v1',ROOT/'results/semantic_hybrid',ROOT/'results/tinybert_rerank']:
        files += [p for p in folder.rglob('*') if p.is_file()]
    write(OUT/'protected_before.json',{str(p):sha(p) for p in files})
    key=load_key();write(OUT/'model_access.json',check_key(key));opener=urllib.request.build_opener(NoRedirect)
    headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
    queries={q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
    references=saved(BASE/'minilm_current_hybrid100_mps/rankings.tsv');control_refs=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv')
    hybrid_refs=saved(ROOT/'results/semantic_hybrid/hybrid/rankings.tsv')
    budget=PilotBudget();attempts=[];write(OUT/'attempts.json',attempts);rows={};engine=QualitySearch();reason='complete'
    try:
        tick=perf_counter()
        for method in ['current_hybrid_minilm','minilm']:
            engine.search('scientific coronavirus treatment',method,100)
            engine.search('coronavirus origins and initial symptoms',method,100)
        preparation=perf_counter()-tick
        for q in IDS:
            tick=perf_counter();control=engine.search(queries[q],'minilm',100);control_seconds=perf_counter()-tick
            if not matches(control,control_refs[q]):raise ValueError('Saved BM25/MiniLM control changed')
            if engine.control is not None:engine.control._clear_practice_results()
            total_start=perf_counter();base=engine.search(queries[q],'current_hybrid_minilm',100);base_seconds=perf_counter()-total_start
            if not matches(base,references[q]):raise ValueError('Saved hybrid/MiniLM IDs/order/scores changed before paid request')
            hybrid_ids=[d['document_id'] for d in sorted(base['results'],key=lambda d:d['hybrid_rank'])]
            if hybrid_ids!=[d for d,_ in hybrid_refs[q]]:raise ValueError('Original hybrid candidate order changed')
            labels=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+int(q)).shuffle(labels)
            mapping=dict(zip(labels,base['ranking_ids'][:20]))
            write(OUT/'fixtures'/(q+'.json'),dict(query=queries[q],papers=base['results'],mapping=mapping))
            user=json.dumps(dict(query=queries[q],papers=[dict(id=l,title=p['title'],abstract=p['text']) for l,p in zip(labels,base['results'][:20])]),ensure_ascii=False)
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)]
            old_body=json.loads((OLD/'payloads'/(q+'_1.json')).read_text())
            counters=[];stage_start=perf_counter()

            def request_json(path,body):
                req=urllib.request.Request('https://api.anthropic.com'+path,data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                try:
                    with opener.open(req,timeout=60) as r:response=json.load(r)
                except urllib.error.HTTPError as error:raise RuntimeError(f'Claude HTTP{error.code}; stopped, no automatic repeat') from None
                except (urllib.error.URLError,TimeoutError,OSError):raise RuntimeError('Claude network failure; inspect ledger before repeat') from None
                return json.loads(json.dumps(response).replace(key,'[REDACTED]'))

            def send(messages,attempt):
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=1024,
                    thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                #Only the candidate paper content/order may differ from the prior cascade.
                if {k:v for k,v in body.items() if k!='messages'}!={k:v for k,v in old_body.items() if k!='messages'}:
                    raise ValueError('Haiku model/prompt/schema/settings changed')
                tag=q+'_'+str(attempt);write(OUT/'payloads'/(tag+'.json'),body)
                tick=perf_counter();count=request_json('/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                counters.append(perf_counter()-tick);write(OUT/'token_counts'/(tag+'.json'),count)
                amount=budget.authorize(count['input_tokens'])
                row=dict(query_id=q,attempt=attempt,call_number=len(attempts)+1,status='authorized',counted_input_tokens=count['input_tokens'],
                    maximum_reserved_usd=amount,cumulative_reserved_usd=str(budget.reserved),request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
                attempts.append(row);write(OUT/'attempts.json',attempts);tick=perf_counter()
                try:
                    response=request_json('/v1/messages',body);write(OUT/'responses'/(tag+'.json'),response)
                    row.update(status='response',usage=response.get('usage'),model_returned=response.get('model'))
                    if response.get('model')!=MODEL:raise ValueError('Returned model changed')
                    row['estimated_cost_usd']=str(usage_cost(response['usage']))
                except BaseException:row['interrupted']=True;raise
                finally:row['api_seconds']=perf_counter()-tick;write(OUT/'attempts.json',attempts)
                return as_permutation_response(response)

            outcome=validated_order(messages,mapping,send)
            final=[mapping[d] for d in outcome['ranking']]+base['ranking_ids'][20:] if outcome['valid'] else base['ranking_ids']
            record=dict(query_id=q,query=queries[q],hybrid_ids=hybrid_ids,minilm_ids=base['ranking_ids'],minilm_scores=base['ranking_scores'],
                control_minilm_ids=control['ranking_ids'],control_minilm_seconds=control_seconds,ranking_ids=final,
                validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],
                baseline_seconds=base_seconds,llm_stage_seconds=perf_counter()-stage_start,request_seconds=perf_counter()-total_start,token_count_seconds=sum(counters))
            if len(final)!=100 or len(set(final))!=100 or set(final)!=set(hybrid_ids) or final[20:]!=base['ranking_ids'][20:]:raise ValueError('Invalid final candidate identity/tail')
            rows[q]=record;write(OUT/'queries'/(q+'.json'),record)
            print(f'{len(rows)}/5 saved; query {q}; full {record["request_seconds"]:.3f}s; retry {record["retried"]}; fallback {record["fallback"]}',flush=True)
        check_preserved();write(OUT/'measurements.json',dict(queries=rows,preparation_seconds=preparation,generation_calls=len(attempts),
            estimated_total_cost_usd=str(sum((usage_cost(a['usage']) for a in attempts),Decimal(0))),reserved_usd=str(budget.reserved),cap_usd=str(budget.cap)))
    except BaseException:reason='interrupted_requires_inspection';raise
    finally:
        engine.close();write(OUT/'run_status.json',dict(status=reason,completed_queries=len(rows),generation_calls=len(attempts),full50_not_run=True,streamlit_unchanged=True))


if __name__=='__main__':main()
