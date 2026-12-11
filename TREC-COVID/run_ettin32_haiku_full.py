"""Ettin32/Haiku20 with the frozen clearer prompt; full50 plus local MiniLM controls."""
import argparse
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
from haiku_pilot_support import usage_cost,schema,as_permutation_response,MAX_INPUT,MAX_OUTPUT,INPUT_RATE,OUTPUT_RATE
from llm_consensus import validated_order
from quality_experiment_search import QualitySearch,ROOT
from ettin_quality_search import EttinQualitySearch
from run_minilm_haiku_pilot import saved
from haiku_relevance_prompt import SYSTEM

BASE=ROOT/'results/ndcg_improvement'
OUT=BASE/'ettin32_haiku_clearer_top20_full_v1'
IDS=[str(i) for i in range(1,51)]
CAP=Decimal('.60')
RESERVE=MAX_INPUT*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE


def write(path,data):
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def reserve(count,calls):
    if not isinstance(count,int) or not 0<count<=40000:raise ValueError('Input exceeds conservative reservation limit')
    if not isinstance(calls,int) or not 0<=calls<100 or (calls+1)*RESERVE>CAP:raise ValueError('Full-study request or spending reservation cap reached')
    return str(RESERVE)


def check_preserved():
    changed=[p for p,h in json.loads((OUT/'protected_before.json').read_text()).items() if not Path(p).is_file() or sha(Path(p))!=h]
    if changed:raise ValueError('Protected artifacts changed: '+repr(changed))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    queries=sorted(map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines()),key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=IDS:raise ValueError('Need all50 unchanged original queries')
    if not args.resume:
        OUT.mkdir(exist_ok=False)
        for name in ['queries','fixtures','payloads','responses','token_counts','sessions','minilm_controls']:(OUT/name).mkdir()
        write(OUT/'protocol.json',dict(model=MODEL,api_version=API_VERSION,query_ids=IDS,prompt_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),comparison_system_prompt=SYSTEM,
            route='Same multifield BM25 top100 -> pinned Ettin32 ranks100 -> unchanged clearer-prompt Haiku20; retain Ettin tail80; no rank fusion',
            system_prompt=SYSTEM,thinking='disabled',temperature='omitted',seed='Opaque ID shuffle only:20261126+queryID',
            output='Same schema,1024-token limit, every20-ID once, one corrective retry, then whole Ettin100 fallback',
            max_calls=100,cap_usd=str(CAP),reserve_per_call_usd=str(RESERVE),count_limit=40000,reserved_input_tokens=MAX_INPUT,
            prices_per_million_usd=dict(input='.10',output='.50'),price_source='https://platform.claude.com/docs/en/about-claude/pricing',
            cost='Conservative unreleased reservations across all attempts; no model switches, credit purchases or transport retries',
            controls='Check Ettin IDs/order/scores against saved50-query run and candidate membership against MiniLM; identical clearer prompt/API settings; candidate paper text/order may differ; fresh50 local MiniLM controls and saved complete MiniLM/Haiku comparator',
            timing='Actual full live request including free counter, validation,retry,fallback; paired local Ettin timing from same pass, plus separate fresh local MiniLM50 controls. Old complete LLM controls historical. Exclude preparation/browser.',
            scope='All50 reused exploratory topics, fixed reranker swap, unchanged clearer rubric/top20, no tuning; separate evaluator reads judgments only after inference',
            streamlit='Unchanged, no automatic promotion',created_at_utc=datetime.now(timezone.utc).isoformat()))
        files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+list((ROOT.parent/'Country Search').rglob('*.py'))
        files += [ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore',ROOT/'data/raw/queries.jsonl',ROOT/'data/raw/qrels/test.tsv']
        files += list(BASE.rglob('rankings.tsv'))+list(BASE.rglob('evaluation.json'))
        for folder in [BASE/'minilm_haiku_full_v1',BASE/'nemotron_single_full_v1',BASE/'minilm60_bm25_haiku_full_v1',BASE/'minilm_haiku_relevance_prompt_full_v1',BASE/'minilm_haiku_clearer_top30_full_v1',ROOT/'resource_pilots/minilm_haiku_pilot_v1']:
            files += [p for p in folder.rglob('*') if p.is_file()]
        write(OUT/'protected_before.json',{str(p):sha(p) for p in files});write(OUT/'attempts.json',[])
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol['model']!=MODEL or protocol['query_ids']!=IDS or protocol['prompt_sha256']!=hashlib.sha256(SYSTEM.encode()).hexdigest():raise ValueError('Protocol changed')
    check_preserved();attempts=json.loads((OUT/'attempts.json').read_text());completed={p.stem for p in (OUT/'queries').glob('*.json')}
    if any(a['query_id'] not in completed for a in attempts):raise ValueError('Interrupted query requires inspection before repeat')
    if len(completed)==50 and len(list((OUT/'minilm_controls').glob('*.json')))==50:print('All50 complete; no new calls',flush=True);return
    key=load_key();write(OUT/'model_access.json',check_key(key));opener=urllib.request.build_opener(NoRedirect)
    headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
    raw_ref=saved(BASE/'ettin32_full_v1/ettin/rankings.tsv');minilm_ref=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv')
    sid=str(len(list((OUT/'sessions').glob('*.json')))+1).zfill(3)
    session=dict(id=sid,started_at_utc=datetime.now(timezone.utc).isoformat(),queries=[],completed_before=len(completed))
    write(OUT/'sessions'/(sid+'.json'),session);engine=EttinQualitySearch();reason='complete'
    try:
        tick=perf_counter();engine.search('scientific coronavirus treatment',100)
        engine.search('coronavirus origins and initial symptoms',100);session['preparation_seconds']=perf_counter()-tick
        for q in queries:
            qid=q['_id']
            if qid in completed:continue
            if len(attempts)+2>100 or (len(attempts)+2)*RESERVE>CAP:raise RuntimeError('Cannot reserve a complete query plus corrective retry')
            total_start=perf_counter();raw=engine.search(q['text'],100);ettin_seconds=perf_counter()-total_start
            baseline_seconds=ettin_seconds
            for result,ref,tolerance in [(raw,raw_ref[qid],1e-5)]:
                if result['ranking_ids']!=[d for d,_ in ref] or max(abs(a-b) for a,(_,b) in zip(result['ranking_scores'],ref))>tolerance:
                    raise ValueError('Saved Ettin32 control changed; stop before paid call')
            if set(raw['ranking_ids'])!=set(d for d,_ in minilm_ref[qid]):raise ValueError('Candidate membership differs from MiniLM')
            labels=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+int(qid)).shuffle(labels)
            mapping=dict(zip(labels,raw['ranking_ids'][:20]))
            write(OUT/'fixtures'/(qid+'.json'),dict(query=q['text'],papers=raw['results'],mapping=mapping))
            user=json.dumps(dict(query=q['text'],papers=[dict(id=l,title=p['title'],abstract=p['text']) for l,p in zip(labels,raw['results'][:20])]),ensure_ascii=False)
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)]
            old_folder=BASE/'minilm_haiku_relevance_prompt_full_v1'
            old_body=json.loads((old_folder/'payloads'/(qid+'_1.json')).read_text());counters=[];stage_start=perf_counter()

            def request_json(path,body):
                request=urllib.request.Request('https://api.anthropic.com'+path,data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                try:
                    with opener.open(request,timeout=60) as response:data=json.load(response)
                except urllib.error.HTTPError as error:raise RuntimeError(f'Claude HTTP{error.code}; stopped without repeat') from None
                except (urllib.error.URLError,TimeoutError,OSError):raise RuntimeError('Transport failure; inspect ledger before repeat') from None
                return json.loads(json.dumps(data).replace(key,'[REDACTED]'))

            def send(messages,attempt):
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=MAX_OUTPUT,
                    thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                if {k:v for k,v in body.items() if k!='messages'}!={k:v for k,v in old_body.items() if k!='messages'} or json.loads(body['messages'][0]['content'])['query']!=json.loads(old_body['messages'][0]['content'])['query']:
                    raise ValueError('Haiku prompt/settings or query differ from clearer MiniLM control')
                tag=qid+'_'+str(attempt)
                if (OUT/'responses'/(tag+'.json')).exists():raise ValueError('Response exists; no paid repeat')
                write(OUT/'payloads'/(tag+'.json'),body);tick=perf_counter()
                count=request_json('/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                counters.append(perf_counter()-tick);write(OUT/'token_counts'/(tag+'.json'),count)
                amount=reserve(count['input_tokens'],len(attempts))
                row=dict(query_id=qid,attempt=attempt,session=sid,call_number=len(attempts)+1,status='authorized',counted_input_tokens=count['input_tokens'],
                    maximum_reserved_usd=amount,request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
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
            final=[mapping[d] for d in outcome['ranking']]+raw['ranking_ids'][20:] if outcome['valid'] else raw['ranking_ids']
            if len(final)!=100 or len(set(final))!=100 or set(final)!=set(raw['ranking_ids']) or final[20:]!=raw['ranking_ids'][20:]:raise ValueError('Invalid final identity/tail')
            record=dict(query_id=qid,query=q['text'],ettin_ids=raw['ranking_ids'],ettin_scores=raw['ranking_scores'],
                baseline_ids=raw['ranking_ids'],baseline_scores=raw['ranking_scores'],ranking_ids=final,
                validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],
                ettin_seconds=ettin_seconds,baseline_seconds=baseline_seconds,
                llm_stage_seconds=perf_counter()-stage_start,request_seconds=perf_counter()-total_start,token_count_seconds=sum(counters))
            write(OUT/'queries'/(qid+'.json'),record);completed.add(qid);session['queries'].append(qid);write(OUT/'sessions'/(sid+'.json'),session)
            cost=sum((Decimal(a['estimated_cost_usd']) for a in attempts),Decimal(0))
            print(f'{len(completed)}/50 saved; query {qid}; total {record["request_seconds"]:.3f}s; retry {record["retried"]}; fallback {record["fallback"]}; cost ${cost}',flush=True)
        engine.close();engine=QualitySearch()
        tick=perf_counter();engine.search('scientific coronavirus treatment','minilm',100)
        engine.search('coronavirus origins and initial symptoms','minilm',100)
        session['minilm_preparation_seconds']=perf_counter()-tick
        for q in queries:
            qid=q['_id']
            if (OUT/'minilm_controls'/(qid+'.json')).exists():continue
            tick=perf_counter();control=engine.search(q['text'],'minilm',100);seconds=perf_counter()-tick
            if control['ranking_ids']!=[d for d,_ in minilm_ref[qid]] or max(abs(a-b) for a,(_,b) in zip(control['ranking_scores'],minilm_ref[qid]))>1e-5:
                raise ValueError('Fresh MiniLM control changed')
            write(OUT/'minilm_controls'/(qid+'.json'),dict(query_id=qid,ranking_ids=control['ranking_ids'],ranking_scores=control['ranking_scores'],request_seconds=seconds))
            count=len(list((OUT/'minilm_controls').glob('*.json')))
            if count%10==0:print(f'Fresh local MiniLM controls {count}/50',flush=True)
        check_preserved()
    except BaseException:reason='interrupted_requires_inspection';raise
    finally:
        engine.close();session.update(ended_at_utc=datetime.now(timezone.utc).isoformat(),reason=reason);write(OUT/'sessions'/(sid+'.json'),session)
        write(OUT/'run_status.json',dict(status=reason,completed_queries=len(completed),generation_calls=len(attempts),target_queries=50,streamlit_unchanged=True))


if __name__=='__main__':main()
