"""Resumable full50 extension of the frozen MiniLM/Haiku pilot; no app changes."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from claude_credentials import load_key, check_key, MODEL, API_VERSION, NoRedirect
from haiku_pilot_support import usage_cost, schema, as_permutation_response, MAX_INPUT, MAX_OUTPUT, INPUT_RATE, OUTPUT_RATE
from llm_consensus import validated_order
from quality_experiment_search import QualitySearch, ROOT
from ettin68_quality_search import Ettin68QualitySearch
from ettin_rank_fusion import apply_ettin_fusion
from run_gemma_top20_pilot import SYSTEM
from run_minilm_haiku_pilot import saved

BASE=ROOT/'results/ndcg_improvement'
OUT=BASE/'minilm_haiku_full_v1'
PILOT=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
IDS=[str(i) for i in range(1,51)]
CAP=Decimal('0.60')
RESERVE=MAX_INPUT*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE


def write(path,value):
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preserved():
    changed=[p for p,h in json.loads((OUT/'protected_before.json').read_text()).items()
             if not Path(p).is_file() or sha(Path(p))!=h]
    if changed:raise ValueError('Protected artifacts changed: '+repr(changed))


def reserve(count,attempts,pilot_cost):
    if not isinstance(count,int) or not 0<count<=40000:raise ValueError('Input outside reserved token limit')
    if len(attempts)>=90:raise ValueError('Maximum90 new generation attempts reached')
    used=pilot_cost+sum(Decimal(a['maximum_reserved_usd']) for a in attempts)
    if used+RESERVE>CAP:raise ValueError('Application cost reservation cap reached')
    return str(RESERVE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    queries=sorted(map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines()),key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=IDS:raise ValueError('Need50 unchanged original queries')
    pilot=json.loads((PILOT/'measurements.json').read_text())
    if not args.resume:
        OUT.mkdir(exist_ok=False)
        for n in ['queries','payloads','responses','token_counts','fixtures','controls','sessions']:(OUT/n).mkdir()
        protocol=dict(model=MODEL,api_version=API_VERSION,query_ids=IDS,system_prompt=SYSTEM,
            route='PostgreSQL-built multifield BM25100 -> MiniLM100 -> Haiku20; retain MiniLM tail80',
            pilot_query_ids=list(pilot['queries']),pilot_results_reused=True,
            prompt='Original query, top20 titles and abstracts, unchanged pilot order and opaque IDs',
            thinking='disabled',temperature='omitted',seed='ID shuffle only:20261126+queryID; no model seed available',
            validation='Supported JSON schema; app checks complete20-ID permutation; one corrective retry; then whole MiniLM fallback',
            cap_usd=str(CAP),max_new_generation_attempts=90,reserve_per_call_usd=str(RESERVE),
            input_counter_limit=40000,reserved_input_tokens=MAX_INPUT,max_output_tokens=MAX_OUTPUT,
            prices_per_million_usd=dict(input='0.10',output='0.50'),
            price_source='https://platform.claude.com/docs/en/about-claude/pricing',
            cost_policy='Pilot actual estimate plus cumulative unreleased reservations <=0.60; no model switch or credit purchases',
            transport='No automatic transport retries; stop for inspection on interrupted paid requests',
            scope='All50 reused exploratory queries; supplied qrels read only by separate post-inference evaluator',
            timing='Pilot5 reused timings;45 new complete requests include token counter; fresh Ettin/BM25 controls50. Loading/browser excluded. Nemotron saved historical.',
            created_at_utc=datetime.now(timezone.utc).isoformat())
        write(OUT/'protocol.json',protocol)
        files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))
        files+=list((ROOT.parent/'Country Search').rglob('*.py'))
        files += [ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore',ROOT/'data/raw/queries.jsonl',ROOT/'data/raw/qrels/test.tsv']
        files += list(BASE.rglob('rankings.tsv'))
        for folder in [PILOT,BASE/'nemotron_single_full_v1']:
            files += [p for p in folder.rglob('*') if p.is_file()]
        write(OUT/'protected_before.json',{str(p):sha(p) for p in files})
        write(OUT/'attempts.json',[])
        for q,r in pilot['queries'].items():
            record=dict(r,origin='reused_five_query_pilot',query=next(x['text'] for x in queries if x['_id']==q))
            write(OUT/'queries'/(q+'.json'),record)
    protocol=json.loads((OUT/'protocol.json').read_text())
    if protocol['model']!=MODEL or protocol['query_ids']!=IDS:raise ValueError('Protocol mismatch')
    check_preserved()
    attempts=json.loads((OUT/'attempts.json').read_text())
    completed={p.stem for p in (OUT/'queries').glob('*.json')}
    if any(a['query_id'] not in completed for a in attempts):
        raise ValueError('Interrupted query needs inspection before resume; no repeat sent')
    pilot_cost=Decimal(pilot['estimated_total_cost_usd'])
    sid=str(len(list((OUT/'sessions').glob('*.json')))+1).zfill(3)
    session=dict(id=sid,started_at_utc=datetime.now(timezone.utc).isoformat(),queries=[],controls=[],completed_before=len(completed))
    write(OUT/'sessions'/(sid+'.json'),session)
    engine=None;reason='complete'
    try:
        if len(completed)<50:
            key=load_key();write(OUT/'model_access.json',check_key(key))
            opener=urllib.request.build_opener(NoRedirect)
            headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
            references=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv')
            engine=QualitySearch();tick=perf_counter()
            engine.search('scientific coronavirus treatment','minilm',100)
            engine.search('coronavirus origins and initial symptoms','minilm',100)
            session['minilm_preparation_seconds']=perf_counter()-tick
            for q in queries:
                qid=q['_id']
                if qid in completed:continue
                #Reserve capacity for both initial call and possible corrective retry before beginning.
                if pilot_cost+(len(attempts)+2)*RESERVE>CAP or len(attempts)+2>90:
                    raise RuntimeError('Insufficient conservative budget for another whole query')
                tick_total=perf_counter();base=engine.search(q['text'],'minilm',100)
                baseline_seconds=perf_counter()-tick_total
                wanted=references[qid]
                if base['ranking_ids']!=[d for d,_ in wanted] or max(abs(s-t) for s,(_,t) in zip(base['ranking_scores'],wanted))>1e-5:
                    raise ValueError('MiniLM IDs/order/scores changed; stop before paid call')
                labels=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+int(qid)).shuffle(labels)
                mapping=dict(zip(labels,base['ranking_ids'][:20]))
                write(OUT/'fixtures'/(qid+'.json'),dict(query=q['text'],mapping=mapping,papers=base['results']))
                user=json.dumps(dict(query=q['text'],papers=[dict(id=l,title=p['title'],abstract=p['text'])
                    for l,p in zip(labels,base['results'][:20])]),ensure_ascii=False)
                messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)]
                count_seconds=[];tick_stage=perf_counter()

                def request_json(path,body):
                    req=urllib.request.Request('https://api.anthropic.com'+path,data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                    try:
                        with opener.open(req,timeout=60) as response:data=json.load(response)
                    except urllib.error.HTTPError as error:
                        raise RuntimeError(f'Claude HTTP{error.code}; stopped without automatic repeat') from None
                    except (urllib.error.URLError,TimeoutError,OSError):
                        raise RuntimeError('Claude transport failed; inspect ledger before any repeat') from None
                    return json.loads(json.dumps(data).replace(key,'[REDACTED]'))

                def send(messages,attempt):
                    body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=MAX_OUTPUT,
                        thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                    tag=qid+'_'+str(attempt)
                    if (OUT/'responses'/(tag+'.json')).exists():raise ValueError('Response already exists; no repeat')
                    write(OUT/'payloads'/(tag+'.json'),body)
                    tick=perf_counter()
                    count=request_json('/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                    count_seconds.append(perf_counter()-tick);write(OUT/'token_counts'/(tag+'.json'),count)
                    amount=reserve(count['input_tokens'],attempts,pilot_cost)
                    row=dict(query_id=qid,session=sid,attempt=attempt,call_number=len(attempts)+1,
                        status='authorized',counted_input_tokens=count['input_tokens'],maximum_reserved_usd=amount,
                        request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
                    attempts.append(row);write(OUT/'attempts.json',attempts)
                    tick=perf_counter()
                    try:
                        response=request_json('/v1/messages',body)
                        write(OUT/'responses'/(tag+'.json'),response)
                        row.update(status='response',usage=response.get('usage'),model_returned=response.get('model'))
                        if response.get('model')!=MODEL:raise ValueError('Wrong model returned; stopped')
                        row['estimated_cost_usd']=str(usage_cost(response['usage']))
                    except BaseException:
                        row['interrupted']=True
                        raise
                    finally:
                        row['api_seconds']=perf_counter()-tick;write(OUT/'attempts.json',attempts)
                    return as_permutation_response(response)

                outcome=validated_order(messages,mapping,send)
                rank=[mapping[d] for d in outcome['ranking']]+base['ranking_ids'][20:] if outcome['valid'] else base['ranking_ids']
                if len(rank)!=100 or len(set(rank))!=100 or set(rank)!=set(base['ranking_ids']) or rank[20:]!=base['ranking_ids'][20:]:
                    raise ValueError('Invalid final candidate identity/tail')
                record=dict(query_id=qid,query=q['text'],origin='new_full50_session_'+sid,completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    ranking_ids=rank,minilm_ids=base['ranking_ids'],minilm_scores=base['ranking_scores'],
                    validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],
                    baseline_seconds=baseline_seconds,haiku_stage_seconds=perf_counter()-tick_stage,
                    request_seconds=perf_counter()-tick_total,token_count_seconds=sum(count_seconds))
                write(OUT/'queries'/(qid+'.json'),record);completed.add(qid);session['queries'].append(qid)
                write(OUT/'sessions'/(sid+'.json'),session)
                cost=pilot_cost+sum(Decimal(a['estimated_cost_usd']) for a in attempts)
                print(f'{len(completed)}/50 saved; query {qid}; total {record["request_seconds"]:.3f}s; retry {record["retried"]}; fallback {record["fallback"]}; total estimated cost ${cost}',flush=True)
            engine.close();engine=None
        #No API calls for this fresh all50 current-best timing/control check.
        refs=saved(BASE/'ettin68_full_v1/ettin68_fusion75/rankings.tsv')
        engine=Ettin68QualitySearch();tick=perf_counter()
        engine.search('scientific coronavirus treatment',100);engine.search('coronavirus origins and initial symptoms',100)
        session['ettin_preparation_seconds']=perf_counter()-tick
        for q in queries:
            qid=q['_id']
            if (OUT/'controls'/(qid+'.json')).exists():continue
            tick=perf_counter();raw=engine.search(q['text'],100);fused=apply_ettin_fusion(raw,75,100);seconds=perf_counter()-tick
            if fused['ranking_ids']!=[d for d,_ in refs[qid]]:raise ValueError('Ettin control order changed')
            if max(abs(s-t) for s,(_,t) in zip(fused['ranking_scores'],refs[qid]))>1e-12:raise ValueError('Ettin control scores changed')
            write(OUT/'controls'/(qid+'.json'),dict(query_id=qid,ranking_ids=fused['ranking_ids'],request_seconds=seconds,session=sid))
            session['controls'].append(qid);write(OUT/'sessions'/(sid+'.json'),session)
            if len(session['controls'])%5==0:print(f'Fresh Ettin/BM25 controls: {len(list((OUT/"controls").glob("*.json")))}/50',flush=True)
        check_preserved()
    except BaseException:
        reason='interrupted_requires_inspection';raise
    finally:
        if engine is not None:engine.close()
        session.update(ended_at_utc=datetime.now(timezone.utc).isoformat(),reason=reason)
        write(OUT/'sessions'/(sid+'.json'),session)
        write(OUT/'run_status.json',dict(status=reason,completed_queries=len(completed),target_queries=50,
            fresh_controls=len(list((OUT/'controls').glob('*.json'))),new_generation_attempts=len(attempts),
            pilot_queries_reused=5,streamlit_unchanged=True))
    print('Complete:50 saved queries and50 fresh controls; existing versions preserved.',flush=True)


if __name__=='__main__':main()
