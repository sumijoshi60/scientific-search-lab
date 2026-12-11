"""Five fixed MiniLM->Sonnet queries, preserving the Haiku experiment and apps."""
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from claude_credentials import load_key,API_VERSION,NoRedirect
from sonnet_pilot_support import Budget,usage_cost,MAX_OUTPUT,CAP
from haiku_pilot_support import schema,as_permutation_response
from llm_consensus import validated_order
from quality_experiment_search import QualitySearch,ROOT
from ettin68_quality_search import Ettin68QualitySearch
from ettin_rank_fusion import apply_ettin_fusion
from run_gemma_top20_pilot import SYSTEM
from run_minilm_haiku_pilot import saved

OUT=ROOT/'resource_pilots/minilm_sonnet_pilot_v1'
HAIKU=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
BASE=ROOT/'results/ndcg_improvement'
IDS=['1','12','25','38','50']
MODEL='claude-sonnet-5-5'


def write(path,data):
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preserved():
    for p,h in json.loads((OUT/'protected_before.json').read_text()).items():
        if not Path(p).is_file() or sha(Path(p))!=h:raise ValueError('Protected artifact changed: '+p)


def main():
    if (OUT/'attempts.json').exists():raise FileExistsError('Pilot already attempted; inspect ledger before any repeat')
    meta=json.loads((OUT/'model_metadata.json').read_text())
    if meta['id']!=MODEL or not meta['capabilities']['thinking']['types']['between_tools']['supported']:
        raise ValueError('Sonnet access/settings not confirmed')
    if not meta['capabilities']['structured_outputs']['supported']:raise ValueError('Schema unavailable')
    for n in ['queries','fixtures','payloads','responses','token_counts','controls']:(OUT/n).mkdir(exist_ok=False)
    protocol=dict(model=MODEL,api_version=API_VERSION,query_ids=IDS,scope='Five-query pilot only; no full50 or app promotion',
        pipeline='PostgreSQL-built multifield BM25100 -> existing MiniLM100 -> Sonnet reorders20; retain tail80',
        prompt='Exact original Haiku system/user messages, paper text, order, IDs and JSON schema',
        thinking='between_tools: documented Sonnet5.5 equivalent of no up-front thinking; no tools used',
        effort='Default high; no up-front thinking; no effort sweep',temperature='Omitted; unsupported by this model',
        validation='Every20-ID exactly once, one corrective retry, whole MiniLM fallback on two invalid outputs',
        max_generation_calls=10,max_spend_usd=str(CAP),counted_input_limit=20000,reserved_input_tokens=25000,
        max_output_tokens=MAX_OUTPUT,input_per_million_usd='2',output_per_million_usd='10',
        pricing_source='https://platform.claude.com/docs/en/about-claude/pricing',
        setting_source='https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5',
        cost='Conservative unreleased reservations before each generation; no credit purchase or model switch',
        latency='Live complete MiniLM/Sonnet and fresh Ettin/BM25; same5 Haiku/Nemotron timings historical. Include token counter/retry, exclude warmup/browser.',
        evaluation='Supplied qrels read by separate evaluator only after inference; same five reused exploratory queries',
        started_at_utc=datetime.now(timezone.utc).isoformat())
    write(OUT/'protocol.json',protocol)
    files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))
    files+=list((ROOT.parent/'Country Search').rglob('*.py'))
    files+=[ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore',ROOT/'data/raw/queries.jsonl',ROOT/'data/raw/qrels/test.tsv']
    files+=list(BASE.rglob('rankings.tsv'))
    for folder in [HAIKU,BASE/'minilm_haiku_full_v1',BASE/'nemotron_single_full_v1']:
        files += [p for p in folder.rglob('*') if p.is_file()]
    write(OUT/'protected_before.json',{str(p):sha(p) for p in files})
    key=load_key();opener=urllib.request.build_opener(NoRedirect)
    headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
    budget=Budget();attempts=[];write(OUT/'attempts.json',attempts)
    queries={q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
    refs=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv');engine=QualitySearch();rows={};reason='complete'
    try:
        tick=perf_counter();engine.search('scientific coronavirus treatment','minilm',100)
        engine.search('coronavirus origins and initial symptoms','minilm',100);preparation=perf_counter()-tick
        for q in IDS:
            total_start=perf_counter();base=engine.search(queries[q],'minilm',100);base_seconds=perf_counter()-total_start
            if base['ranking_ids']!=[d for d,_ in refs[q]] or max(abs(s-t) for s,(_,t) in zip(base['ranking_scores'],refs[q]))>1e-5:
                raise ValueError('MiniLM control changed; stop before paid request')
            labels=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+int(q)).shuffle(labels)
            mapping=dict(zip(labels,base['ranking_ids'][:20]))
            write(OUT/'fixtures'/(q+'.json'),dict(query=queries[q],papers=base['results'],mapping=mapping))
            user=json.dumps(dict(query=queries[q],papers=[dict(id=l,title=p['title'],abstract=p['text'])
                for l,p in zip(labels,base['results'][:20])]),ensure_ascii=False)
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)]
            old_body=json.loads((HAIKU/'payloads'/(q+'_1.json')).read_text())
            if messages!=[dict(role='system',content=old_body['system'])]+old_body['messages']:
                raise ValueError('Paper text/order or prompt differs from Haiku; stop before paid request')
            counters=[];stage_start=perf_counter()

            def request_json(path,body):
                req=urllib.request.Request('https://api.anthropic.com'+path,data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                try:
                    with opener.open(req,timeout=60) as r:data=json.load(r)
                except urllib.error.HTTPError as error:
                    raise RuntimeError(f'Sonnet HTTP{error.code}; stopped, no automatic transport retry') from None
                except (urllib.error.URLError,TimeoutError,OSError):
                    raise RuntimeError('Sonnet network failure; inspect ledger before any repeat') from None
                return json.loads(json.dumps(data).replace(key,'[REDACTED]'))

            def send(messages,attempt):
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=MAX_OUTPUT,
                    thinking={'type':'between_tools'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                if body['output_config']!=old_body['output_config'] or body['max_tokens']!=old_body['max_tokens']:
                    raise ValueError('Output contract differs from Haiku')
                tag=q+'_'+str(attempt);write(OUT/'payloads'/(tag+'.json'),body)
                tick=perf_counter();count=request_json('/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                counters.append(perf_counter()-tick);write(OUT/'token_counts'/(tag+'.json'),count)
                amount=budget.authorize(count['input_tokens'])
                row=dict(query_id=q,attempt=attempt,call_number=len(attempts)+1,status='authorized',
                    counted_input_tokens=count['input_tokens'],maximum_reserved_usd=amount,cumulative_reserved_usd=str(budget.reserved),
                    request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
                attempts.append(row);write(OUT/'attempts.json',attempts);tick=perf_counter()
                try:
                    response=request_json('/v1/messages',body);write(OUT/'responses'/(tag+'.json'),response)
                    row.update(status='response',usage=response.get('usage'),model_returned=response.get('model'))
                    if response.get('model')!=MODEL:raise ValueError('Wrong model returned')
                    row['estimated_cost_usd']=str(usage_cost(response['usage']))
                except BaseException:
                    row['interrupted']=True;raise
                finally:
                    row['api_seconds']=perf_counter()-tick;write(OUT/'attempts.json',attempts)
                return as_permutation_response(response)

            outcome=validated_order(messages,mapping,send)
            final=[mapping[d] for d in outcome['ranking']]+base['ranking_ids'][20:] if outcome['valid'] else base['ranking_ids']
            record=dict(query_id=q,query=queries[q],ranking_ids=final,minilm_ids=base['ranking_ids'],minilm_scores=base['ranking_scores'],
                validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],baseline_seconds=base_seconds,
                llm_stage_seconds=perf_counter()-stage_start,request_seconds=perf_counter()-total_start,token_count_seconds=sum(counters),
                initial_inputs_identical_to_haiku=True)
            rows[q]=record;write(OUT/'queries'/(q+'.json'),record)
            print(f'{len(rows)}/5 saved; query {q}; total {record["request_seconds"]:.3f}s; retry {record["retried"]}; fallback {record["fallback"]}',flush=True)
        engine.close();engine=None
        engine=Ettin68QualitySearch();tick=perf_counter()
        engine.search('scientific coronavirus treatment',100);engine.search('coronavirus origins and initial symptoms',100)
        control_preparation=perf_counter()-tick;reference=saved(BASE/'ettin68_full_v1/ettin68_fusion75/rankings.tsv')
        for q in IDS:
            tick=perf_counter();raw=engine.search(queries[q],100);fused=apply_ettin_fusion(raw,75,100);seconds=perf_counter()-tick
            if fused['ranking_ids']!=[d for d,_ in reference[q]]:raise ValueError('Current best control changed')
            if max(abs(s-t) for s,(_,t) in zip(fused['ranking_scores'],reference[q]))>1e-12:raise ValueError('Current best scores changed')
            write(OUT/'controls'/(q+'.json'),dict(ranking_ids=fused['ranking_ids'],request_seconds=seconds))
        check_preserved()
        write(OUT/'measurements.json',dict(queries=rows,preparation_seconds=preparation,control_preparation_seconds=control_preparation,
            generation_calls=len(attempts),estimated_total_cost_usd=str(sum((usage_cost(a['usage']) for a in attempts),start=Decimal(0))),
            total_reserved_usd=str(budget.reserved),cap_usd=str(CAP)))
    except BaseException:
        reason='interrupted_requires_inspection';raise
    finally:
        if engine is not None:engine.close()
        write(OUT/'run_status.json',dict(status=reason,completed_queries=len(rows),generation_calls=len(attempts),
            full50_not_run=True,streamlit_unchanged=True))


if __name__=='__main__':main()
