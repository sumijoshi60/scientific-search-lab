"""Five-query direct replacement of hybrid's100-paper TinyBERT reranking stage."""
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
from hybrid_haiku_support import Budget,CAP,MAX_OUTPUT,usage_cost,schema,validated_order
from streamlit_database_index_engine import DatabaseIndexSearch
from run_minilm_haiku_pilot import saved
from run_gemma_top20_pilot import SYSTEM as ORIGINAL_SYSTEM

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'results/ndcg_improvement'
OUT=ROOT/'resource_pilots/hybrid_haiku100_pilot_v1'
IDS=['1','12','25','38','50']
SYSTEM=ORIGINAL_SYSTEM.replace('Rank all20 supplied identifiers','Rank all100 supplied identifiers')


def write(path,data):
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_preserved():
    for p,h in json.loads((OUT/'protected_before.json').read_text()).items():
        if not Path(p).is_file() or sha(Path(p))!=h:raise ValueError('Protected artifact changed: '+p)


def main():
    OUT.mkdir(exist_ok=False)
    for n in ['queries','payloads','responses','token_counts','fixtures']:(OUT/n).mkdir()
    write(OUT/'protocol.json',dict(model=MODEL,api_version=API_VERSION,query_ids=IDS,
        scope='Five fixed queries only; no full50 or app replacement',candidate_depth=100,
        pipeline='Existing PostgreSQL-built BM25+semantic RRF hybrid top100 -> Haiku ranks all100; no MiniLM/TinyBERT in Haiku path',
        comparisons='Fresh hybrid and hybrid+TinyBERT; same-five saved MiniLM+Haiku and Ettin/BM25+Nemotron',
        prompt=SYSTEM,thinking='disabled',temperature='omitted',max_output_tokens=MAX_OUTPUT,
        input_count_limit=80000,reserved_input_tokens=95000,max_calls=10,application_cap_usd=str(CAP),
        prices_per_million=dict(input='.10',output='.50'),price_source='https://platform.claude.com/docs/en/about-claude/pricing',
        policy='Every100 IDs exactly once, one corrective retry, then unchanged entire hybrid ranking; no network retries or model switch',
        fairness='Same100 full title/abstract records for Haiku; TinyBERT retains existing512-token pair truncation. Different candidate pool from multifield BM25/MiniLM route.',
        timing='Fresh actual complete requests; clear result caches before each measured route, retain warm models; include API token counting/retries, exclude preparation/browser',
        evaluation='Supplied qrels only in separate evaluator after inference; reused exploratory queries',created_at_utc=datetime.now(timezone.utc).isoformat()))
    files=list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+[ROOT/'app.py',ROOT/'README.md',ROOT.parent/'.gitignore']
    files+=list(BASE.rglob('rankings.tsv'))
    for folder in [ROOT/'results/semantic_hybrid',ROOT/'results/tinybert_rerank',BASE/'minilm_haiku_full_v1',BASE/'nemotron_single_full_v1',ROOT/'resource_pilots/minilm_haiku_pilot_v1',ROOT/'resource_pilots/minilm_sonnet_pilot_v1']:
        files += [p for p in folder.rglob('*') if p.is_file()]
    write(OUT/'protected_before.json',{str(p):sha(p) for p in files})
    key=load_key();write(OUT/'model_access.json',check_key(key));opener=urllib.request.build_opener(NoRedirect)
    headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Content-Type':'application/json'}
    budget=Budget();attempts=[];write(OUT/'attempts.json',attempts)
    queries={q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
    hybrid_ref=saved(ROOT/'results/semantic_hybrid/hybrid/rankings.tsv')
    tiny_ref=saved(ROOT/'results/tinybert_rerank/reranked/rankings.tsv')
    engine=DatabaseIndexSearch();rows={};reason='complete'
    try:
        preparation=engine.prepare('tinybert')
        for q in IDS:
            engine._clear_practice_results();tick=perf_counter();tiny=engine.normal_search('tinybert',queries[q],100);tiny_seconds=perf_counter()-tick
            tiny_ids=[d['document_id'] for d in tiny['results']]
            if tiny_ids!=[d for d,_ in tiny_ref[q]]:raise ValueError('TinyBERT control order changed')
            if max(abs(d['score']-score) for d,(_,score) in zip(tiny['results'],tiny_ref[q]))>1e-5:raise ValueError('TinyBERT control scores changed')
            engine._clear_practice_results();total_start=perf_counter();base=engine.normal_search('hybrid',queries[q],100);hybrid_seconds=perf_counter()-total_start
            ids=[d['document_id'] for d in base['results']]
            if ids!=[d for d,_ in hybrid_ref[q]]:raise ValueError('Hybrid control order changed before paid call')
            if max(abs(d['score']-score) for d,(_,score) in zip(base['results'],hybrid_ref[q]))>1e-12:raise ValueError('Hybrid scores changed')
            if len(ids)!=100 or set(ids)!=set(tiny_ids):raise ValueError('Different candidate sets')
            labels=[f'D{i:03}' for i in range(1,101)];random.Random(20261126+int(q)).shuffle(labels)
            mapping=dict(zip(labels,ids));write(OUT/'fixtures'/(q+'.json'),dict(query=queries[q],papers=base['results'],mapping=mapping))
            user=json.dumps(dict(query=queries[q],papers=[dict(id=l,title=p['title'],abstract=p['text']) for l,p in zip(labels,base['results'])]),ensure_ascii=False)
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)];count_seconds=[];stage_start=perf_counter()

            def request_json(path,body):
                req=urllib.request.Request('https://api.anthropic.com'+path,data=json.dumps(body,ensure_ascii=False).encode(),headers=headers,method='POST')
                try:
                    with opener.open(req,timeout=60) as r:response=json.load(r)
                except urllib.error.HTTPError as error:raise RuntimeError(f'Claude HTTP{error.code}; stopped, no repeat') from None
                except (urllib.error.URLError,TimeoutError,OSError):raise RuntimeError('Transport failed; inspect ledger before repeat') from None
                return json.loads(json.dumps(response).replace(key,'[REDACTED]'))

            def send(messages,attempt):
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=MAX_OUTPUT,
                    thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                tag=q+'_'+str(attempt);write(OUT/'payloads'/(tag+'.json'),body)
                tick=perf_counter();count=request_json('/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                count_seconds.append(perf_counter()-tick);write(OUT/'token_counts'/(tag+'.json'),count)
                amount=budget.authorize(count['input_tokens'])
                row=dict(query_id=q,attempt=attempt,call_number=len(attempts)+1,status='authorized',counted_input_tokens=count['input_tokens'],
                    maximum_reserved_usd=amount,cumulative_reserved_usd=str(budget.reserved),request_sha256=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest())
                attempts.append(row);write(OUT/'attempts.json',attempts);tick=perf_counter()
                try:
                    response=request_json('/v1/messages',body);write(OUT/'responses'/(tag+'.json'),response)
                    row.update(status='response',usage=response.get('usage'),model_returned=response.get('model'))
                    if response.get('model')!=MODEL:raise ValueError('Wrong model returned')
                    row['estimated_cost_usd']=str(usage_cost(response['usage']))
                except BaseException:row['interrupted']=True;raise
                finally:row['api_seconds']=perf_counter()-tick;write(OUT/'attempts.json',attempts)
                return response

            outcome=validated_order(messages,mapping,send)
            final=[mapping[d] for d in outcome['ranking']] if outcome['valid'] else ids
            if len(final)!=100 or len(set(final))!=100 or set(final)!=set(ids):raise ValueError('Invalid100-paper permutation')
            record=dict(query_id=q,query=queries[q],hybrid_ids=ids,tinybert_ids=tiny_ids,ranking_ids=final,
                validation=outcome['attempts'],retried=outcome['retried'],fallback=not outcome['valid'],
                hybrid_seconds=hybrid_seconds,tinybert_seconds=tiny_seconds,llm_stage_seconds=perf_counter()-stage_start,
                request_seconds=perf_counter()-total_start,token_count_seconds=sum(count_seconds))
            rows[q]=record;write(OUT/'queries'/(q+'.json'),record)
            print(f'{len(rows)}/5 saved; query {q}; full {record["request_seconds"]:.3f}s; retry {record["retried"]}; fallback {record["fallback"]}',flush=True)
        check_preserved();write(OUT/'measurements.json',dict(queries=rows,preparation=preparation,
            generation_calls=len(attempts),estimated_total_cost_usd=str(sum((usage_cost(a['usage']) for a in attempts),Decimal(0))),reserved_usd=str(budget.reserved),cap_usd=str(CAP)))
    except BaseException:reason='interrupted_requires_inspection';raise
    finally:
        engine.close();write(OUT/'run_status.json',dict(status=reason,completed_queries=len(rows),generation_calls=len(attempts),full50_not_run=True,streamlit_unchanged=True))


if __name__=='__main__':main()
