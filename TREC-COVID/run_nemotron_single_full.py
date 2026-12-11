"""Resumable free-only full50 study with paired live baseline/request timing."""
import argparse
import csv
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from ettin68_quality_search import Ettin68QualitySearch
from ettin_rank_fusion import apply_ettin_fusion
from llm_consensus import response_format,validated_order,validate
from openrouter_credentials import load_key,check_key,NoRedirect
from run_gemma_top20_pilot import SYSTEM

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/ndcg_improvement/nemotron_single_full_v1'
REFERENCE = ROOT/'results/ndcg_improvement/ettin68_full_v1/ettin68_fusion75/rankings.tsv'
MODEL = 'nvidia/nemotron-3.5-super-vl:free'


def write(path,value):
    #Atomic checkpoints: a stopped process cannot leave half a JSON document.
    temp = path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    result = {}
    for row in csv.DictReader(REFERENCE.open(),delimiter='\t'):
        result.setdefault(row['query_id'],[]).append((row['document_id'],float(row['score'])))
    return result


def check_preserved():
    manifest = json.loads((OUT/'protected_before.json').read_text())
    changed = [f for f,h in manifest.items() if not Path(f).is_file() or sha(Path(f))!=h]
    if changed:raise ValueError('Protected files changed: '+repr(changed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    queries = sorted([json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=[str(i) for i in range(1,51)]:raise ValueError('Need all50 original queries')
    if not args.resume:
        OUT.mkdir(exist_ok=False)
        for name in ['queries','payloads','responses','sessions']:(OUT/name).mkdir()
        protocol = dict(query_ids=[q['_id'] for q in queries],model=MODEL,temperature=0,seed=20261126,
            max_tokens=1024,reasoning=False,timeout_seconds=60,top_n=20,
            input_order='Current best75%68M/25%BM25 top20; same seeded temporaryID scheme as pilot',
            format='Strict JSON schema and application permutation checks',
            retry='At most one corrective retry for invalid output; no query-specific prompt or output repair',
            fallback='After two completed invalid outputs use original current-best ranking for whole query',
            quota='Free only; reserve two requests before starting each query. Save and stop when insufficient. No paid or other-model fallback.',
            transport='Stop on network/quota/configuration errors; unrun/interrupted queries stay incomplete, not ranking fallbacks',
            latency='Each query measured from live best retrieval/PG/Ettin/fusion through API/validation/retry/fallback. Paired baseline elapsed through same request. Exclude warmup, administrative quota checks and browser. Different free-quota sessions recorded separately.',
            max_total_http_attempts=100,system_prompt=SYSTEM,authorization='Full50 study, stay free and resume later as needed; no live app changes',
            created_at_utc=datetime.now(timezone.utc).isoformat())
        write(OUT/'protocol.json',protocol)
        files = list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+list((ROOT.parent/'Country Search').rglob('*.py'))
        files += [ROOT/'README.md',ROOT.parent/'.gitignore',ROOT/'data/raw/queries.jsonl',REFERENCE]
        for folder in [ROOT/'resource_pilots/llm_consensus_top20_v1',ROOT/'resource_pilots/llm_nemotron_top20_v1']:
            files += [p for p in folder.rglob('*') if p.is_file()]
        write(OUT/'protected_before.json',{str(p):sha(p) for p in files})
        write(OUT/'attempts.json',[])
    else:
        if not (OUT/'protocol.json').exists():raise ValueError('No experiment to resume')
    protocol = json.loads((OUT/'protocol.json').read_text())
    if protocol['model']!=MODEL or protocol['query_ids']!=[q['_id'] for q in queries]:raise ValueError('Protocol changed')
    check_preserved()
    attempts = json.loads((OUT/'attempts.json').read_text())
    completed = {p.stem for p in (OUT/'queries').glob('*.json')}
    if len(completed)==50:
        print('All50 already complete; no new calls',flush=True);return
    #Interrupted HTTP requests must be inspected rather than blindly duplicated.
    if any(a['query_id'] not in completed for a in attempts):
        raise ValueError('Interrupted query found; inspect attempt ledger before any resume')
    key = load_key();opener = urllib.request.build_opener(NoRedirect)
    with opener.open('https://openrouter.ai/api/v1/models',timeout=30) as r:
        metadata = next(m for m in json.load(r)['data'] if m['id']==MODEL)
    if any(Decimal(str(metadata['pricing'][p]))!=0 for p in ['prompt','completion']):raise ValueError('Exact model no longer free')
    if 'structured_outputs' not in metadata.get('supported_parameters',[]):raise ValueError('Schema support unavailable')
    quota = check_key(key)
    remaining = (quota.get('free_model_daily_requests') or {}).get('remaining')
    if not isinstance(remaining,int):raise ValueError('Could not verify free quota')
    sid = f'{len(list((OUT/"sessions").glob("*.json")))+1:03}'
    session = dict(id=sid,started_at_utc=datetime.now(timezone.utc).isoformat(),quota_before=quota,
                   model_metadata=metadata,completed_before=len(completed),calls=0,query_ids=[])
    write(OUT/'sessions'/(sid+'.json'),session)
    references = reference()
    engine = None
    reason = 'complete'
    try:
        for q in queries:
            qid = q['_id']
            if qid in completed:continue
            if remaining-session['calls']<2:
                reason = 'waiting_for_free_quota';break
            if len(attempts)>=100:raise RuntimeError('Total request cap reached')
            #Administrative quota check is outside normal request timing.
            quota_now = check_key(key)
            if (quota_now.get('free_model_daily_requests') or {}).get('remaining',0)<2:
                reason = 'waiting_for_free_quota';break
            if engine is None:
                engine = Ettin68QualitySearch()
                tick = perf_counter()
                engine.search('scientific coronavirus treatment',100)
                engine.search('coronavirus origins and initial symptoms',100)
                session['preparation_seconds'] = perf_counter()-tick
            tick_total = perf_counter()
            base = engine.search(q['text'],100)
            best = apply_ettin_fusion(base,75,100)
            baseline_seconds = perf_counter()-tick_total
            wanted = references[qid]
            if best['ranking_ids']!=[d for d,_ in wanted] or max(abs(a-b) for a,(_,b) in zip(best['ranking_scores'],wanted))>1e-12:
                raise ValueError('Current best no longer matches saved control')
            labels = [f'D{i:03}' for i in range(1,21)]
            random.Random(20261126+int(qid)).shuffle(labels)
            mapping = dict(zip(labels,best['ranking_ids'][:20]))
            papers = [dict(id=label,title=doc['title'],abstract=doc['text']) for label,doc in zip(labels,best['results'][:20])]
            messages = [dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(dict(query=q['text'],papers=papers),ensure_ascii=False))]
            tick_stage = perf_counter()

            def send(messages,attempt):
                if session['calls']>=remaining or len(attempts)>=100:raise RuntimeError('Free request budget exhausted')
                body = dict(model=MODEL,temperature=0,seed=20261126,max_tokens=1024,reasoning={'enabled':False},
                    response_format=response_format(mapping),provider={'allow_fallbacks':False,'require_parameters':True,
                        'max_price':{'prompt':0,'completion':0}},messages=messages)
                raw = json.dumps(body,ensure_ascii=False).encode()
                tag = qid+'_'+str(attempt)
                if (OUT/'responses'/(tag+'.json')).exists():raise ValueError('Would overwrite an earlier response')
                write(OUT/'payloads'/(tag+'.json'),body)
                row = dict(query_id=qid,session=sid,attempt=attempt,call_number=len(attempts)+1,
                    status='started',request_sha256=hashlib.sha256(raw).hexdigest(),payload_bytes=len(raw))
                attempts.append(row);session['calls']+=1
                write(OUT/'attempts.json',attempts);write(OUT/'sessions'/(sid+'.json'),session)
                request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',data=raw,
                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
                tick = perf_counter()
                try:
                    with opener.open(request,timeout=60) as r:response = json.load(r)
                    response = json.loads(json.dumps(response).replace(key,'[REDACTED]'))
                    write(OUT/'responses'/(tag+'.json'),response)
                    row.update(status='response',usage=response.get('usage'),provider=response.get('provider'),model_returned=response.get('model'))
                except urllib.error.HTTPError as error:
                    row.update(status='http_error',http_status=error.code)
                    raise RuntimeError(f'HTTP{error.code}; saved incomplete query for inspection') from None
                except (urllib.error.URLError,TimeoutError,OSError):
                    row['status']='network_error';raise RuntimeError('Network failure; query remains incomplete') from None
                finally:
                    row['api_seconds']=perf_counter()-tick;write(OUT/'attempts.json',attempts)
                cost = (response.get('usage') or {}).get('cost')
                if cost is None or Decimal(str(cost))!=0:raise RuntimeError('Missing/nonzero reported cost; stopped')
                if response.get('model')!=MODEL:raise RuntimeError('Returned model differs from fixed model')
                try:validate(response,mapping);row['permutation_valid']=True
                except ValueError:row['permutation_valid']=False
                write(OUT/'attempts.json',attempts)
                return response

            result = validated_order(messages,mapping,send)
            final = [mapping[d] for d in result['ranking']]+best['ranking_ids'][20:] if result['valid'] else best['ranking_ids']
            stage_seconds = perf_counter()-tick_stage
            total_seconds = perf_counter()-tick_total
            if len(final)!=100 or len(set(final))!=100 or set(final)!=set(best['ranking_ids']) or final[20:]!=best['ranking_ids'][20:]:
                raise ValueError('Invalid final membership/tail')
            record = dict(query_id=qid,session=sid,completed_at_utc=datetime.now(timezone.utc).isoformat(),
                query=q['text'],baseline_ids=best['ranking_ids'],baseline_scores=best['ranking_scores'],ranking_ids=final,
                fallback=not result['valid'],validation_attempts=result['attempts'],retried=result['retried'],
                baseline_request_seconds=baseline_seconds,llm_stage_seconds=stage_seconds,complete_request_seconds=total_seconds,
                retrieval_and_lookup_seconds=base['retrieval_and_lookup_seconds'],ettin_seconds=base['reranking_seconds'])
            write(OUT/'queries'/(qid+'.json'),record)
            completed.add(qid);session['query_ids'].append(qid)
            write(OUT/'sessions'/(sid+'.json'),session)
            print(qid,'/50 saved','fallback',record['fallback'],'retry',record['retried'],
                  'base',round(baseline_seconds,2),'total',round(total_seconds,2),'seconds',flush=True)
    except BaseException:
        reason = 'interrupted_requires_inspection'
        raise
    finally:
        if engine is not None:engine.close()
        session.update(ended_at_utc=datetime.now(timezone.utc).isoformat(),reason=reason,completed_after=len(completed))
        write(OUT/'sessions'/(sid+'.json'),session)
        write(OUT/'run_status.json',dict(status=reason,completed_queries=len(completed),target_queries=50,
            missing_query_ids=[q['_id'] for q in queries if q['_id'] not in completed],http_attempts=len(attempts),
            resume_command='SciFact/.venv/bin/python TREC-COVID/run_nemotron_single_full.py --resume'))
    check_preserved()
    print(reason,len(completed),'/50 complete; saved; no paid calls',flush=True)


if __name__=='__main__':main()
