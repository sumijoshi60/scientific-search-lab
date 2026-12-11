"""Separate free-only five-query reliability pilot; no labels or live changes."""
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import urllib.error
import urllib.request

from llm_consensus import response_format,validated_order,fuse_pair
from openrouter_credentials import load_key,check_key,NoRedirect
from run_gemma_top20_pilot import SYSTEM,write

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT/'resource_pilots/llm_nemotron_top20_v1'
OUT = ROOT/'resource_pilots/llm_consensus_top20_v1'
MODEL = 'nvidia/nemotron-3.5-super-vl:free'


def main():
    OUT.mkdir(exist_ok=False)
    for name in ['payloads','responses']:
        (OUT/name).mkdir()
    inputs = json.loads((PRIOR/'inputs.json').read_text())
    if list(inputs)!=['1','12','25','38','50']:
        raise ValueError('Wrong pilot queries')
    write(OUT/'inputs.json',inputs)
    protocol = dict(model=MODEL,query_ids=list(inputs),main_pair=['primary','reversed'],
        diagnostic_pair=['shuffled','shuffled_reversed'],shuffle_seed=20261127,
        retry='One corrective retry per invalid output; no automatic repair or extra attempts',
        fallback='If either order still invalid, keep original best100 for that query',
        fusion='Equal0.5/0.5 RRF,k60 of two valid top20 lists; exact score ties use original best rank thenID; retain tail21–100',
        schema='Strict JSON schema: object/array,20 items, known-ID enum; uniqueness enforced in app',
        max_http_calls=40,initial_calls=20,temperature=0,seed=20261126,max_tokens=1024,
        extended_reasoning=False,timeout_seconds=60,
        costs='Explicit free model, reverifiedzero price, provider max_price0, no model/provider fallback',
        scope='Five preselected reused queries; main pair designated before labels. Diagnostic pair never chosen for higher evaluation score.',
        latency='Separate real elapsed time for each two-order request group, including retry/validation/fusion/persistence. Cached candidates; not complete search latency.',
        created_at_utc=datetime.now(timezone.utc).isoformat())
    write(OUT/'protocol.json',protocol)
    key = load_key()
    opener = urllib.request.build_opener(NoRedirect)
    with opener.open('https://openrouter.ai/api/v1/models',timeout=30) as response:
        metadata = next(m for m in json.load(response)['data'] if m['id']==MODEL)
    if any(Decimal(str(metadata['pricing'][p]))!=0 for p in ['prompt','completion']):
        raise ValueError('Selected model no longer zero-priced')
    if 'structured_outputs' not in metadata.get('supported_parameters',[]):
        raise ValueError('Selected endpoint no longer advertises structured outputs')
    write(OUT/'model_metadata.json',metadata)
    quota = check_key(key)
    write(OUT/'quota_before.json',quota)
    if (quota.get('free_model_daily_requests') or {}).get('remaining',0)<40:
        raise ValueError('Need free quota for declared worst-case40 calls before starting')
    protected_files = list(ROOT.glob('*.py'))+list((ROOT.parent/'SciFact').glob('*.py'))+[
        ROOT/'README.md',ROOT.parent/'.gitignore']
    protected_files += [p for p in PRIOR.rglob('*') if p.is_file()]
    write(OUT/'protected_before.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_files})
    attempts,order_results,pair_results = [],{},{}
    for pair,names in [('main',['primary','reversed']),('diagnostic',['shuffled','shuffled_reversed'])]:
        pair_results[pair] = {}
        for q,fixture in inputs.items():
            tick_pair = perf_counter()
            shuffled = list(fixture['papers'])
            random.Random(20261127+int(q)).shuffle(shuffled)
            orders = dict(primary=fixture['papers'],reversed=fixture['papers'][::-1],
                          shuffled=shuffled,shuffled_reversed=shuffled[::-1])
            outcomes = []
            for name in names:
                tick_order = perf_counter()
                messages = [dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(
                    dict(query=fixture['query'],papers=orders[name]),ensure_ascii=False))]

                def send(messages,attempt):
                    if len(attempts)>=protocol['max_http_calls']:
                        raise RuntimeError('Hard request cap reached')
                    body = dict(model=MODEL,temperature=0,seed=20261126,max_tokens=1024,
                        reasoning={'enabled':False},response_format=response_format(fixture['mapping']),
                        provider={'allow_fallbacks':False,'require_parameters':True,
                                  'max_price':{'prompt':0,'completion':0}},messages=messages)
                    raw = json.dumps(body,ensure_ascii=False).encode()
                    identifier = f'{q}_{name}_{attempt}'
                    write(OUT/'payloads'/(identifier+'.json'),body)
                    row = dict(query_id=q,order=name,attempt=attempt,call_number=len(attempts)+1,
                        request_sha256=hashlib.sha256(raw).hexdigest(),payload_bytes=len(raw),status='started')
                    attempts.append(row)
                    write(OUT/'attempts.json',attempts)
                    request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
                        data=raw,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
                    tick = perf_counter()
                    try:
                        with opener.open(request,timeout=60) as response:
                            result = json.load(response)
                        result = json.loads(json.dumps(result).replace(key,'[REDACTED]'))
                        write(OUT/'responses'/(identifier+'.json'),result)
                        row.update(status='response',usage=result.get('usage'),model_returned=result.get('model'),
                                   provider=result.get('provider'))
                    except urllib.error.HTTPError as error:
                        row.update(status='http_error',http_status=error.code)
                        raise RuntimeError(f'HTTP{error.code}; stopped, no paid/model fallback') from None
                    except (urllib.error.URLError,TimeoutError,OSError):
                        row.update(status='network_error')
                        raise RuntimeError('Network failure; stopped rather than hide missing cases') from None
                    finally:
                        row['api_seconds'] = perf_counter()-tick
                        write(OUT/'attempts.json',attempts)
                    cost = (result.get('usage') or {}).get('cost')
                    if cost is None or Decimal(str(cost))!=0:
                        raise RuntimeError('Missing or nonzero reported cost; stopped')
                    if result.get('model')!=MODEL:
                        raise RuntimeError('Returned model differs from the fixed experiment')
                    return result

                outcome = validated_order(messages,fixture['mapping'],send)
                outcome['seconds'] = perf_counter()-tick_order
                if outcome['valid']:
                    outcome['temporary_ids'] = outcome['ranking']
                    outcome['ranking'] = [fixture['mapping'][d] for d in outcome['ranking']]
                outcomes.append(outcome)
                order_results.setdefault(name,{})[q] = outcome
                write(OUT/'order_results.json',order_results)
                print(q,name,'valid' if outcome['valid'] else 'failed',
                    'retry',outcome['retried'],round(outcome['seconds'],2),'seconds',flush=True)
            result = fuse_pair(*outcomes,fixture['original_ranking'])
            result['seconds'] = perf_counter()-tick_pair
            result['order_names'] = names
            pair_results[pair][q] = result
            write(OUT/'pair_results.json',pair_results)
    write(OUT/'quota_after.json',check_key(key))
    write(OUT/'run_status.json',dict(status='complete',queries=5,pairs=2,calls=len(attempts),
        retries=sum(r['attempt']==2 for r in attempts),
        fallbacks={name:sum(r['fallback'] for r in rows.values()) for name,rows in pair_results.items()}))


if __name__=='__main__':
    main()
