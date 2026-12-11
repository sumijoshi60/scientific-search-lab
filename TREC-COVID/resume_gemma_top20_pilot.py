"""Bounded continuation after the initial429; same prompts/model/free-only policy."""
from decimal import Decimal
import json
import hashlib
import time
import urllib.error
import urllib.request
from time import perf_counter

from openrouter_credentials import load_key,check_key,NoRedirect
from run_gemma_top20_pilot import OUT,MODEL,QUERY_IDS,SYSTEM,write,validate_order


def main():
    attempts = json.loads((OUT/'attempts.json').read_text())
    if len(attempts)!=1 or attempts[0].get('http_status')!=429:
        raise ValueError('Only continue the preserved initial429 run once')
    write(OUT/'initial_attempts.json',attempts)
    write(OUT/'retry_policy.json',dict(reason='Initial429 may be transient; do not switch models or pay',
        original_initial_requests=10,max_total_http_attempts=12,max_rate_limit_rejections=3,
        backoff_seconds=30,paid_fallback=False))
    key = load_key()
    opener = urllib.request.build_opener(NoRedirect)
    with opener.open('https://openrouter.ai/api/v1/models',timeout=30) as r:
        model = next(m for m in json.load(r)['data'] if m['id']==MODEL)
    if any(Decimal(str(model['pricing'][p]))!=0 for p in ['prompt','completion']):
        raise ValueError('Selected exact model no longer free')
    inputs = json.loads((OUT/'inputs.json').read_text())
    rejections = 1
    for order in ['primary','reversed']:
        for q in QUERY_IDS:
            f = inputs[q]
            papers = f['papers'] if order=='primary' else f['papers'][::-1]
            body = dict(model=MODEL,temperature=0,seed=20261126,max_tokens=1024,
                reasoning={'enabled':False},response_format={'type':'json_object'},
                provider={'allow_fallbacks':False,'require_parameters':True,
                          'max_price':{'prompt':0,'completion':0}},
                messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(
                    dict(query=f['query'],papers=papers),ensure_ascii=False))])
            raw = json.dumps(body,ensure_ascii=False).encode()
            write(OUT/'payloads'/f'{q}_{order}.json',body)
            while True:
                if len(attempts)>=12:
                    raise ValueError('Request cap reached; no more calls')
                row = dict(query_id=q,order=order,attempt=len(attempts)+1,
                    prompt_sha256=hashlib.sha256(raw).hexdigest(),payload_bytes=len(raw))
                attempts.append(row)
                write(OUT/'attempts.json',attempts)
                request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
                    data=raw,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
                tick = perf_counter()
                try:
                    with opener.open(request,timeout=90) as r:
                        result = json.load(r)
                    result = json.loads(json.dumps(result).replace(key,'[REDACTED]'))
                    write(OUT/'responses'/f'{q}_{order}.json',result)
                    ids = validate_order(result,f['mapping'])
                    cost = result.get('usage',{}).get('cost')
                    if cost is not None and Decimal(str(cost))!=0:
                        raise ValueError('Nonzero reported cost; stopped')
                    row.update(status='valid',ranking=[f['mapping'][d] for d in ids]+f['original_ranking'][20:],
                        model_returned=result.get('model'),provider=result.get('provider'),usage=result.get('usage'))
                except urllib.error.HTTPError as error:
                    row.update(status='http_error',http_status=error.code)
                    try:
                        data = json.loads(error.read().decode().replace(key,'[REDACTED]'))
                        e = data.get('error',{})
                        row['error_message'] = str(e.get('message',''))[:1500]
                        row['error_metadata'] = e.get('metadata')
                    except (ValueError,UnicodeError,AttributeError):pass
                except (urllib.error.URLError,TimeoutError,OSError):
                    row.update(status='network_error')
                except (ValueError,KeyError,TypeError,IndexError):
                    row.update(status='invalid_response')
                row['api_stage_seconds'] = perf_counter()-tick
                write(OUT/'attempts.json',attempts)
                print(q,order,row['status'],row.get('http_status',''),round(row['api_stage_seconds'],2),'seconds',flush=True)
                if row.get('http_status')==429:
                    rejections += 1
                    if rejections<3:
                        print('One bounded30-second backoff before final429 retry',flush=True)
                        time.sleep(30)
                        continue
                if row['status']!='valid':
                    write(OUT/'run_status.json',dict(status='stopped_for_inspection',attempts=len(attempts),
                        valid=sum(a['status']=='valid' for a in attempts),reason=row['status'],http_status=row.get('http_status')))
                    write(OUT/'quota_after.json',check_key(key))
                    return
                break
    write(OUT/'run_status.json',dict(status='requests_complete',attempts=len(attempts),valid=10))
    write(OUT/'quota_after.json',check_key(key))


if __name__=='__main__':
    main()
