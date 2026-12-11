"""Free-only, bounded single-call reranking; secrets never enter result metadata."""
from decimal import Decimal
import hashlib
import json
import random
from time import perf_counter
import urllib.error
import urllib.request

from llm_consensus import response_format,validated_order
from openrouter_credentials import load_key,check_key,NoRedirect
from run_gemma_top20_pilot import SYSTEM

MODEL='nvidia/nemotron-3.5-super-vl:free'


class FreeServiceUnavailable(Exception):
    """Contains only a safe user-facing explanation, never a raw request/error."""


class NemotronFreeClient:
    def _preflight(self):
        key=load_key()
        opener=urllib.request.build_opener(NoRedirect)
        try:
            with opener.open('https://openrouter.ai/api/v1/models',timeout=15) as r:
                model=next((m for m in json.load(r)['data'] if m['id']==MODEL),None)
            if model is None or any(Decimal(str(model['pricing'].get(p,0)))!=0
                                    for p in ['prompt','completion','request','internal_reasoning']):
                raise FreeServiceUnavailable('The fixed free model is unavailable or no longer zero-priced.')
            if 'structured_outputs' not in model.get('supported_parameters',[]):
                raise FreeServiceUnavailable('The free endpoint does not advertise the required structured output support.')
            quota=check_key(key)
            remaining=(quota.get('free_model_daily_requests') or {}).get('remaining')
            if not isinstance(remaining,int) or remaining<2:
                raise FreeServiceUnavailable('Not enough free quota to reserve one call and its possible corrective retry.')
        except FreeServiceUnavailable:raise
        except Exception:
            raise FreeServiceUnavailable('Could not verify free-model availability and quota.') from None
        return key,opener,remaining

    def _send(self,key,opener,body):
        request=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
            data=json.dumps(body,ensure_ascii=False).encode(),method='POST',
            headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with opener.open(request,timeout=60) as r:result=json.load(r)
        except urllib.error.HTTPError as error:
            raise FreeServiceUnavailable(f'The free service rejected the request (HTTP {error.code}).') from None
        except Exception:
            raise FreeServiceUnavailable('The free service could not complete the request.') from None
        if not isinstance(result,dict):raise FreeServiceUnavailable('The free service returned an unexpected response.')
        result=json.loads(json.dumps(result).replace(key,'[REDACTED]'))
        if result.get('model')!=MODEL:
            raise FreeServiceUnavailable('The response did not identify the fixed Nemotron model.')
        cost=(result.get('usage') or {}).get('cost')
        try:zero=cost is not None and Decimal(str(cost))==0
        except Exception:zero=False
        if not zero:raise FreeServiceUnavailable('The service did not confirm zero request cost.')
        return result

    def rerank(self,query,papers):
        started=perf_counter()
        trace=dict(model=MODEL,status='fallback',fallback=True,api_calls=0,retried=False,
                   validation_attempts=[],reported_cost=None,free_only=True)
        if len(papers)<20:
            trace.update(reason='Fewer than20 candidates; kept the original ranking.',seconds=perf_counter()-started)
            return dict(ranking_ids=[p['document_id'] for p in papers],trace=trace)
        if len(papers)!=100 or len({p['document_id'] for p in papers})!=100:
            raise ValueError('Nemotron expects the original100 distinct candidates')
        labels=[f'D{i:03}' for i in range(1,21)]
        #Arbitrary live queries have no dataset queryID. Use a stable hash of
        #the query for opaque labels, never a lookup of benchmark query records.
        seed=int.from_bytes(hashlib.sha256(query.encode()).digest()[:8],'big')
        random.Random(seed).shuffle(labels)
        mapping=dict(zip(labels,[p['document_id'] for p in papers[:20]]))
        messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(dict(query=query,
            papers=[dict(id=label,title=p['title'],abstract=p['text']) for label,p in zip(labels,papers[:20])]),ensure_ascii=False))]
        try:
            key,opener,remaining=self._preflight()
            trace['free_quota_before']=remaining

            def send(messages,attempt):
                if trace['api_calls']>=2:raise FreeServiceUnavailable('The two-attempt limit was reached.')
                body=dict(model=MODEL,temperature=0,seed=20261126,max_tokens=1024,
                    reasoning={'enabled':False},response_format=response_format(mapping),
                    provider={'allow_fallbacks':False,'require_parameters':True,
                              'max_price':{'prompt':0,'completion':0}},messages=messages)
                trace['api_calls']+=1
                trace['retried']=attempt==2
                response=self._send(key,opener,body)
                trace['reported_cost']=0
                return response

            outcome=validated_order(messages,mapping,send)
            trace['validation_attempts']=outcome['attempts']
            if outcome['valid']:
                ids=[mapping[d] for d in outcome['ranking']]+[p['document_id'] for p in papers[20:]]
                trace.update(status='reranked',fallback=False,reason=None)
            else:
                ids=[p['document_id'] for p in papers]
                trace['reason']='Both outputs failed ID validation; kept the entire original ranking.'
        except (FileNotFoundError,PermissionError,ValueError):
            ids=[p['document_id'] for p in papers]
            trace['reason']='The local OpenRouter key is missing or not configured correctly.'
        except FreeServiceUnavailable as error:
            ids=[p['document_id'] for p in papers]
            trace['reason']=str(error)
        trace['seconds']=perf_counter()-started
        return dict(ranking_ids=ids,trace=trace)
