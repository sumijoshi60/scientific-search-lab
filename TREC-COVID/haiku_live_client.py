"""Bounded direct Claude reranking; no paid preparation or hidden transport retries."""
from decimal import Decimal
import hashlib
import json
import random
import threading
from time import perf_counter,monotonic
import requests

from claude_credentials import load_key,MODEL,API_VERSION
from haiku_pilot_support import PilotBudget,usage_cost,schema,as_permutation_response
from llm_consensus import validated_order
from haiku_relevance_prompt import SYSTEM

SESSION_CAP=Decimal('0.50')
REQUEST_CAP=Decimal('0.02')
ACCESS_TTL_SECONDS=300


class HaikuUnavailable(Exception):
    """Only safe display text; no raw provider errors or credentials."""


class HaikuLiveClient:
    def __init__(self):
        self.lock=threading.RLock();self.reserved=Decimal(0)
        self.session=None;self.session_key=None;self.access_until=0
        self.access_checks=0;self.last_access_cached=False

    def close(self):
        with self.lock:
            if self.session is not None:self.session.close()
            self.session=None;self.session_key=None;self.access_until=0

    def _session_for(self,key):
        fingerprint=(MODEL,API_VERSION,hashlib.sha256(key.encode()).digest())
        if self.session is None or self.session_key!=fingerprint:
            self.close()
            self.session=requests.Session()
            self.session.trust_env=False
            self.session.mount('https://',requests.adapters.HTTPAdapter(
                max_retries=0,pool_connections=1,pool_maxsize=1,pool_block=True))
            self.session_key=fingerprint
        return self.session

    def _http(self,key,session,method,path,body=None,timeout=60):
        headers={'Authorization':'Bearer '+key,'anthropic-version':API_VERSION,'Accept':'application/json'}
        data=None
        if body is not None:
            headers['Content-Type']='application/json'
            data=json.dumps(body,ensure_ascii=False).encode()
        try:
            with session.request(method,'https://api.anthropic.com'+path,data=data,headers=headers,
                                 timeout=timeout,allow_redirects=False) as response:
                if response.status_code in (401,403):self.access_until=0
                if not 200<=response.status_code<300:
                    raise HaikuUnavailable(f'Claude rejected the request (HTTP {response.status_code}); it was not automatically repeated.')
                result=response.json()
        except HaikuUnavailable:raise
        except Exception:
            raise HaikuUnavailable('Claude did not complete the request; it was not automatically repeated.') from None
        if not isinstance(result,dict):raise HaikuUnavailable('Claude returned an unexpected response.')
        return json.loads(json.dumps(result).replace(key,'[REDACTED]'))

    def _preflight(self):
        try:
            key=load_key()
        except (FileNotFoundError,PermissionError,ValueError,OSError):
            self.close()
            raise HaikuUnavailable('The private Claude key or Haiku model access could not be verified.') from None
        session=self._session_for(key)
        self.last_access_cached=monotonic()<self.access_until
        if not self.last_access_cached:
            self.access_checks+=1
            model=self._http(key,session,'GET','/v1/models/'+MODEL,timeout=20)
            if not isinstance(model.get('id'),str) or not model['id'].startswith(MODEL):
                raise HaikuUnavailable('The fixed Haiku model access could not be verified.')
            self.access_until=monotonic()+ACCESS_TTL_SECONDS
        return key,session

    def prepare(self):
        with self.lock:
            self._preflight()
            return dict(model_access_cached=self.last_access_cached,paid_calls=0)

    def _request(self,key,opener,path,body):
        return self._http(key,opener,'POST',path,body)

    def rerank(self,query,papers):
        with self.lock:return self._rerank(query,papers)

    def _rerank(self,query,papers):
        started=perf_counter();original=[p['document_id'] for p in papers]
        if len(original)!=100 or len(set(original))!=100:raise ValueError('Haiku needs100 distinct MiniLM candidates')
        trace=dict(model=MODEL,prompt_version='clearer_relevance_v1',fallback=True,status='fallback',api_calls=0,retried=False,
                   validation_attempts=[],estimated_cost_usd='0',session_cap_usd=str(SESSION_CAP),
                   access_check_seconds=0.,model_access_cached=False,token_count_seconds=0.,generation_seconds=0.)
        ids=original;cost=Decimal(0);unknown_cost=False
        budget=PilotBudget(str(REQUEST_CAP))
        labels=[f'D{i:03}' for i in range(1,21)]
        #Live queries do not have benchmark query IDs; never consult qrels or saved answers.
        random.Random(int.from_bytes(hashlib.sha256(query.encode()).digest()[:8],'big')).shuffle(labels)
        mapping=dict(zip(labels,original[:20]))
        messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(dict(query=query,
            papers=[dict(id=l,title=p['title'],abstract=p['text']) for l,p in zip(labels,papers[:20])]),ensure_ascii=False))]
        try:
            reserve=Decimal('0.005512')
            if self.reserved+2*reserve>SESSION_CAP:raise HaikuUnavailable('The app spending reservation cap is reached; kept MiniLM results.')
            tick=perf_counter();key,opener=self._preflight()
            trace.update(access_check_seconds=perf_counter()-tick,model_access_cached=self.last_access_cached)

            def send(messages,attempt):
                nonlocal cost,unknown_cost
                body=dict(model=MODEL,system=SYSTEM,messages=messages[1:],max_tokens=1024,
                    thinking={'type':'disabled'},output_config={'format':{'type':'json_schema','schema':schema(mapping)}})
                tick=perf_counter()
                try:count=self._request(key,opener,'/v1/messages/count_tokens',{k:body[k] for k in ['model','system','messages','output_config']})
                finally:trace['token_count_seconds']+=perf_counter()-tick
                try:amount=Decimal(budget.authorize(count['input_tokens']))
                except (KeyError,ValueError,TypeError):raise HaikuUnavailable('The query/paper input exceeds the conservative token budget.') from None
                if self.reserved+amount>SESSION_CAP:raise HaikuUnavailable('The app spending reservation cap is reached.')
                #Keep reservations even on interrupted calls, where billing is unknown.
                self.reserved+=amount;trace['api_calls']+=1;trace['retried']=attempt==2;unknown_cost=True
                tick=perf_counter()
                try:response=self._request(key,opener,'/v1/messages',body)
                finally:trace['generation_seconds']+=perf_counter()-tick
                if response.get('model')!=MODEL:raise HaikuUnavailable('Claude did not return the fixed Haiku model.')
                try:cost+=usage_cost(response['usage'])
                except (KeyError,ValueError,TypeError):raise HaikuUnavailable('Claude usage could not be verified against the reserved budget.') from None
                unknown_cost=False
                return as_permutation_response(response)

            outcome=validated_order(messages,mapping,send);trace['validation_attempts']=outcome['attempts']
            if outcome['valid']:
                ids=[mapping[d] for d in outcome['ranking']]+original[20:]
                trace.update(status='reranked',fallback=False,reason=None)
            else:trace['reason']='Both outputs failed ID validation; kept the entire MiniLM ranking.'
        except HaikuUnavailable as error:trace['reason']=str(error)
        trace.update(seconds=perf_counter()-started,estimated_cost_usd=None if unknown_cost else str(cost),
                     known_cost_usd=str(cost),session_reserved_usd=str(self.reserved))
        return dict(ranking_ids=ids,trace=trace)
