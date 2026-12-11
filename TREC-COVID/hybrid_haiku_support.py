"""Strict100-paper validation and cost bounds for the direct hybrid/Haiku pilot."""
from decimal import Decimal
import json

CAP=Decimal('0.15')
MAX_OUTPUT=4096
INPUT_RATE=Decimal('.10')/1_000_000
OUTPUT_RATE=Decimal('.50')/1_000_000


class Budget:
    def __init__(self):self.calls=0;self.reserved=Decimal(0)

    def authorize(self,tokens):
        if not isinstance(tokens,int) or not 0<tokens<=80000:raise ValueError('Input exceeds short-prompt reservation bound')
        amount=95000*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE
        if self.calls>=10 or self.reserved+amount>CAP:raise ValueError('Pilot call/cost cap reached')
        self.calls+=1;self.reserved+=amount;return str(amount)


def usage_cost(usage):
    a,b=usage.get('input_tokens'),usage.get('output_tokens')
    if any(usage.get(k,0) for k in ['cache_creation_input_tokens','cache_read_input_tokens']):raise ValueError('Unexpected cache billing')
    if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<=95000 or not 0<=b<=MAX_OUTPUT:raise ValueError('Usage outside reservation')
    return a*INPUT_RATE+b*OUTPUT_RATE


def schema(allowed):
    if len(allowed)!=100 or len(set(allowed))!=100:raise ValueError('Need100 distinct candidates')
    return dict(type='object',properties={'ranking':dict(type='array',description='Exactly100 supplied IDs, each once, ordered by relevance',
        items=dict(type='string',enum=sorted(allowed)))},required=['ranking'],additionalProperties=False)


def validate(response,allowed):
    if not isinstance(response,dict) or response.get('stop_reason')!='end_turn':raise ValueError('Output incomplete or missing')
    content=response.get('content')
    if not isinstance(content,list):raise ValueError('Missing text content')
    text=''.join(b.get('text','') for b in content if isinstance(b,dict) and b.get('type')=='text')
    try:data=json.loads(text)
    except (ValueError,TypeError):raise ValueError('Output is not JSON') from None
    if not isinstance(data,dict) or set(data)!={'ranking'}:raise ValueError('Expected only ranking')
    rank=data['ranking']
    if not isinstance(rank,list) or any(not isinstance(d,str) for d in rank):raise ValueError('IDs must be strings')
    if len(rank)!=100 or len(set(rank))!=100 or set(rank)!=set(allowed):raise ValueError('Every supplied100-ID must appear exactly once')
    return rank


def validated_order(messages,allowed,send):
    messages=list(messages);attempts=[]
    for attempt in (1,2):
        response=send(messages,attempt)
        try:ranking=validate(response,allowed)
        except ValueError as error:
            attempts.append(dict(attempt=attempt,valid=False,reason=str(error)))
            if attempt==1:
                content=response.get('content',[]) if isinstance(response,dict) else []
                text=''.join(b.get('text','') for b in content if isinstance(b,dict) and b.get('type')=='text') if isinstance(content,list) else ''
                if text:messages.append(dict(role='assistant',content=text))
                messages.append(dict(role='user',content='Your response failed validation: '+str(error)+
                    '. Return only the JSON ranking with every supplied ID exactly once. Allowed IDs: '+', '.join(sorted(allowed))+'. Rank using the original query and papers; do not explain.'))
        else:
            attempts.append(dict(attempt=attempt,valid=True))
            return dict(valid=True,ranking=ranking,attempts=attempts,retried=attempt==2)
    return dict(valid=False,ranking=None,attempts=attempts,retried=True)
