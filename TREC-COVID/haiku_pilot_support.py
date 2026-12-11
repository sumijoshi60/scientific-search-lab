"""Pilot-only cost reservation and Claude-to-permutation response adaptation."""
from decimal import Decimal
import json

INPUT_RATE=Decimal('0.10')/1_000_000
OUTPUT_RATE=Decimal('0.50')/1_000_000
MAX_INPUT=50000
MAX_OUTPUT=1024


class PilotBudget:
    def __init__(self,cap='0.10'):
        self.cap=Decimal(cap);self.reserved=Decimal(0);self.calls=0

    def authorize(self,counted_input):
        #The free counter is an estimate. Require <=40k, but reserve at50k
        #for schema/system overhead, staying below the100k pricing threshold.
        if not isinstance(counted_input,int) or not 0<counted_input<=40000:
            raise ValueError('Input count outside the conservative pilot limit')
        reserve=MAX_INPUT*INPUT_RATE+MAX_OUTPUT*OUTPUT_RATE
        if self.calls>=10 or self.reserved+reserve>self.cap:
            raise ValueError('Pilot request/spending cap would be exceeded')
        self.calls+=1;self.reserved+=reserve
        return str(reserve)


def usage_cost(usage):
    #Caching/tools are never requested. Refuse unexpected cache billing rather
    #than guessing its rate or quietly underestimating cost.
    if any(usage.get(k,0) for k in ['cache_creation_input_tokens','cache_read_input_tokens']):
        raise ValueError('Unexpected cache usage; inspect before more paid calls')
    a,b=usage.get('input_tokens'),usage.get('output_tokens')
    if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<=MAX_INPUT or not 0<=b<=MAX_OUTPUT:
        raise ValueError('Usage exceeded the reserved token limits')
    return Decimal(a)*INPUT_RATE+Decimal(b)*OUTPUT_RATE


def schema(allowed):
    return dict(type='object',properties={'ranking':dict(type='array',
        description='Exactly20 supplied IDs, each exactly once, in relevance order.',
        items=dict(type='string',enum=sorted(allowed)))},required=['ranking'],additionalProperties=False)


def as_permutation_response(response):
    #Reuse the existing strict validator/retry policy without treating Claude
    #thinking blocks or arbitrary fields as part of its JSON answer.
    if not isinstance(response,dict):return {'error':'Invalid Claude response'}
    content=response.get('content')
    if not isinstance(content,list):return {'error':'Missing Claude content'}
    text=''.join(b.get('text','') for b in content if isinstance(b,dict) and b.get('type')=='text')
    return dict(choices=[dict(finish_reason='stop' if response.get('stop_reason')=='end_turn' else 'length',
                             message=dict(content=text))])
