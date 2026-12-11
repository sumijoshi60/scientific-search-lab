"""Depth30 adapter only; original20-paper prompt and validator remain intact."""
import json
import random
from haiku_relevance_prompt import SYSTEM as TOP20_SYSTEM

SYSTEM=TOP20_SYSTEM.replace('Rank all20 supplied identifiers','Rank all30 supplied identifiers')


def labels_for(query_id):
    rng=random.Random(20261126+int(query_id))
    first=[f'D{i:03}' for i in range(1,21)];rng.shuffle(first)
    extra=[f'D{i:03}' for i in range(21,31)];rng.shuffle(extra)
    return first+extra


def schema(allowed):
    if len(allowed)!=30 or len(set(allowed))!=30:raise ValueError('Need30 distinct input IDs')
    return dict(type='object',properties={'ranking':dict(type='array',
        description='Exactly30 supplied IDs, each exactly once, in relevance order.',
        items=dict(type='string',enum=sorted(allowed)))},required=['ranking'],additionalProperties=False)


def validate(response,allowed):
    if not isinstance(response,dict) or response.get('error'):
        raise ValueError('API response is not a completed ranking')
    choices = response.get('choices')
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        raise ValueError('Expected exactly one response')
    choice = choices[0]
    if choice.get('finish_reason')!='stop':
        raise ValueError('Output incomplete or truncated')
    message = choice.get('message')
    if not isinstance(message,dict) or not isinstance(message.get('content'),str):
        raise ValueError('Missing JSON text')
    try:
        data = json.loads(message['content'])
    except ValueError:
        raise ValueError('Output is not valid JSON') from None
    if not isinstance(data,dict) or set(data)!={'ranking'}:
        raise ValueError('Expected only the ranking field')
    rows = data['ranking']
    if not isinstance(rows,list) or any(not isinstance(d,str) for d in rows):
        raise ValueError('Ranking must contain only string IDs')
    if len(rows)!=30 or len(set(rows))!=30 or set(rows)!=set(allowed):
        raise ValueError('Expected every supplied ID exactly once; missing, duplicate or unknown IDs found')
    return rows


def validated_order(messages,allowed,send):
    """send(messages,attempt) is injected; neither labels nor query scores enter."""
    messages = list(messages)
    attempts = []
    for attempt in (1,2):
        response = send(messages,attempt)
        try:
            ranking = validate(response,allowed)
        except ValueError as error:
            attempts.append(dict(attempt=attempt,valid=False,reason=str(error)))
            if attempt==1:
                choices = response.get('choices',[]) if isinstance(response,dict) else []
                message = choices[0].get('message') if isinstance(choices,list) and choices and isinstance(choices[0],dict) else None
                content = message.get('content') if isinstance(message,dict) else None
                if isinstance(content,str):
                    messages.append(dict(role='assistant',content=content))
                messages.append(dict(role='user',content='Your previous response failed validation: '+str(error)+
                    '. Return only the required JSON object with every supplied ID exactly once. '+
                    'Allowed IDs: '+', '.join(sorted(allowed))+'. Re-rank from the original query and paper text; do not explain.'))
        else:
            attempts.append(dict(attempt=attempt,valid=True))
            return dict(valid=True,ranking=ranking,attempts=attempts,retried=attempt==2)
    return dict(valid=False,ranking=None,attempts=attempts,retried=True)


