"""Strict permutation checks, one corrective retry and label-free rank fusion."""
import json
import math


def response_format(allowed):
    if len(allowed)!=20 or len(set(allowed))!=20:
        raise ValueError('Need20 distinct input IDs')
    return dict(type='json_schema',json_schema=dict(name='paper_ranking',strict=True,schema={
        'type':'object','properties':{'ranking':{'type':'array','items':{'type':'string','enum':sorted(allowed)},
            'minItems':20,'maxItems':20}},'required':['ranking'],'additionalProperties':False}))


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
    if len(rows)!=20 or len(set(rows))!=20 or set(rows)!=set(allowed):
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


def fuse_pair(first,second,original,k=60):
    """Fallback for the whole query if either order remains invalid."""
    if not first['valid'] or not second['valid']:
        return dict(ranking=list(original),fallback=True,rrf_scores=None)
    ids = original[:20]
    if len(original)!=100 or len(set(original))!=100:
        raise ValueError('Need100 original distinct paper IDs')
    maps = []
    for result in (first,second):
        if len(result['ranking'])!=20 or set(result['ranking'])!=set(ids):
            raise ValueError('Fusion requires the same20 distinct candidates')
        maps.append({d:i for i,d in enumerate(result['ranking'],1)})
    prior = {d:i for i,d in enumerate(ids)}
    scores = {d:math.fsum(.5/(k+m[d]) for m in maps) for d in ids}
    ranked = sorted(ids,key=lambda d:(-scores[d],prior[d],d))
    return dict(ranking=ranked+original[20:],fallback=False,rrf_scores=scores)
