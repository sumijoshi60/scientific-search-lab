"""Split abstracts without losing text; one score per paper after aggregation."""
import math


def pair_length(tokenizer,query,text):
    return len(tokenizer(query,text,truncation=False,verbose=False)['input_ids'])


def split_abstract(tokenizer,query,title,text,cap=512,overlap=64,margin=8):
    prefix = title+'\n'
    if pair_length(tokenizer,query,prefix+text)<=cap:
        return [dict(text=prefix+text,start=0,end=len(text))]
    budget = cap-pair_length(tokenizer,query,prefix)-margin
    if budget<=overlap+8:
        raise ValueError('Title/query leaves too little space for safe passage scoring')
    offsets = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,
                        truncation=False,verbose=False)['offset_mapping']
    if not offsets:
        raise ValueError('The title/query exceeds the passage input budget')
    chunks = []
    start = 0
    while start<len(offsets):
        end = min(start+budget,len(offsets))
        begin_char = 0 if start==0 else offsets[start][0]
        while end>start:
            end_char = len(text) if end==len(offsets) else offsets[end-1][1]
            content = prefix+text[begin_char:end_char]
            if pair_length(tokenizer,query,content)<=cap:break
            end -= 1
        if end<=start:raise ValueError('Cannot fit a complete passage')
        chunks.append(dict(text=content,start=begin_char,end=end_char))
        if end==len(offsets):break
        start = max(start+1,end-overlap)
    if chunks[0]['start']!=0 or chunks[-1]['end']!=len(text):
        raise ValueError('Incomplete boundary coverage')
    if any(b['start']>a['end'] for a,b in zip(chunks,chunks[1:])):
        raise ValueError('Gap in abstract coverage')
    return chunks


def aggregate(document_ids,owners,scores):
    if len(owners)!=len(scores) or len(set(document_ids))!=len(document_ids):
        raise ValueError('Invalid passage ownership or candidate IDs')
    best = {}
    for owner,value in zip(owners,scores):
        value = float(value)
        if owner not in document_ids or not math.isfinite(value):
            raise ValueError('Invalid passage score')
        best[owner] = max(best.get(owner,-math.inf),value)
    if set(best)!=set(document_ids):raise ValueError('A paper has no scored passage')
    return sorted(best,key=lambda d:(-best[d],d)),best
