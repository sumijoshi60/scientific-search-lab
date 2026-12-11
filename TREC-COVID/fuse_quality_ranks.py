"""One declared equal-weight fusion, preserving the same 100 candidate IDs."""
import csv
import json
from time import perf_counter

from postgres_dataset import ROOT
from semantic_core import rrf

OUT=ROOT/'results/ndcg_improvement'


def main():
    source=OUT/'minilm_new_lexical100_mps';target=OUT/'fusion_new_lexical_minilm'
    if target.exists():raise FileExistsError('Fusion trial exists')
    payload=json.loads((OUT/'candidate_pools.json').read_text());neural={}
    for row in csv.DictReader((source/'rankings.tsv').open(),delimiter='\t'):
        neural.setdefault(row['query_id'],[]).append(row['document_id'])
    rows={};cost=[]
    for q,base in payload['pools']['new_lexical100'].items():
        ids=[d for d,s in base]
        if set(ids)!=set(neural[q]):raise ValueError('Fusion candidates differ')
        start=perf_counter();rows[q]=rrf([ids,neural[q]],k=60,top_k=100);cost.append((perf_counter()-start)*1000)
    target.mkdir()
    with (target/'rankings.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','score'])
        for q,ranking in rows.items():
            for i,(d,s) in enumerate(ranking,1):w.writerow([q,d,i,s])
    timing=json.loads((source/'retrieval.json').read_text())
    timing['note']='Fusion adds under a millisecond of compute; timing fields carry reranking stage cost, not full search.'
    timing['fusion_max_ms']=max(cost)
    (target/'retrieval.json').write_text(json.dumps(timing,indent=2)+'\n')
    print('Saved fixed lexical/MiniLM RRF trial')


if __name__=='__main__':main()
