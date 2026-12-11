"""Keep the original TinyBERT; isolate the effect of the improved candidate set."""
import csv
import json
import resource
import numpy as np

from postgres_dataset import ROOT
from tinybert_reranker import TinyBERTReranker

OUT=ROOT/'results/ndcg_improvement'


def main():
    folder=OUT/'tinybert_new_lexical100_cpu'
    if folder.exists():raise FileExistsError('TinyBERT ablation already exists')
    payload=json.loads((OUT/'candidate_pools.json').read_text());model=TinyBERTReranker()
    model.rerank('scientific search',[dict(document_id='warm',rank=1,score=0.,title='Scientific publications',text='Searching research papers.')])
    rankings={};timings=[]
    for i,(q,query) in enumerate(payload['queries'].items(),1):
        papers=[dict(document_id=d,rank=r,score=s,**payload['papers'][d]) for r,(d,s) in enumerate(payload['pools']['new_lexical100'][q],1)]
        rows,trace=model.rerank(query,papers)
        rankings[q]=[(d['document_id'],d['score']) for d in rows]
        timings.append(dict(query_id=q,seconds=trace['latency_ms']/1000))
        if i%10==0:print('New BM25 + original TinyBERT',i,'/50',flush=True)
    folder.mkdir()
    with (folder/'rankings.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','score'])
        for q,rows in rankings.items():
            for r,(d,s) in enumerate(rows,1):w.writerow([q,d,r,s])
    times=[t['seconds']*1000 for t in timings]
    report=dict(pool='new_lexical100',device='cpu',queries=50,candidates_per_query=100,
        latency_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=max(times)),
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timings=timings,
        timing='Original TinyBERT reranking only; retrieval, lookup and loading excluded')
    (folder/'retrieval.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
