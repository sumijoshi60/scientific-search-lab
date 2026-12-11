"""Evaluate MiniLM on fixed candidate pools; no per-query tuning or label input."""
import argparse
import csv
import json
import resource
from time import perf_counter

import numpy as np
from quality_cross_encoder import MiniLM
from postgres_dataset import ROOT

OUT=ROOT/'results/ndcg_improvement'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','mps'],default='cpu')
    parser.add_argument('--pools',nargs='+',default=['current_hybrid100','new_lexical100','new_hybrid100'])
    args=parser.parse_args();payload=json.loads((OUT/'candidate_pools.json').read_text())
    model=MiniLM(device=args.device,batch_size=16)
    model.rerank('scientific search',[dict(document_id='warm',rank=1,score=0.,title='Scientific publications',text='Retrieving papers.')])
    for name in args.pools:
        folder=OUT/('minilm_'+name+'_'+args.device)
        if folder.exists():raise FileExistsError('Refusing to replace existing neural results')
        folder.mkdir();rankings={};times=[];trace=[]
        for i,(qid,query) in enumerate(payload['queries'].items(),1):
            candidates=[dict(document_id=d,rank=r,score=s,**payload['papers'][d]) for r,(d,s) in enumerate(payload['pools'][name][qid],1)]
            rows,timing=model.rerank(query,candidates)
            if {d['document_id'] for d in rows}!={d['document_id'] for d in candidates}:raise ValueError('Reranker changed candidate IDs')
            rankings[qid]=[(d['document_id'],d['score']) for d in rows]
            times.append(timing['seconds']*1000);trace.append(dict(query_id=qid,**timing))
            if i%10==0:print(name,args.device,i,'/ 50 reranked',flush=True)
        with (folder/'rankings.tsv').open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','score'])
            for qid,rows in rankings.items():
                for rank,(d,s) in enumerate(rows,1):w.writerow([qid,d,rank,s])
        report=dict(pool=name,device=args.device,queries=50,candidates_per_query=len(next(iter(rankings.values()))),
            latency_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=max(times)),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            timing='Reranking only, including tokenization, compute and sorting; retrieval/database lookup/loading excluded',timings=trace)
        (folder/'retrieval.json').write_text(json.dumps(report,indent=2)+'\n')
        print(name,'median reranking ms',round(np.median(times),1),flush=True)


if __name__=='__main__':main()
