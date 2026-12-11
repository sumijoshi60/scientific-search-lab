"""Resource check on three fixed queries; does not read relevance judgments."""
import csv
import gc
import json
import resource
from time import perf_counter

from postgres_dataset import ROOT
from postgres_corpus_client import CorpusClient
from quality_cross_encoder import MiniLM,HERE

OUT=ROOT/'results/ndcg_improvement'


def main():
    queries={q['_id']:q['text'] for q in json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())}
    ids={q:[] for q in ['1','25','50']}
    for row in csv.DictReader((ROOT/'results/semantic_hybrid/hybrid/rankings.tsv').open(),delimiter='\t'):
        if row['query_id'] in ids:ids[row['query_id']].append(row['document_id'])
    client=CorpusClient();groups={}
    try:
        with client.snapshot():
            for q in ids:
                papers=client.request('fetch',ids=ids[q]);groups[q]=[dict(p,rank=i,score=0.) for i,p in enumerate(papers,1)]
    finally:client.close()
    result={};cpu_ranks={};cpu_scores={}
    for device in ['cpu','mps']:
        tick=perf_counter()
        try:model=MiniLM(device=device,batch_size=16)
        except ValueError as error:
            result[device]=dict(status='unavailable',reason=str(error));continue
        load=perf_counter()-tick
        model.rerank('scientific retrieval',[dict(document_id='warm',title='Scientific research',text='A study about retrieval.',rank=1,score=0.)])
        timings=[];max_delta=0.;orders=True
        for q in ids:
            rows,trace=model.rerank(queries[q],groups[q]);timings.append(dict(query_id=q,seconds=trace['seconds']))
            ranked=[d['document_id'] for d in rows];scores={d['document_id']:d['score'] for d in rows}
            if device=='cpu':cpu_ranks[q]=ranked;cpu_scores[q]=scores
            else:
                orders=orders and ranked==cpu_ranks[q]
                max_delta=max(max_delta,max(abs(scores[d]-cpu_scores[q][d]) for d in scores))
            print(device,q,round(trace['seconds'],3),'s / 100 candidates',flush=True)
        result[device]=dict(status='ok',load_seconds=load,timings=timings,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            same_order_as_cpu=orders,max_logit_delta_vs_cpu=max_delta)
        del model;gc.collect()
    (OUT/'minilm_resource_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
