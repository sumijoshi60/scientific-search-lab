"""Final fixed three-way RRF; no new model inference and no judgment inputs."""
import csv
import json
from postgres_dataset import ROOT
from semantic_core import rrf

OUT=ROOT/'results/ndcg_improvement'


def read(folder):
    rows={}
    for r in csv.DictReader((OUT/folder/'rankings.tsv').open(),delimiter='\t'):
        rows.setdefault(r['query_id'],[]).append(r['document_id'])
    return rows


if __name__=='__main__':
    folder=OUT/'fusion_threeway'
    if folder.exists():raise FileExistsError('Final ensemble already exists')
    payload=json.loads((OUT/'candidate_pools.json').read_text())
    mini=read('minilm_new_lexical100_mps');tiny=read('tinybert_new_lexical100_cpu');ranked={}
    for q,rows in payload['pools']['new_lexical100'].items():
        base=[d for d,s in rows]
        if not (set(base)==set(mini[q])==set(tiny[q])):raise ValueError('Candidate sets differ')
        ranked[q]=rrf([base,mini[q],tiny[q]],k=60,top_k=100)
    folder.mkdir()
    with (folder/'rankings.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','score'])
        for q,rows in ranked.items():
            for i,(d,s) in enumerate(rows,1):w.writerow([q,d,i,s])
    a=json.loads((OUT/'minilm_new_lexical100_mps/retrieval.json').read_text())
    b=json.loads((OUT/'tinybert_new_lexical100_cpu/retrieval.json').read_text())
    import numpy as np
    times=[(x['seconds']+y['seconds'])*1000 for x,y in zip(a['timings'],b['timings'])]
    report=dict(latency_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=max(times)),
        peak_rss_bytes=None,timing='Indicative sum of separately measured reranker stages, NOT an end-to-end measurement; memory not jointly measured')
    (folder/'retrieval.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Saved one fixed three-way ensemble')
