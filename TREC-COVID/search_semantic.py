"""Live query CLI for the separate semantic and hybrid experiment."""

import argparse
import json
import subprocess
import tempfile

from semantic_core import ROOT, CONFIG, sha, rrf


def search(query, method='semantic', top_k=10):
    if top_k not in range(1,101): raise ValueError('Choose top_k from1 to100')
    if method not in ['semantic','hybrid']: raise ValueError('Unknown method')
    if not query.strip(): return dict(query=query,method=method,results=[])
    with tempfile.TemporaryDirectory(prefix='semantic-query-') as temp:
        output=temp+'/semantic.json'
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(ROOT/'build_semantic_index.py'),
                        '--query',query,'--output',output],check=True)
        semantic=json.load(open(output))
    rows=semantic['rankings']; lexical=[]
    if method=='hybrid':
        import joblib
        import exploratory_models
        path=ROOT/'results/exploratory/bm25/model.joblib'
        spec=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())
        if sha(path)!=spec['model_sha256']: raise ValueError('BM25 model changed')
        bm25=joblib.load(path)
        lexical=bm25.search(query,CONFIG['candidate_depth'])
        rows=rrf([[r['document_id'] for r in lexical],[d for d,_ in rows]],CONFIG['rrf_k'],top_k)
    rows=rows[:top_k]
    wanted={d for d,_ in rows}; papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        p=json.loads(line)
        if p['_id'] in wanted: papers[p['_id']]=p
    return dict(query=query,method=method,exploratory=True,score_kind='RRF score' if method=='hybrid' else 'Cosine similarity',
                results=[dict(rank=i,document_id=d,score=s,title=papers[d]['title'],text=papers[d]['text']) for i,(d,s) in enumerate(rows,1)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['semantic','hybrid'],default='semantic')
    parser.add_argument('--query',required=True)
    parser.add_argument('--top-k',type=int,default=10)
    args=parser.parse_args()
    print(json.dumps(search(args.query,args.method,args.top_k),indent=2))
