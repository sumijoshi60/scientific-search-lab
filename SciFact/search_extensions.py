"""Live optional-extension queries; existing SciFact apps/models stay unchanged."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import tempfile

from extension_methods import ROOT,TREC,OUT,verify_sources,load_lexical,bm25_feedback,rows_from_pairs


def search(query,method,top_k=10):
    if method not in ['bm25_feedback','semantic','hybrid','tinybert'] or not 1<=top_k<=100:
        raise ValueError('Unknown extension or result count')
    if not query.strip():return dict(query=query,method=method,results=[])
    verify_sources();query=query.strip()
    if method=='bm25_feedback':
        base=load_lexical('baseline_control');bm25=load_lexical('bm25')
        rows,trace=bm25_feedback(bm25,base,query,top_k)
        return dict(query=query,method=method,score_kind='Weighted BM25 score',results=rows,trace=trace)
    with tempfile.TemporaryDirectory(prefix='scifact-extension-') as folder:
        output=Path(folder)/'dense.json'
        subprocess.run([str(TREC/'.venv-semantic/bin/python'),str(ROOT/'run_optional_extensions.py'),
                        '--phase','query','--query',query,'--output',str(output)],check=True)
        dense=json.loads(output.read_text())['rankings']
    papers={d['_id']:d for d in map(json.loads,(OUT/'corpus.jsonl').read_text().splitlines())}
    pairs=dense
    if method in ['hybrid','tinybert']:
        from semantic_core import rrf
        bm25=load_lexical('bm25')
        lexical=bm25.search(query,1000)
        pairs=rrf([[d['document_id'] for d in lexical],[d for d,_ in dense]],k=60,top_k=100)
        del bm25;gc.collect()
    rows=rows_from_pairs(pairs[:100],papers)
    trace=None
    if method=='tinybert':
        with tempfile.TemporaryDirectory(prefix='scifact-neural-') as folder:
            source=Path(folder)/'input.json';output=Path(folder)/'output.json'
            source.write_text(json.dumps(dict(query=query,candidates=rows)))
            subprocess.run([str(TREC/'.venv-semantic/bin/python'),str(TREC/'tinybert_reranker.py'),
                            '--input',str(source),'--output',str(output)],check=True)
            data=json.loads(output.read_text());rows=data['results'];trace=data['trace']
    return dict(query=query,method=method,development_selected=False,
                score_kind={'semantic':'Cosine similarity','hybrid':'RRF score','tinybert':'Raw TinyBERT logit'}[method],
                results=rows[:top_k],trace=trace)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=['bm25_feedback','semantic','hybrid','tinybert'])
    p.add_argument('--query',required=True);p.add_argument('--top-k',type=int,default=10)
    args=p.parse_args();print(json.dumps(search(args.query,args.method,args.top_k),indent=2))
