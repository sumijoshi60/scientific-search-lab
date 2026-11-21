"""Live hybrid top100 followed by the separate frozen TinyBERT reranker."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import tempfile

from semantic_core import ROOT
from search_semantic import search as hybrid_search


def search(query,top_k=10):
    if top_k not in range(1,101): raise ValueError('Choose top_k from1 to100')
    if not query.strip(): return dict(query=query,results=[])
    candidates=hybrid_search(query.strip(),'hybrid',100)['results']
    gc.collect()  # Release the large retrieval model before the neural worker.
    with tempfile.TemporaryDirectory(prefix='tinybert-query-') as folder:
        source=Path(folder)/'candidates.json';output=Path(folder)/'reranked.json'
        source.write_text(json.dumps(dict(query=query.strip(),candidates=candidates)))
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(ROOT/'tinybert_reranker.py'),
                        '--input',str(source),'--output',str(output)],check=True)
        result=json.loads(output.read_text())
    result.update(method='hybrid_top100_tinybert',exploratory=True,score_kind='Raw TinyBERT relevance logit')
    result['results']=result['results'][:top_k]
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query',required=True)
    parser.add_argument('--top-k',type=int,default=10)
    args=parser.parse_args()
    print(json.dumps(search(args.query,args.top_k),indent=2))
