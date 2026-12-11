"""Retain frozen neural models and mmap indexes; communicate only over pipes."""
import contextlib
import json
import os
import resource
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'SciFact'))
sys.path.append(str(ROOT))

class Models:
    def __init__(self):
        self.encoder=None;self.encoder_signature=None;self.reranker=None;self.reranker_signature=None
        self.indexes={};self.loads=dict(encoder=0,reranker=0,indexes={})

    def encoder_model(self):
        from persistent_neural_client import file_signature
        from semantic_core import MODEL
        manifest=json.loads((MODEL/'manifest.json').read_text())
        signature=file_signature([MODEL/'manifest.json',ROOT/'semantic_encoder.py',ROOT/'semantic_core.py',
                                  *[MODEL/n for n in manifest['files_sha256']]])
        if signature!=self.encoder_signature:
            from semantic_encoder import Encoder
            self.encoder=None
            self.encoder=Encoder();self.encoder_signature=signature;self.loads['encoder']+=1
        return self.encoder

    def index(self,dataset):
        import numpy as np
        from persistent_neural_client import file_signature
        from semantic_core import sha
        if dataset=='trec':
            from semantic_streamlit import semantic_signature
            signature=semantic_signature()
            if dataset not in self.indexes or self.indexes[dataset][0]!=signature:
                from build_semantic_index import load_index,verify_sources
                verify_sources();matrix,ids,_=load_index()
                self.indexes[dataset]=(signature,matrix,ids)
                self.loads['indexes'][dataset]=self.loads['indexes'].get(dataset,0)+1
        elif dataset=='sf':
            from extension_methods import OUT,verify_sources
            spec=json.loads((OUT/'dense_index.json').read_text());protocol=json.loads((OUT/'protocol.json').read_text())
            paths=[OUT/'protocol.json',OUT/'dense_index.json',
                   *[ROOT.parent/n for n in protocol['source_sha256']],
                   *[ROOT.parent/n for n in protocol['input_sha256']],
                   *[OUT/n for n in spec['artifact_sha256']]]
            signature=file_signature(paths)
            if dataset not in self.indexes or self.indexes[dataset][0]!=signature:
                verify_sources()
                for n,h in spec['artifact_sha256'].items():
                    if sha(OUT/n)!=h:raise ValueError('SciFact semantic index changed')
                matrix=np.load(OUT/'document_embeddings.npy',mmap_mode='r')
                ids=json.loads((OUT/'document_ids.json').read_text())
                if matrix.shape!=(5183,1024) or len(set(ids))!=5183:raise ValueError('Invalid SciFact index')
                self.indexes[dataset]=(signature,matrix,ids)
                self.loads['indexes'][dataset]=self.loads['indexes'].get(dataset,0)+1
        else:raise ValueError('Unknown search dataset')
        return self.indexes[dataset][1:]

    def semantic(self,dataset,query):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a query')
        matrix,ids=self.index(dataset);encoder=self.encoder_model()
        from semantic_core import dense_rank
        start=perf_counter();vector,_=encoder.encode([query],query=True);rows=dense_rank(matrix,vector[0],ids,1000)
        return dict(query=query,rankings=rows,latency_ms=(perf_counter()-start)*1000)

    def rerank(self,query,candidates):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a query')
        if len(candidates)>100:raise ValueError('At most 100 hybrid candidates supported')
        from tinybert_streamlit import tinybert_signature
        signature=tinybert_signature()
        if signature!=self.reranker_signature:
            from tinybert_reranker import TinyBERTReranker
            self.reranker=None
            self.reranker=TinyBERTReranker();self.reranker_signature=signature;self.loads['reranker']+=1
        rows,trace=self.reranker.rerank(query,candidates)
        return dict(query=query,results=rows,trace=trace)

    def dispatch(self,message):
        operation=message.get('operation')
        if operation=='stats':return dict(pid=os.getpid(),loads=self.loads,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
        if operation=='semantic':return self.semantic(message['dataset'],message['query'])
        if operation=='rerank':return self.rerank(message['query'],message['candidates'])
        raise ValueError('Unknown worker operation')

if __name__=='__main__':
    models=Models()
    for line in sys.stdin:
        request={}
        try:
            request=json.loads(line)
            # Libraries may log during initialization. Keep the response pipe valid JSONL.
            with contextlib.redirect_stdout(sys.stderr):result=models.dispatch(request)
            response=dict(id=request['id'],ok=True,result=result)
        except Exception as error:response=dict(id=request.get('id'),ok=False,error=f'{type(error).__name__}: {error}')
        print(json.dumps(response),flush=True)
