"""Cached live SciFact adapters; frozen experiments remain unchanged."""
import json
import threading
from time import perf_counter

from extension_methods import ROOT,OUT,verify_sources,load_lexical,bm25_feedback,rows_from_pairs
from persistent_neural_client import NeuralWorker,file_signature
from semantic_core import rrf

class PersistentExtensions:
    def __init__(self):
        self.lock=threading.RLock();self.worker=NeuralWorker();self.models={};self.papers=None;self.paper_key=None
        self.verified=None;self.load_counts={}

    def validate(self):
        protocol=json.loads((OUT/'protocol.json').read_text())
        paths=[OUT/'protocol.json',*[ROOT.parent/n for n in protocol['source_sha256']],
               *[ROOT.parent/n for n in protocol['input_sha256']]]
        signature=file_signature(paths)
        if signature!=self.verified:verify_sources();self.verified=signature

    def lexical(self,name):
        self.validate();folder=ROOT/'results/experiments'/name
        signature=file_signature([folder/'summary.json',folder/'model.joblib'])
        if name not in self.models or self.models[name][0]!=signature:
            model=load_lexical(name);self.models[name]=(signature,model)
            self.load_counts[name]=self.load_counts.get(name,0)+1
        return self.models[name][1]

    def records(self):
        key=file_signature([OUT/'corpus.jsonl'])
        if key!=self.paper_key:
            self.validate()
            self.papers={d['_id']:d for d in map(json.loads,(OUT/'corpus.jsonl').read_text().splitlines())}
            self.paper_key=key
        return self.papers

    def search(self,query,method,top_k=10):
        if method not in ['bm25','bm25_feedback','semantic','hybrid','tinybert'] or not 1<=top_k<=100:
            raise ValueError('Unknown search method or result count')
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a query')
        query=query.strip()
        with self.lock:
            started=perf_counter();self.validate();trace=None
            if method=='bm25':rows=self.lexical('bm25').search(query,top_k)
            elif method=='bm25_feedback':rows,trace=bm25_feedback(self.lexical('bm25'),self.lexical('baseline_control'),query,top_k)
            else:
                dense=self.worker.semantic('sf',query)['rankings'];pairs=dense
                if method in ['hybrid','tinybert']:
                    lexical=self.lexical('bm25').search(query,1000)
                    pairs=rrf([[d['document_id'] for d in lexical],[d for d,_ in dense]],k=60,top_k=100)
                rows=rows_from_pairs(pairs[:100],self.records())
                if method=='tinybert':
                    result=self.worker.rerank(query,rows);rows=result['results'];trace=result['trace']
                rows=rows[:top_k]
            return dict(query=query,method=method,results=rows,returned=len(rows),trace=trace,
                latency_seconds=perf_counter()-started,timing_note='includes loading on first use; models stay ready while the server runs',
                score_kind={'bm25':'BM25 score','bm25_feedback':'Weighted BM25 score','semantic':'Cosine similarity',
                            'hybrid':'RRF score','tinybert':'Raw TinyBERT logit'}[method])

    def close(self):self.worker.close()
