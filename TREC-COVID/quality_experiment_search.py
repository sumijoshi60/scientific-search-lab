"""Reviewable experimental search; current Streamlit pipelines stay untouched."""
from contextlib import contextmanager
import json
import subprocess
from time import perf_counter

import joblib
from persistent_neural_client import NeuralWorker,_stop,file_signature
from postgres_dataset import ROOT,identity
from postgres_corpus_client import CorpusClient
from postgres_neural_client import DatabaseNeural
from semantic_core import rrf

OUT=ROOT/'results/ndcg_improvement'
METHODS={'lexical':'positive_multifield','tinybert':'tinybert_new_lexical100_cpu',
    'minilm':'minilm_new_lexical100_mps','minilm_hybrid':'minilm_new_hybrid100_mps',
    'current_hybrid_minilm':'minilm_current_hybrid100_mps','fusion':'fusion_new_lexical_minilm'}


class ExperimentWorker(NeuralWorker):
    def __init__(self,kind,device,batch_size=16):
        super().__init__();self.kind=kind;self.device=device;self.batch_size=batch_size

    def _start(self):
        process=self.state.get('process')
        revision=(file_signature([ROOT/'quality_model_worker.py',ROOT/'quality_cross_encoder.py']),self.kind,self.device,self.batch_size)
        if process is not None and process.poll() is None and self.state.get('revision')==revision:return process
        _stop(self.state);folder=ROOT.parent/'tmp/model-workers';folder.mkdir(parents=True,exist_ok=True)
        log=(folder/f'quality-{self.kind}-{id(self)}.log').open('a')
        try:
            process=subprocess.Popen([str(ROOT/'.venv-semantic/bin/python'),'-u',str(ROOT/'quality_model_worker.py'),
                '--kind',self.kind,'--device',self.device,'--batch-size',str(self.batch_size)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:log.close();raise
        self.state.update(process=process,log=log,revision=revision);return process


class QualitySearch:
    def __init__(self,minilm_batch_size=16):
        self.lexical=None;self.records=CorpusClient();self.dense=DatabaseNeural();self.control=None
        self.minilm=ExperimentWorker('minilm','mps',batch_size=minilm_batch_size);self.tinybert=ExperimentWorker('tinybert','cpu')
        report=json.loads((OUT/'lexical_summary.json').read_text())
        self.dataset=report['methods'][report['selected']]['dataset']

    def search(self,query,method='lexical',top_k=10):
        if method not in METHODS or not isinstance(query,str) or not query.strip():raise ValueError('Choose a valid method and query')
        if not 1<=top_k<=100:raise ValueError('Choose 1–100 results')
        tick=perf_counter()
        if method=='current_hybrid_minilm':
            if self.control is None:
                from streamlit_database_index_engine import DatabaseIndexSearch
                self.control=DatabaseIndexSearch()
            base=self.control.normal_search('hybrid',query,100)
            candidates=base['results'];pairs=[(d['document_id'],d['score']) for d in candidates]
        else:
            if self.lexical is None:self.lexical=joblib.load(OUT/'selected_lexical.joblib',mmap_mode='r')
            with self.records.snapshot() as version:
                if identity(version)!=self.dataset:raise ValueError('Database changed since experiment fitting')
                pairs=self.lexical.search(query,1000)
                if method=='minilm_hybrid':
                    dense=self.dense.semantic('trec',query,identity(version))
                    pairs=rrf([[d for d,s in pairs],[d for d,s in dense['rankings']]],k=60,top_k=100)
                else:pairs=pairs[:100]
                papers=self.records.request('fetch',ids=[d for d,s in pairs])
                candidates=[dict(p,rank=i,score=s) for i,((d,s),p) in enumerate(zip(pairs,papers),1)]
        retrieval_seconds=perf_counter()-tick
        if method=='lexical':ranked=candidates
        else:
            worker=self.tinybert if method=='tinybert' else self.minilm
            ranked=worker.rerank(query,candidates)['results'] if candidates else []
            if method=='fusion':
                lookup={d['document_id']:d for d in ranked}
                fused=rrf([[d for d,s in pairs],[d['document_id'] for d in ranked]],k=60,top_k=100)
                ranked=[dict(lookup[d],rank=i,score=s) for i,(d,s) in enumerate(fused,1)]
        return dict(query=query,method=method,results=ranked[:top_k],
            ranking_ids=[d['document_id'] for d in ranked],ranking_scores=[d['score'] for d in ranked],
            request_seconds=perf_counter()-tick,retrieval_and_lookup_seconds=retrieval_seconds,candidates=len(candidates))

    def close(self):
        self.records.close();self.dense.close();self.minilm.close();self.tinybert.close()
        if self.control is not None:self.control.close()
