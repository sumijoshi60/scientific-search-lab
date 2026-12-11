"""One-time preparation of selected normal-search resources, without training."""
from pathlib import Path
from time import perf_counter

import persistent_neural_client as client
from persistent_neural_client import file_signature
from semantic_core import ROOT
from semantic_streamlit import semantic_signature
from tinybert_streamlit import tinybert_signature
from inverted_bm25 import index_signature
from streamlit_inverted_engine import InvertedSearch

WARM_METHODS={'bm25','semantic','hybrid','tinybert'}
LOAD_QUERY='coronavirus treatment and patient outcomes'
PRACTICE_QUERY='coronavirus origins and initial symptoms'

class WarmSearch(InvertedSearch):
    def __init__(self):
        super().__init__()
        self.prepared={}

    def _clear_practice_results(self):
        self.semantic_cache_key=self.semantic_cache=None
        self.normal_tinybert_key=self.normal_tinybert_result=None
        self.normal_backend_key=None

    def _readiness_key(self,name,use_inverted):
        parts=[name]
        if name in {'bm25','hybrid','tinybert'}:
            if use_inverted:parts.append(('inverted',index_signature()))
            else:parts.append(('original',file_signature([
                ROOT/'results/exploratory/bm25/model.joblib',ROOT/'results/exploratory/bm25/summary.json',ROOT/'data/raw/corpus.jsonl'])))
        if name in {'semantic','hybrid','tinybert'}:
            process=self.neural.state.get('process')
            revision=file_signature([Path(client.__file__),ROOT/'persistent_neural_worker.py'])
            if process is None or process.poll() is not None or self.neural.state.get('revision')!=revision:return None
            parts.extend([process.pid,revision,semantic_signature()])
        if name=='tinybert':parts.append(tinybert_signature())
        return tuple(parts)

    def prepare(self,name,use_inverted=True):
        if name not in WARM_METHODS:raise ValueError('This method uses its existing first-use loading path')
        if not isinstance(use_inverted,bool):raise ValueError('Index option must be true or false')
        with self.lock:
            started=perf_counter()
            slot=(name,use_inverted if name!='semantic' else None)
            key=self._readiness_key(name,use_inverted)
            prior=self.prepared.get(slot)
            if key is not None and prior is not None and prior[0]==key:
                return dict(prior[1],performed=False)
            self.prepared.pop(slot,None)
            self._clear_practice_results()
            try:
                tick=perf_counter()
                super().normal_search(name,LOAD_QUERY,100,use_inverted=use_inverted)
                load_seconds=perf_counter()-tick
                tick=perf_counter()
                super().normal_search(name,PRACTICE_QUERY,100,use_inverted=use_inverted)
                warmup_seconds=perf_counter()-tick
            finally:
                # Never serve an internal practice ranking as a user's cached result.
                # Keep models/indexes and the separate Compare cache intact.
                self._clear_practice_results()
            key=self._readiness_key(name,use_inverted)
            if key is None:raise ValueError('Search worker stopped during preparation; retry preparation')
            report=dict(method=name,status='ready',load_and_first_pass_seconds=load_seconds,
                extra_warmup_seconds=warmup_seconds,preparation_seconds=perf_counter()-started,
                internal_requests=2,practice_results_discarded=True)
            self.prepared[slot]=(key,report)
            return dict(report,performed=True)
