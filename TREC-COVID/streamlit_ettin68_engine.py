"""Lazy68M options layered over the preserved32M and legacy UI engines."""
from time import perf_counter

from ettin68_quality_search import Ettin68QualitySearch
from ettin_quality_search import ROOT
from ettin_rank_fusion import apply_ettin_fusion
from persistent_neural_client import file_signature
from streamlit_ettin_engine import EttinStreamlitSearch,LABELS as PREVIOUS_LABELS
from streamlit_ettin_engine import WARM_METHODS as PREVIOUS_WARM,ETTIN_METHODS as ETTIN32_METHODS
from streamlit_warm_engine import LOAD_QUERY,PRACTICE_QUERY

ETTIN68_METHODS = {'ettin68','ettin68_fusion75'}
ETTIN_METHODS = ETTIN32_METHODS | ETTIN68_METHODS
LABELS = dict(PREVIOUS_LABELS)
LABELS.update({'Ettin-68M':'ettin68',
               'Ettin-68M + BM25 fusion (75% / 25%)':'ettin68_fusion75'})
WARM_METHODS = PREVIOUS_WARM | ETTIN68_METHODS


class Ettin68StreamlitSearch(EttinStreamlitSearch):
    def __init__(self):
        super().__init__()
        self.ettin68_engine = None
        self.ettin68_assets = None
        self.ettin68_ready = None

    def _ensure_ettin68(self):
        assets = file_signature([ROOT/n for n in [
            'ettin68_reranker.py','ettin68_model_worker.py','ettin68_quality_search.py',
            'ettin_quality_search.py','ettin_rank_fusion.py','quality_experiment_search.py',
            'weighted_quality_fusion.py','resource_pilots/ettin68/model_manifest.json',
            'results/ndcg_improvement/selected_lexical.joblib',
            'results/ndcg_improvement/lexical_summary.json']])
        if self.ettin68_engine is None or assets!=self.ettin68_assets:
            if self.ettin68_engine is not None:
                self.ettin68_engine.close()
            self.ettin68_engine = Ettin68QualitySearch()
            self.ettin68_assets = assets
            self.ettin68_ready = None

    def _ready68_key(self):
        worker = self.ettin68_engine.worker
        process = worker.state.get('process')
        if process is None or process.poll() is not None:
            return None
        return (self.ettin68_assets,process.pid,worker.state.get('revision'))

    def _ettin68_search(self,name,query,top_k,compare):
        if not isinstance(query,str) or not query.strip():
            raise ValueError('Enter a scientific query')
        if not isinstance(top_k,int) or not 1<=top_k<=100:
            raise ValueError('Choose 1–100 results')
        started = perf_counter()
        with self.lock:
            self._ensure_ettin68()
            base = self.ettin68_engine.search(query.strip(),100)
            versions = {'ettin68':dict(results=self._papers(base['results'][:top_k]),
                                      score_label='Ettin-68M relevance logit')}
            if name=='ettin68_fusion75' or compare:
                fused = apply_ettin_fusion(base,75,top_k)
                versions['ettin68_fusion75'] = dict(results=self._papers(fused['results']),
                                                    score_label='Weighted RRF score')
            result = dict(query=base['query'],model=name,**versions[name],
                comparison_requested=compare,experimental=True,candidate_count=base['candidates'],
                paper_store='postgres',index_source='postgres',bm25_backend='multifield',
                latency_seconds=base['request_seconds'],rerank_latency_seconds=base['reranking_seconds'])
            if compare:
                result['comparisons'] = versions
            result['request_latency_seconds'] = perf_counter()-started
            return result

    def normal_search(self,name,query,top_k=10,use_inverted=True,use_postgres=True):
        if name not in ETTIN68_METHODS:
            return super().normal_search(name,query,top_k,use_inverted,use_postgres)
        return self._ettin68_search(name,query,top_k,False)

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if name not in ETTIN68_METHODS:
            return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
        if top_k not in (5,10,20):
            raise ValueError('Choose 5, 10 or 20 results')
        if not isinstance(compare_versions,bool):
            raise ValueError('Comparison option must be true or false')
        return self._ettin68_search(name,query,top_k,compare_versions)

    def prepare(self,name,use_inverted=True,use_postgres=True):
        if name not in ETTIN68_METHODS:
            return super().prepare(name,use_inverted,use_postgres)
        with self.lock:
            self._ensure_ettin68()
            key = self._ready68_key()
            if key is not None and self.ettin68_ready is not None and self.ettin68_ready[0]==key:
                return dict(self.ettin68_ready[1],method=name,performed=False)
            started = perf_counter()
            tick = perf_counter()
            self._ettin68_search('ettin68',LOAD_QUERY,10,False)
            load = perf_counter()-tick
            tick = perf_counter()
            self._ettin68_search('ettin68',PRACTICE_QUERY,10,False)
            warm = perf_counter()-tick
            key = self._ready68_key()
            if key is None:
                raise ValueError('Ettin-68M worker stopped during preparation')
            report = dict(status='ready',load_and_first_pass_seconds=load,extra_warmup_seconds=warm,
                preparation_seconds=perf_counter()-started,internal_requests=2,
                practice_results_discarded=True,index_source='postgres')
            self.ettin68_ready = (key,report)
            return dict(report,method=name,performed=True)

    def close(self):
        if self.ettin68_engine is not None:
            self.ettin68_engine.close()
        super().close()
