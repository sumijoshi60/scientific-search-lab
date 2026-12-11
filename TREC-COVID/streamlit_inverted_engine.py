"""Optional fast BM25 for normal search; original comparison path is preserved."""
from time import perf_counter
from streamlit_search_modes import SearchModes
from inverted_bm25 import InvertedBM25,index_signature

SUPPORTED={'bm25','hybrid','tinybert'}

class InvertedSearch(SearchModes):
    def __init__(self):
        super().__init__()
        self.index_active=False
        self.indexed_model=None
        self.indexed_signature=None
        self.normal_backend_key=None

    def _load(self,name):
        if name!='bm25' or not self.index_active:return super()._load(name)
        self._verify_core()
        signature=index_signature()
        if signature!=self.indexed_signature:
            self._records()  # Validate/load the unchanged full corpus once.
            self.indexed_model=InvertedBM25(self.documents)
            self.indexed_signature=signature
            self.model_loads['bm25_inverted']=self.model_loads.get('bm25_inverted',0)+1
        self.model=self.indexed_model
        self.loaded_name='bm25_inverted'

    def normal_search(self,name,query,top_k=10,use_inverted=True):
        if not isinstance(use_inverted,bool):raise ValueError('Index option must be true or false')
        started=perf_counter()
        with self.lock:
            previous=self.index_active
            self.index_active=use_inverted and name in SUPPORTED
            try:
                if name=='tinybert':
                    key=(self.index_active,index_signature() if self.index_active else None)
                    if key!=self.normal_backend_key:
                        self.normal_tinybert_key=None
                        self.normal_backend_key=key
                result=super().normal_search(name,query,top_k)
                result['bm25_backend']=('inverted' if self.index_active else 'original') if name in SUPPORTED else None
                result['request_latency_seconds']=perf_counter()-started
                return result
            finally:self.index_active=previous

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True):
        if top_k not in (5,10,20):raise ValueError('Choose 5, 10 or 20 results')
        if not isinstance(compare_versions,bool):raise ValueError('Comparison option must be true or false')
        if not isinstance(use_inverted,bool):raise ValueError('Index option must be true or false')
        if not compare_versions:return self.normal_search(name,query,top_k,use_inverted)
        with self.lock:
            previous=self.index_active;self.index_active=False
            try:
                result=super().search(name,query,top_k,compare_versions=True)
                result['bm25_backend']='original' if name in SUPPORTED else None
                return result
            finally:self.index_active=previous
