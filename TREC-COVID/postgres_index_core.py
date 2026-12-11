"""BM25 loader for indexes rebuilt directly from PostgreSQL."""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from postgres_dataset import BUILT
from postgres_index_assets import bundle,signature,verify,load_dense
from inverted_bm25 import InvertedBM25
from tfidf_pipeline import PARAMETERS,select_scores


class PostgresBM25(InvertedBM25):
    def __init__(self,expected):
        spec=verify('bm25',expected);folder=BUILT/'bm25'
        self.ids=json.loads((folder/'document_ids.json').read_text());self.documents=None
        self.vocabulary=json.loads((folder/'vocabulary.json').read_text())
        self.offsets=np.load(folder/'offsets.npy',mmap_mode='r')
        self.rows=np.load(folder/'rows.npy',mmap_mode='r')
        self.impacts=np.load(folder/'impacts.npy',mmap_mode='r')
        if len(self.ids)!=spec['dataset']['documents'] or len(set(self.ids))!=len(self.ids):raise ValueError('Invalid DB BM25 IDs')
        if self.offsets.shape!=(len(self.vocabulary)+1,) or self.offsets[-1]!=len(self.rows) or self.rows.shape!=self.impacts.shape:
            raise ValueError('Invalid DB postings dimensions')
        if np.any(self.rows<0) or np.any(self.rows>=len(self.ids)) or not np.all(np.isfinite(self.impacts)):
            raise ValueError('Invalid DB postings values')
        self.analyzer=TfidfVectorizer(**PARAMETERS).build_analyzer()

    def search(self,query,top_k=100):
        return [dict(rank=i,document_id=self.ids[row],score=s) for i,(row,s) in
                enumerate(select_scores(self.get_scores(self.analyzer(query)),self.ids,top_k),1)]


