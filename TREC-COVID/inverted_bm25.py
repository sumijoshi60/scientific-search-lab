"""Separate exact BM25 postings index derived from the saved original model."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tfidf_pipeline import PARAMETERS,select_scores
from exploratory_models import assemble
from semantic_core import ROOT,sha
from persistent_neural_client import file_signature

INDEX=ROOT/'data/index/bm25_inverted'
ARRAYS=('offsets.npy','rows.npy','frequencies.npy','impacts.npy','document_lengths.npy')

def index_signature(folder=INDEX):
    folder=Path(folder)
    return file_signature([Path(__file__),folder/'manifest.json',folder/'vocabulary.json',
        folder/'document_ids.json',*[folder/n for n in ARRAYS]])

def write_postings(original,folder):
    """Two passes over original term counts; never refit IDF or tokenize papers."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    bm25=original.bm25
    terms=list(bm25.idf);vocabulary={term:i for i,term in enumerate(terms)}
    counts=np.zeros(len(terms),dtype=np.int64)
    for document in bm25.doc_freqs:
        for term in document:counts[vocabulary[term]]+=1
    offsets=np.concatenate(([0],np.cumsum(counts,dtype=np.int64)))
    np.save(folder/'offsets.npy',offsets)
    rows=np.lib.format.open_memmap(folder/'rows.npy',mode='w+',dtype=np.int32,shape=(int(offsets[-1]),))
    frequencies=np.lib.format.open_memmap(folder/'frequencies.npy',mode='w+',dtype=np.int64,shape=rows.shape)
    cursor=offsets[:-1].copy()
    for row,document in enumerate(bm25.doc_freqs):
        for term,freq in document.items():
            column=vocabulary[term];position=cursor[column]
            rows[position]=row;frequencies[position]=freq;cursor[column]+=1
    assert np.array_equal(cursor,offsets[1:])
    lengths=np.asarray(bm25.doc_len);np.save(folder/'document_lengths.npy',lengths)
    impacts=np.lib.format.open_memmap(folder/'impacts.npy',mode='w+',dtype=np.float64,shape=rows.shape)
    for column,term in enumerate(terms):
        start,end=offsets[column:column+2];f=frequencies[start:end];r=rows[start:end]
        # Preserve rank_bm25's exact elementwise arithmetic and float64 values.
        impacts[start:end]=(bm25.idf[term] or 0)*(f*(bm25.k1+1)/
            (f+bm25.k1*(1-bm25.b+bm25.b*lengths[r]/bm25.avgdl)))
    for array in [rows,frequencies,impacts]:array.flush()
    (folder/'vocabulary.json').write_text(json.dumps(vocabulary,ensure_ascii=False)+'\n')
    (folder/'document_ids.json').write_text(json.dumps(original.ids)+'\n')
    return dict(documents=len(original.ids),terms=len(terms),postings=int(offsets[-1]),
        parameters=dict(k1=bm25.k1,b=bm25.b,epsilon=bm25.epsilon,average_document_length=bm25.avgdl),
        scoring='Original float64 per-term BM25 contributions, accumulated in original query-token order; duplicates retained',
        artifact_sha256={n:sha(folder/n) for n in [*ARRAYS,'vocabulary.json','document_ids.json']})

class InvertedBM25:
    def __init__(self,documents,folder=INDEX):
        self.folder=Path(folder);self.name='bm25_inverted';self.documents=documents
        manifest=json.loads((self.folder/'manifest.json').read_text())
        if manifest['source_sha256']!=sha(Path(__file__)):
            raise ValueError('Inverted-index implementation differs from its build')
        original=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())
        if manifest['original_model_sha256']!=original['model_sha256']:
            raise ValueError('Inverted index was derived from a different original model')
        for n,h in manifest['artifact_sha256'].items():
            if sha(self.folder/n)!=h:raise ValueError('Inverted-index checksum mismatch: '+n)
        self.ids=json.loads((self.folder/'document_ids.json').read_text())
        if self.ids!=[d['_id'] for d in documents] or len(set(self.ids))!=len(self.ids):
            raise ValueError('Inverted-index paper IDs are misaligned')
        self.vocabulary=json.loads((self.folder/'vocabulary.json').read_text())
        self.offsets=np.load(self.folder/'offsets.npy',mmap_mode='r')
        self.rows=np.load(self.folder/'rows.npy',mmap_mode='r')
        self.impacts=np.load(self.folder/'impacts.npy',mmap_mode='r')
        if self.offsets.shape!=(len(self.vocabulary)+1,) or self.offsets[-1]!=len(self.rows) or self.rows.shape!=self.impacts.shape:
            raise ValueError('Invalid postings array shapes')
        if not np.all(np.isfinite(self.impacts)) or np.any(self.rows<0) or np.any(self.rows>=len(self.ids)):
            raise ValueError('Invalid postings values')
        self.analyzer=TfidfVectorizer(**PARAMETERS).build_analyzer()

    def get_scores(self,tokens):
        scores=np.zeros(len(self.ids),dtype=np.float64)
        for token in tokens:
            column=self.vocabulary.get(token)
            if column is None:continue
            start,end=self.offsets[column:column+2]
            rows=self.rows[start:end]
            # Every posting list has unique rows; additions follow query order.
            scores[rows]+=self.impacts[start:end]
        return scores

    def search(self,query,top_k=100):
        if not isinstance(query,str):raise TypeError('Query must be text')
        if top_k<1:raise ValueError('top_k must be positive')
        return assemble(self,select_scores(self.get_scores(self.analyzer(query)),self.ids,top_k))
