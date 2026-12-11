"""Separate positive-IDF BM25 experiments; no changes to the existing rankers."""
from functools import lru_cache
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
import snowballstemmer

STOP=frozenset(ENGLISH_STOP_WORDS)-{'no','not','nor','never','without'}
STEMMER=snowballstemmer.stemmer('english')


@lru_cache(maxsize=250000)
def stem(word):return STEMMER.stemWord(word)


def analyze(text):return [stem(t) for t in re.findall(r'[^\W_]+',text.lower()) if t not in STOP]


def fit_counts(texts):
    vectorizer=CountVectorizer(analyzer=analyze,dtype=np.int32)
    counts=vectorizer.fit_transform(texts).tocsc()
    lengths=np.asarray(counts.sum(axis=1),dtype=np.float64).ravel()
    return vectorizer,counts,lengths


class Field:
    def __init__(self,vectorizer,counts,lengths,k1,b):
        self.vectorizer=vectorizer;self.weights=counts.astype(np.float64,copy=True)
        nonempty=lengths>0;n=int(nonempty.sum());average=float(lengths[nonempty].mean())
        df=np.diff(counts.indptr)
        idf=np.log1p((n-df+.5)/(df+.5))
        row_factor=k1*(1-b+b*lengths/average)
        # Operate on columns without retaining a large dense document/term matrix.
        for col in range(counts.shape[1]):
            start,end=counts.indptr[col:col+2];frequency=counts.data[start:end]
            self.weights.data[start:end]=idf[col]*frequency*(k1+1)/(frequency+row_factor[counts.indices[start:end]])
        self.documents=len(lengths);self.parameters=dict(k1=k1,b=b,nonempty_documents=n,average_length=average)

    def scores(self,query):
        q=self.vectorizer.transform([query]).tocoo()
        scores=np.zeros(self.documents,dtype=np.float64)
        for col,count in zip(q.col,q.data):
            start,end=self.weights.indptr[col:col+2]
            scores[self.weights.indices[start:end]]+=self.weights.data[start:end]*count
        return scores


class FieldSearch:
    def __init__(self,ids,fields):self.ids=ids;self.fields=fields

    def search(self,query,top_k=1000):
        scores=sum((weight*field.scores(query) for weight,field in self.fields),np.zeros(len(self.ids)))
        valid=np.flatnonzero(scores>0)
        selected=valid[np.lexsort((np.asarray(self.ids)[valid],-scores[valid]))[:top_k]]
        return [(self.ids[i],float(scores[i])) for i in selected]
