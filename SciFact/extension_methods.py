"""SciFact adapters around the unchanged TREC optional-extension recipes."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent
TREC=WORKSPACE/'TREC-COVID'
OUT=ROOT/'results/optional_extensions_dev'
sys.path.append(str(TREC))


def verify_sources():
    from semantic_core import sha
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,h in protocol['source_sha256'].items():
        if sha(WORKSPACE/name)!=h:raise ValueError('Frozen extension implementation changed')
    for name,h in protocol['input_sha256'].items():
        if sha(WORKSPACE/name)!=h:raise ValueError('Frozen development input changed')
    return protocol


def load_lexical(name):
    import joblib
    from semantic_core import sha
    # Ensure SciFact's original class remains available during deserialization.
    import experiment_models
    folder=ROOT/'results/experiments'/name
    spec=json.loads((folder/'summary.json').read_text())
    if sha(folder/'model.joblib')!=spec['output_sha256']['model.joblib']:
        raise ValueError('Existing SciFact model changed')
    model=joblib.load(folder/'model.joblib')
    if len(set(model.ids))!=5183 or model.ids!=[d['_id'] for d in model.documents]:
        raise ValueError('SciFact corpus/ID alignment changed')
    return model


def rows_from_pairs(pairs,papers):
    return [dict(rank=i,document_id=d,score=float(s),title=papers[d]['title'],text=papers[d]['text'])
            for i,(d,s) in enumerate(pairs,1)]


def bm25_feedback(bm25,tfidf,query,top_k=100):
    from bm25_rocchio import feedback_weights,weighted_search
    stop=set(json.loads((OUT/'stop_words.json').read_text()))
    first=bm25.search(query,5)
    trace=feedback_weights(tfidf,query,[d['document_id'] for d in first],stop,expansion_terms=20,beta=.2)
    return weighted_search(bm25,query,trace,top_k),trace


def semantic_live(query):
    from semantic_encoder import Encoder
    from semantic_core import dense_rank,sha
    verify_sources()
    spec=json.loads((OUT/'dense_index.json').read_text())
    for name,h in spec['artifact_sha256'].items():
        if sha(OUT/name)!=h:raise ValueError('SciFact semantic index changed')
    ids=json.loads((OUT/'document_ids.json').read_text())
    matrix=np.load(OUT/'document_embeddings.npy',mmap_mode='r')
    vector,_=Encoder().encode([query],query=True)
    return dense_rank(matrix,vector[0],ids,1000)
