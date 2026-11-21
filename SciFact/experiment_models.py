"""Isolated lexical experiments; no judgments or query splits enter model fitting."""

import heapq
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
import snowballstemmer

from build_tfidf import PARAMETERS, document_text


@lru_cache(maxsize=1)
def stemmer():
    return snowballstemmer.stemmer("english")


def stem_tokens(text):
    return stemmer().stemWords(re.findall(r"[^\W_]+", text.lower()))


def select_scores(scores, ids, top_k):
    if sparse.issparse(scores):
        scores = scores.tocoo()
        candidates = ((int(row), float(value)) for row, value in zip(scores.row, scores.data) if value > 0)
    else:
        candidates = ((int(row), float(scores[row])) for row in np.flatnonzero(scores > 0))
    return heapq.nsmallest(top_k, candidates, key=lambda pair: (-pair[1], ids[pair[0]]))


class ExperimentRanker:
    def __init__(self, documents, config):
        self.config = dict(config)
        self.ids = [doc["_id"] for doc in documents]
        self.documents = documents
        texts = [document_text(doc) for doc in documents]
        self.matrix = None
        self.vectorizer = None
        self.bm25 = None
        if config["kind"] == "bm25":
            self.analyzer = TfidfVectorizer(**PARAMETERS).build_analyzer()
            self.bm25 = BM25Okapi([self.analyzer(text) for text in texts], k1=config.get("k1", 1.5),
                                  b=config.get("b", .75), epsilon=config.get("epsilon", .25))
            self.score_kind = "BM25Okapi score; not cosine or probability"
        else:
            params = dict(PARAMETERS)
            for key in ("sublinear_tf", "analyzer", "ngram_range"):
                if key in config:
                    params[key] = tuple(config[key]) if key == "ngram_range" else config[key]
            if config.get("remove_stopwords"):
                params["stop_words"] = sorted(set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never", "without"})
            if config.get("stemming"):
                params.update(tokenizer=stem_tokens, token_pattern=None, lowercase=False)
            if config.get("analyzer") == "char_wb":
                params["token_pattern"] = None
            self.vectorizer = TfidfVectorizer(**params, dtype=np.float64)
            self.matrix = self.vectorizer.fit_transform(texts).tocsr()
            title_weight = config.get("title_weight", 1)
            if title_weight != 1:
                # IDF stays fitted on original papers; only document-side title TF changes.
                boosted = ["\n".join([doc["title"]] * title_weight + [doc["text"]]) for doc in documents]
                self.matrix = self.vectorizer.transform(boosted).tocsr()
            self.score_kind = "L2-normalized TF-IDF cosine; not probability"
            norms = np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel()
            if not np.all(np.isfinite(self.matrix.data)) or not np.allclose(norms, 1):
                raise ValueError("Invalid experiment matrix")

    def search(self, query, top_k=100):
        if self.bm25 is not None:
            scores = self.bm25.get_scores(self.analyzer(query))
        else:
            query_vector = self.vectorizer.transform([query])
            scores = self.matrix @ query_vector.T
        ranked = select_scores(scores, self.ids, top_k)
        # Same output assembly for every configuration, including baseline control.
        return [dict(rank=rank, document_id=self.ids[row], score=score,
                     title=self.documents[row]["title"], text=self.documents[row]["text"])
                for rank, (row, score) in enumerate(ranked, 1)]
