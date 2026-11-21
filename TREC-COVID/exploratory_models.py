"""Three predeclared exploratory variants; original indexes remain immutable."""
import numpy as np
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from tfidf_pipeline import PARAMETERS, TfidfPipeline, select_scores, stem_tokens
from sklearn.feature_extraction.text import TfidfVectorizer


class LogOnly(TfidfPipeline):
    def __init__(self, documents):
        self.name = "log_only"
        self.documents = documents
        self.ids = [d["_id"] for d in documents]
        params = dict(PARAMETERS, sublinear_tf=True)
        self.vectorizer = TfidfVectorizer(**params, dtype=np.float64)
        self.matrix = self.vectorizer.fit_transform(d["title"] + "\n" + d["text"] for d in documents).tocsr()
        self.validate()


class StopwordFiltered:
    def __init__(self, base):
        self.name = "stem_stopwords"
        self.documents, self.ids = base.documents, base.ids
        self.vectorizer = base.vectorizer
        self.removed_stems = sorted(set(stem_tokens(" ".join(sorted(ENGLISH_STOP_WORDS)))) - set(stem_tokens("no not nor never without")))
        removed = set(self.removed_stems)
        terms = self.vectorizer.get_feature_names_out()
        self.keep = np.array([term not in removed for term in terms], dtype=bool)
        masked = base.matrix.multiply(self.keep).tocsr()
        masked.eliminate_zeros()
        self.matrix = normalize(masked, norm="l2", copy=False)
        self.validate()

    def validate(self):
        if self.ids != [d["_id"] for d in self.documents] or not sparse.isspmatrix_csr(self.matrix):
            raise ValueError("Filtered model row/ID mismatch")
        norms = np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel()
        nonzero = np.diff(self.matrix.indptr) > 0
        if not np.allclose(norms[nonzero], 1) or np.any(norms[~nonzero] != 0):
            raise ValueError("Filtered row norm mismatch")

    def search(self, query, top_k=100):
        vector = self.vectorizer.transform([query]).multiply(self.keep).tocsr()
        vector.eliminate_zeros()
        vector = normalize(vector, copy=False)
        ranked = select_scores(self.matrix @ vector.T, self.ids, top_k)
        return assemble(self, ranked)


class BM25Ranker:
    def __init__(self, documents):
        self.name = "bm25"
        self.documents = documents
        self.ids = [d["_id"] for d in documents]
        self.analyzer = TfidfVectorizer(**PARAMETERS).build_analyzer()
        # BM25._initialize accepts an iterable. Streaming avoids a second corpus-wide token list.
        self.bm25 = BM25Okapi((self.analyzer(d["title"] + "\n" + d["text"]) for d in documents), k1=1.5, b=.75, epsilon=.25)

    def search(self, query, top_k=100):
        ranked = select_scores(self.bm25.get_scores(self.analyzer(query)), self.ids, top_k)
        return assemble(self, ranked)


def assemble(model, ranked):
    return [dict(rank=i, document_id=model.ids[row], score=score,
                 title=model.documents[row]["title"], text=model.documents[row]["text"])
            for i, (row, score) in enumerate(ranked, 1)]
