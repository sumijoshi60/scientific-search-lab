"""Fixed SciFact TF-IDF configurations, with explicit empty-document support."""

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "SciFact"))
from build_tfidf import PARAMETERS
from experiment_models import select_scores, stem_tokens


class TfidfPipeline:
    def __init__(self, documents, name):
        if name not in ("baseline", "improved"):
            raise ValueError("Only the two fixed configurations are allowed")
        self.name = name
        self.documents = documents
        self.ids = [d["_id"] for d in documents]
        if (not self.ids or len(set(self.ids)) != len(self.ids)
                or any(not isinstance(i, str) or not i.strip() for i in self.ids)):
            raise ValueError("Unique nonempty string document IDs required")
        texts = []
        for doc in documents:
            title, text = doc.get("title"), doc.get("text")
            if any(v is not None and not isinstance(v, str) for v in (title, text)):
                raise ValueError("Document text must be a string or missing")
            texts.append((title or "") + "\n" + (text or ""))
        params = dict(PARAMETERS)
        if name == "improved":
            params.update(sublinear_tf=True, tokenizer=stem_tokens, token_pattern=None, lowercase=False)
        self.vectorizer = TfidfVectorizer(**params, dtype=np.float64)
        self.matrix = self.vectorizer.fit_transform(texts).tocsr()
        self.validate()

    def validate(self):
        if (not sparse.isspmatrix_csr(self.matrix)
                or self.matrix.shape != (len(self.ids), len(self.vectorizer.vocabulary_))
                or self.ids != [d["_id"] for d in self.documents]
                or not np.all(np.isfinite(self.matrix.data)) or np.any(self.matrix.data <= 0)):
            raise ValueError("Invalid sparse matrix or paper-ID alignment")
        norms = np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel()
        nonempty = np.diff(self.matrix.indptr) > 0
        if not np.allclose(norms[nonempty], 1) or not np.all(norms[~nonempty] == 0):
            raise ValueError("Nonempty rows must have unit norm; empty rows must be zero")

    def search(self, query, top_k=100):
        if not isinstance(query, str):
            raise TypeError("Query must be text")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_vector = self.vectorizer.transform([query])
        ranked = select_scores(self.matrix @ query_vector.T, self.ids, top_k)
        return [dict(rank=i, document_id=self.ids[row], score=score,
                     title=self.documents[row].get("title") or "", text=self.documents[row].get("text") or "")
                for i, (row, score) in enumerate(ranked, 1)]
