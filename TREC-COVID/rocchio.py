"""Sparse positive-only Rocchio pseudo-feedback over an immutable TF-IDF index."""

import argparse
import heapq
import json
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from evaluation_support import ROOT, sha
from tfidf_pipeline import select_scores


class RocchioRanker:
    def __init__(self, base, feedback_documents=5, expansion_terms=20, alpha=1.0, beta=0.5):
        if (not isinstance(feedback_documents, int) or feedback_documents < 1
                or not isinstance(expansion_terms, int) or expansion_terms < 0
                or not math.isfinite(alpha) or alpha <= 0
                or not math.isfinite(beta) or beta < 0):
            raise ValueError("Require positive feedback count/alpha and nonnegative term count/beta")
        self.base = base
        self.feedback_documents, self.expansion_terms = feedback_documents, expansion_terms
        self.alpha, self.beta = float(alpha), float(beta)
        self.terms = base.vectorizer.get_feature_names_out()

    def expand(self, query):
        """No qrels/labels enter this API. The first-pass scores select feedback."""
        if not isinstance(query, str):
            raise TypeError("Query must be text")
        started = perf_counter()
        original = self.base.vectorizer.transform([query]).tocsr()
        trace = dict(query=query, original_features=int(original.nnz), feedback_documents=[], added_terms=[],
                     status="no_known_query_terms", settings=dict(feedback_documents=self.feedback_documents,
                     expansion_terms=self.expansion_terms, alpha=self.alpha, beta=self.beta, gamma=0))
        if original.nnz == 0:
            trace["first_pass_seconds"] = perf_counter() - started
            trace["feedback_seconds"] = 0.0
            return original, trace
        first = select_scores(self.base.matrix @ original.T, self.base.ids, self.feedback_documents)
        trace["first_pass_seconds"] = perf_counter() - started
        trace["feedback_documents"] = [dict(rank=i, document_id=self.base.ids[row], first_pass_cosine=score)
                                       for i, (row, score) in enumerate(first, 1)]
        tick = perf_counter()
        if not first or self.beta == 0:
            trace["status"] = "no_feedback_results" if not first else "feedback_disabled"
            trace["feedback_seconds"] = perf_counter() - tick
            return original, trace
        selected = self.base.matrix[[row for row, _ in first]]
        # A sparse 1 x k averaging row times k x vocabulary rows: no dense mean.
        averaging = sparse.csr_matrix(np.full((1, len(first)), 1.0 / len(first)))
        centroid = (averaging @ selected).tocsr()
        original_cols = set(map(int, original.indices))
        extra = heapq.nsmallest(self.expansion_terms,
                ((int(col), float(weight)) for col, weight in zip(centroid.indices, centroid.data)
                 if int(col) not in original_cols and weight > 0),
                key=lambda pair: (-pair[1], str(self.terms[pair[0]])))
        kept_cols = original_cols | {col for col, _ in extra}
        kept = [(int(col), float(weight)) for col, weight in zip(centroid.indices, centroid.data)
                if int(col) in kept_cols and weight > 0]
        feedback = sparse.csr_matrix(([weight for _, weight in kept],
                                      ([0] * len(kept), [col for col, _ in kept])), shape=original.shape)
        expanded = (self.alpha * original + self.beta * feedback).tocsr()
        expanded.eliminate_zeros()
        if expanded.nnz == 0 or not np.all(np.isfinite(expanded.data)):
            trace["status"] = "invalid_feedback_fallback"
            trace["feedback_seconds"] = perf_counter() - tick
            return original, trace
        expanded = normalize(expanded, norm="l2", copy=False)
        trace["status"] = "expanded_or_reweighted"
        trace["expanded_features"] = int(expanded.nnz)
        trace["added_terms"] = [dict(term=str(self.terms[col]), mean_feedback_weight=weight,
                                     unnormalized_added_weight=self.beta * weight,
                                     normalized_query_weight=float(expanded[0, col])) for col, weight in extra]
        trace["original_query_weights"] = {str(self.terms[col]): float(weight) for col, weight in zip(original.indices, original.data)}
        trace["feedback_seconds"] = perf_counter() - tick
        return expanded, trace

    def search_with_trace(self, query, top_k=100):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        started = perf_counter()
        vector, trace = self.expand(query)
        tick = perf_counter()
        ranked = select_scores(self.base.matrix @ vector.T, self.base.ids, top_k)
        results = [dict(rank=i, document_id=self.base.ids[row], score=score,
                        title=self.base.documents[row].get("title") or "", text=self.base.documents[row].get("text") or "")
                   for i, (row, score) in enumerate(ranked, 1)]
        trace["second_pass_seconds"] = perf_counter() - tick
        trace["retrieval_seconds"] = perf_counter() - started
        return results, trace

    def search(self, query, top_k=100):
        return self.search_with_trace(query, top_k)[0]


def load_rocchio(spec_path=None):
    path = Path(spec_path) if spec_path else ROOT / "results/rocchio/model_spec.json"
    spec = json.loads(path.read_text())
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT.parent / name) != expected:
            raise ValueError("Rocchio source version changed")
    model_path = ROOT / spec["base_model"]
    if sha(model_path) != spec["base_model_sha256"]:
        raise ValueError("Frozen original TF-IDF model changed")
    if sha(ROOT / "data/raw/corpus.jsonl") != spec["corpus_sha256"]:
        raise ValueError("Corpus changed")
    base = joblib.load(model_path)
    base.validate()
    return RocchioRanker(base, **spec["parameters"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    ranker = load_rocchio()
    rows, trace = ranker.search_with_trace(args.query.strip(), args.top_k)
    print(json.dumps(dict(exploratory=True, results=rows, trace=trace), indent=2, ensure_ascii=False))
