"""Separate Rocchio variant: filtered feedback, beta 0.2, immutable baseline."""

import argparse
import heapq
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from evaluation_support import ROOT, sha
from rocchio import RocchioRanker, load_rocchio
from tfidf_pipeline import select_scores


class FilteredRocchioRanker(RocchioRanker):
    def __init__(self, base, feedback_documents=5, expansion_terms=20,
                 alpha=1.0, beta=0.2, stop_words=None):
        super().__init__(base, feedback_documents, expansion_terms, alpha, beta)
        self.stop_words = frozenset(ENGLISH_STOP_WORDS if stop_words is None else stop_words)

    def blocked(self, term):
        return term in self.stop_words or len(term) <= 1

    def expand(self, query):
        if not isinstance(query, str):
            raise TypeError("Query must be text")
        started = perf_counter()
        original = self.base.vectorizer.transform([query]).tocsr()
        trace = dict(query=query, original_features=int(original.nnz), feedback_documents=[],
                     added_terms=[], filtered_feedback_terms=[], status="no_known_query_terms",
                     settings=dict(feedback_documents=self.feedback_documents,
                                   expansion_terms=self.expansion_terms, alpha=self.alpha,
                                   beta=self.beta, gamma=0,
                                   filter="frozen English stop words and terms of length <=1; feedback only"))
        if original.nnz == 0:
            trace.update(first_pass_seconds=perf_counter()-started, feedback_seconds=0.0)
            return original, trace
        first = select_scores(self.base.matrix @ original.T, self.base.ids, self.feedback_documents)
        trace["first_pass_seconds"] = perf_counter()-started
        trace["feedback_documents"] = [dict(rank=i, document_id=self.base.ids[row], first_pass_cosine=score)
                                       for i, (row, score) in enumerate(first, 1)]
        tick = perf_counter()
        if not first or self.beta == 0:
            trace.update(status="no_feedback_results" if not first else "feedback_disabled",
                         feedback_seconds=perf_counter()-tick)
            return original, trace
        selected = self.base.matrix[[row for row, _ in first]]
        averaging = sparse.csr_matrix(np.full((1, len(first)), 1.0/len(first)))
        centroid = (averaging @ selected).tocsr()
        allowed = []
        for col, weight in zip(centroid.indices, centroid.data):
            col, weight = int(col), float(weight)
            if self.blocked(str(self.terms[col])):
                trace["filtered_feedback_terms"].append(str(self.terms[col]))
            elif weight > 0:
                allowed.append((col, weight))
        original_cols = set(map(int, original.indices))
        extra = heapq.nsmallest(self.expansion_terms,
                               (p for p in allowed if p[0] not in original_cols),
                               key=lambda p: (-p[1], str(self.terms[p[0]])))
        kept_cols = original_cols | {col for col, _ in extra}
        kept = [(col, weight) for col, weight in allowed if col in kept_cols]
        feedback = sparse.csr_matrix(([w for _, w in kept],
                                     ([0]*len(kept), [c for c, _ in kept])), shape=original.shape)
        expanded = (self.alpha*original + self.beta*feedback).tocsr()
        expanded.eliminate_zeros()
        if expanded.nnz == 0 or not np.all(np.isfinite(expanded.data)):
            trace.update(status="invalid_feedback_fallback", feedback_seconds=perf_counter()-tick)
            return original, trace
        expanded = normalize(expanded, norm="l2", copy=False)
        trace.update(status="expanded_or_reweighted", expanded_features=int(expanded.nnz),
                     added_terms=[dict(term=str(self.terms[col]), mean_feedback_weight=weight,
                                       unnormalized_added_weight=self.beta*weight,
                                       normalized_query_weight=float(expanded[0, col])) for col, weight in extra],
                     original_query_weights={str(self.terms[col]): float(weight)
                                             for col, weight in zip(original.indices, original.data)},
                     feedback_seconds=perf_counter()-tick)
        return expanded, trace


def load_filtered(spec_path=None):
    path = Path(spec_path) if spec_path else ROOT/"results/rocchio_filtered/model_spec.json"
    spec = json.loads(path.read_text())
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT.parent/name) != expected:
            raise ValueError("Filtered Rocchio source version changed")
    stop_path = path.parent/spec["stop_words_file"]
    if sha(stop_path) != spec["stop_words_sha256"]:
        raise ValueError("Frozen stop-word list changed")
    original_path = ROOT/"results/rocchio/model_spec.json"
    if sha(original_path) != spec["original_spec_sha256"]:
        raise ValueError("Original Rocchio specification changed")
    original = load_rocchio(original_path)
    return FilteredRocchioRanker(original.base, **spec["parameters"],
                                stop_words=json.loads(stop_path.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    rows, trace = load_filtered().search_with_trace(args.query, args.top_k)
    print(json.dumps(dict(exploratory=True, results=rows, trace=trace), indent=2))
