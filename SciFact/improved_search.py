"""Load the evaluated candidate alongside the unchanged original search engine."""

import hashlib
import json
from time import perf_counter

import joblib

from search import ROOT


class ImprovedSearchEngine:
    def __init__(self):
        folder = ROOT / "results" / "experiments" / "tfidf_log_stemming"
        summary = json.loads((folder / "summary.json").read_text())
        path = folder / "model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary["output_sha256"]["model.joblib"]:
            raise ValueError("Improved model changed; restore the saved experiment model.")
        corpus = ROOT / "data" / "raw" / "corpus.parquet"
        if hashlib.sha256(corpus.read_bytes()).hexdigest() != summary["source_hashes"]["corpus"]:
            raise ValueError("Corpus no longer matches the evaluated improved model.")
        self.model = joblib.load(path)
        if (self.model.config != summary["config"] or self.model.config["name"] != "tfidf_log_stemming"
                or self.model.matrix.shape[0] != 5183 or len(set(self.model.ids)) != 5183):
            raise ValueError("Unexpected improved model configuration or document IDs.")

    def search(self, query, top_k=5):
        if not isinstance(query, str):
            raise TypeError("query must be text")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        started = perf_counter()
        results = self.model.search(query, top_k)
        return dict(query=query, results=results, returned=len(results), requested_top_k=top_k,
                    status="ok" if results else "no_matching_terms", latency_seconds=perf_counter() - started,
                    model="tfidf_log_stemming", judgments_used_for_ranking=False)
