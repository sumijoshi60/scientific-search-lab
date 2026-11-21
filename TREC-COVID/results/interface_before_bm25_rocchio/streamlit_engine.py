"""Single-model, verified loader for the local TREC-COVID interface."""

import gc
import hashlib
import json
import threading
from pathlib import Path
from time import perf_counter

import joblib

import tfidf_pipeline  # Make saved pipeline classes and shared source available.
import exploratory_models
from rocchio import RocchioRanker, load_rocchio
from rocchio_filtered import load_filtered


ROOT = Path(__file__).resolve().parent
LABELS = {
    "Original TF-IDF": "baseline",
    "Original TF-IDF + Rocchio — exploratory": "rocchio",
    "Filtered Rocchio — compare all three": "rocchio_filtered",
    "BM25 — exploratory": "bm25",
    "Log TF + stemming (selected on SciFact)": "improved",
    "Log TF + stemming + stop-word filtering — exploratory": "stem_stopwords",
    "Log TF only — exploratory": "log_only",
}
EXPLORATORY = {"bm25", "stem_stopwords", "log_only", "rocchio", "rocchio_filtered"}
ROCCHIO_MODELS = {"rocchio", "rocchio_filtered"}


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


class SingleModelSearch:
    def __init__(self):
        self.model = None
        self.loaded_name = None
        self.fingerprint = None
        self.lock = threading.RLock()

    def _load(self, name):
        if name not in set(LABELS.values()):
            raise ValueError("Unknown search version")
        if name in ROCCHIO_MODELS:
            record = ROOT / "results" / name / "model_spec.json"
            config = json.loads(record.read_text())
            folder = (ROOT / config["base_model"]).parent
            expected = config["base_model_sha256"]
        elif name in ("baseline", "improved"):
            folder = ROOT / "data/index" / name
            record = folder / "build_config.json"
            config = json.loads(record.read_text())
            expected = config["artifact_sha256"]["model.joblib"]
        else:
            folder = ROOT / "results/exploratory" / name
            record = folder / "summary.json"
            config = json.loads(record.read_text())
            expected = config["model_sha256"]
        path = folder / "model.joblib"
        corpus = ROOT / "data/raw/corpus.jsonl"
        fingerprint = (name, sha(record), path.stat().st_size, path.stat().st_mtime_ns,
                       corpus.stat().st_size, corpus.stat().st_mtime_ns)
        if self.model is not None and fingerprint == self.fingerprint:
            return
        # Release the previous model before deserializing the next large object.
        self.model = None
        self.loaded_name = self.fingerprint = None
        gc.collect()
        if sha(path) != expected:
            raise ValueError("Saved model checksum mismatch. Restore the evaluated model.")
        manifest = json.loads((ROOT / "results/download_manifest.json").read_text())
        corpus_hash = next(r["sha256"] for r in manifest["archive_members"]
                           if r["local_path"] == "data/raw/corpus.jsonl")
        if sha(corpus) != corpus_hash:
            raise ValueError("Corpus differs from the evaluated dataset.")
        if name == "rocchio_filtered":
            model = load_filtered(record)
        elif name == "rocchio":
            model = load_rocchio(record)
        else:
            model = joblib.load(path)
        papers = model.base if name in ROCCHIO_MODELS else model
        if (len(papers.ids) != 171332 or len(set(papers.ids)) != 171332
                or papers.ids != [d["_id"] for d in papers.documents]):
            raise ValueError("Saved model IDs and paper records are misaligned.")
        if name in ROCCHIO_MODELS:
            pass  # Both Rocchio loaders validate their base and frozen sources.
        elif hasattr(model, "validate"):
            model.validate()
        elif model.bm25.corpus_size != 171332:
            raise ValueError("BM25 corpus count differs from the full dataset.")
        self.model, self.loaded_name, self.fingerprint = model, name, fingerprint

    def search(self, name, query, top_k):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a scientific query.")
        if top_k not in (5, 10, 20):
            raise ValueError("Choose 5, 10 or 20 results.")
        with self.lock:
            self._load(name)
            started = perf_counter()
            if name in ROCCHIO_MODELS:
                results, trace = self.model.search_with_trace(query.strip(), top_k=top_k)
            else:
                results = self.model.search(query.strip(), top_k=top_k)
            elapsed = perf_counter() - started
            response = dict(query=query.strip(), model=name, results=results,
                            latency_seconds=elapsed, experimental=name in EXPLORATORY,
                            score_label="BM25 score" if name == "bm25" else "Cosine similarity")
            if name in ROCCHIO_MODELS:
                # Same base object, no second loaded index; comparison time is separate.
                tick = perf_counter()
                response["original_results"] = self.model.base.search(query.strip(), top_k=top_k)
                response["original_latency_seconds"] = perf_counter() - tick
                response["rocchio_trace"] = trace
                response["feedback_papers"] = [dict(document_id=d["document_id"],
                    title=self.model.base.documents[self.model.base.ids.index(d["document_id"])]["title"],
                    first_pass_cosine=d["first_pass_cosine"]) for d in trace["feedback_documents"]]
                if name == "rocchio_filtered":
                    # Share the verified baseline matrix; no second full index.
                    spec = json.loads((ROOT / "results/rocchio/model_spec.json").read_text())
                    comparison = RocchioRanker(self.model.base, **spec["parameters"])
                    tick = perf_counter()
                    rows, old_trace = comparison.search_with_trace(query.strip(), top_k=top_k)
                    response["comparison_rocchio_latency_seconds"] = perf_counter() - tick
                    response["comparison_rocchio_results"] = rows
                    response["comparison_rocchio_trace"] = old_trace
            return response
