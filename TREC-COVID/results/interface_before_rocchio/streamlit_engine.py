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


ROOT = Path(__file__).resolve().parent
LABELS = {
    "Original TF-IDF": "baseline",
    "BM25 — exploratory": "bm25",
    "Log TF + stemming (selected on SciFact)": "improved",
    "Log TF + stemming + stop-word filtering — exploratory": "stem_stopwords",
    "Log TF only — exploratory": "log_only",
}
EXPLORATORY = {"bm25", "stem_stopwords", "log_only"}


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
        if name in ("baseline", "improved"):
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
        model = joblib.load(path)
        if (len(model.ids) != 171332 or len(set(model.ids)) != 171332
                or model.ids != [d["_id"] for d in model.documents]):
            raise ValueError("Saved model IDs and paper records are misaligned.")
        if hasattr(model, "validate"):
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
            results = self.model.search(query.strip(), top_k=top_k)
            elapsed = perf_counter() - started
            return dict(query=query.strip(), model=name, results=results,
                        latency_seconds=elapsed, experimental=name in EXPLORATORY,
                        score_label="BM25 score" if name == "bm25" else "Cosine similarity")
