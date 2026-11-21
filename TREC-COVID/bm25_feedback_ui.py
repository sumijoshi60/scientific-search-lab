"""Small, frozen TF-IDF transform for BM25 feedback; no corpus index in memory."""

import json
from types import SimpleNamespace

import joblib

from bm25_rocchio import feedback_weights
from evaluation_support import ROOT, sha


ASSETS = ROOT / "results/interface_bm25_rocchio_assets"


def load_feedback_transform():
    spec_path = ROOT / "results/bm25_rocchio/model_spec.json"
    spec = json.loads(spec_path.read_text())
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT.parent / name) != expected:
            raise ValueError("Evaluated BM25 feedback implementation changed")
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    if manifest["experiment_spec_sha256"] != sha(spec_path):
        raise ValueError("BM25 feedback specification changed")
    path = ASSETS / "vectorizer.joblib"
    if sha(path) != manifest["vectorizer_sha256"]:
        raise ValueError("Frozen feedback transform changed")
    stop_path = ROOT / "results/bm25_rocchio/stop_words.json"
    if sha(stop_path) != spec["stop_words_sha256"]:
        raise ValueError("Feedback stop words changed")
    return joblib.load(path), set(json.loads(stop_path.read_text())), spec


def make_feedback(vectorizer, documents, query, stop_words, parameters):
    ids = [d["_id"] for d in documents]
    matrix = (vectorizer.transform((d.get("title") or "") + "\n" + (d.get("text") or "")
                                   for d in documents).tocsr() if documents else None)
    view = SimpleNamespace(vectorizer=vectorizer, ids=ids, matrix=matrix)
    return feedback_weights(view, query, ids, stop_words,
                            expansion_terms=parameters["expansion_terms"], beta=parameters["beta"])
