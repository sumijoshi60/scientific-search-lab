"""Extract a fitted transform; verify five-paper feedback against all saved queries."""

import json
import math
from datetime import datetime, timezone

import joblib

from bm25_feedback_ui import ASSETS, make_feedback
from evaluation_support import ROOT, sha, write_json


def main():
    if ASSETS.exists():
        raise FileExistsError("Refusing to overwrite frozen UI transform")
    spec_path = ROOT / "results/bm25_rocchio/model_spec.json"
    spec = json.loads(spec_path.read_text())
    record = spec["models"]["tfidf"]
    path = ROOT / record["path"]
    if sha(path) != record["sha256"]:
        raise ValueError("Original TF-IDF model changed")
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT.parent / name) != expected:
            raise ValueError("Evaluated source changed")
    base = joblib.load(path)
    base.validate()
    traces = [json.loads(l) for l in (ROOT / "results/bm25_rocchio/feedback_traces.jsonl").read_text().splitlines()]
    stop_path = ROOT / "results/bm25_rocchio/stop_words.json"
    assert sha(stop_path) == spec["stop_words_sha256"]
    stop_words = set(json.loads(stop_path.read_text()))
    rows = {d:i for i,d in enumerate(base.ids)}
    for saved in traces:
        documents = [base.documents[rows[d]] for d in saved["feedback_ids"]]
        actual = make_feedback(base.vectorizer, documents, saved["query"], stop_words, spec["parameters"])
        for key in ["feedback_ids", "original_tokens"]:
            assert actual[key] == saved[key], (saved["query_id"], key)
        # Sparse transform can enumerate columns in a different order.
        assert set(actual["filtered_feedback_terms"]) == set(saved["filtered_feedback_terms"])
        for key in ["feedback_terms", "added_terms"]:
            assert [t["term"] for t in actual[key]] == [t["term"] for t in saved[key]]
            for a,b in zip(actual[key], saved[key]):
                for field in ["weight", "mean_feedback_tfidf"]:
                    assert math.isclose(a[field], b[field], rel_tol=1e-12, abs_tol=1e-12)
    assert len(traces) == 50
    ASSETS.mkdir()
    # Extract already fitted vocabulary/IDF. No fit or tuning takes place.
    joblib.dump(base.vectorizer, ASSETS / "vectorizer.joblib")
    write_json(ASSETS / "manifest.json", dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        experiment_spec_sha256=sha(spec_path), original_model_sha256=record["sha256"],
        vectorizer_sha256=sha(ASSETS / "vectorizer.joblib"),
        vectorizer_bytes=(ASSETS / "vectorizer.joblib").stat().st_size,
        all_50_saved_feedback_terms_and_weights_reproduced=True,
        tolerance=1e-12, corpus_refitted=False))
    print((ASSETS / "manifest.json").read_text())


if __name__ == "__main__":
    main()
