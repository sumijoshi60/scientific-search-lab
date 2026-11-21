"""Exact dense ranking and rank fusion; independent of neural dependencies."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/semantic_hybrid"
INDEX = ROOT / "data/index/semantic_e5_small_v2"
MODEL = ROOT / "data/semantic_e5_small_v2"
CONFIG = dict(model_id="intfloat/e5-small-v2", dimension=384, max_length=512,
              query_prefix="query: ", document_prefix="passage: ", dtype="float32",
              candidate_depth=1000, rrf_k=60, feedback=False,
              model_precision="float16 on MPS, float32 pooling/storage", batching="token-length sorted",
              empty_document="Zero vector, excluded from retrieval; row/ID retained")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")


def dense_rank(matrix, vector, ids, top_k=1000):
    if top_k < 1 or matrix.shape != (len(ids), vector.shape[0]):
        raise ValueError("Invalid dense shapes or top_k")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Nonfinite query embedding")
    if not np.any(vector):
        return []
    scores = np.asarray(matrix @ vector, dtype=np.float32)
    valid = np.flatnonzero(np.any(matrix != 0, axis=1))
    if not np.all(np.isfinite(scores)):
        raise ValueError("Nonfinite document scores")
    ordered = np.lexsort((np.asarray(ids)[valid], -scores[valid]))[:top_k]
    return [(ids[int(valid[i])], float(scores[int(valid[i])])) for i in ordered]


def rrf(rankings, k=60, top_k=100):
    if k < 0 or top_k < 1:
        raise ValueError("Invalid RRF parameters")
    scores = {}
    for ranked in rankings:
        if len(set(ranked)) != len(ranked):
            raise ValueError("Duplicate ID in component ranking")
        for rank, doc in enumerate(ranked, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0/(k+rank)
    return sorted(scores.items(), key=lambda p:(-p[1], p[0]))[:top_k]
