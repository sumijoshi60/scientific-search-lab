"""Bounded sample-only technical checks. Never read queries/qrels or fit full corpus."""

import argparse
import gc
import hashlib
import heapq
import json
import platform
import resource
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/pipeline_check"
SIZES = (2000, 10000)
SEED = "trec-covid-resource-check-20261116"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def worker(name, size):
    import joblib
    import numpy as np
    from scipy import sparse
    from tfidf_pipeline import TfidfPipeline

    if size not in SIZES or size > 10000:
        raise ValueError("Sample-only guard: supported sizes are 2000 and 10000")
    started = perf_counter()
    import_peak = peak_bytes()
    path = OUT / f"sample_{size}.jsonl"
    docs = [json.loads(line) for line in path.read_text().splitlines()]
    if len(docs) != size:
        raise ValueError("Sample size differs from frozen sample manifest")
    ids = [d["_id"] for d in docs]
    start = perf_counter()
    model = TfidfPipeline(docs, name)
    build_seconds = perf_counter() - start
    fit_peak = peak_bytes()
    matrix = model.matrix
    zero_ids = [ids[i] for i in np.flatnonzero(np.diff(matrix.indptr) == 0)]
    if zero_ids != ["ivoyalxq"]:
        raise ValueError(f"Unexpected empty sample row(s): {zero_ids}")
    matrix_hash = hashlib.sha256(matrix.data.tobytes() + matrix.indices.tobytes() + matrix.indptr.tobytes()).hexdigest()
    array_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    shape, nnz = list(matrix.shape), matrix.nnz
    title_only = max((d for d in docs if d["title"].strip() and not d["text"].strip()), key=lambda d: len(d["title"]))
    queries = ["virus weather temperature", title_only["title"], "", "zzzxxyyunknown"]
    expected, timings = [], []
    for query in queries:
        t = perf_counter()
        result = model.search(query)
        timings.append((perf_counter() - t) * 1000)
        expected.append(result)
        if (any(r["document_id"] not in ids or r["document_id"] == "ivoyalxq" or not 0 < r["score"] <= 1 + 1e-12 for r in result)
                or result != sorted(result, key=lambda r: (-r["score"], r["document_id"]))):
            raise ValueError("Sample scoring/ID/ranking check failed")
    if expected[2] or expected[3]:
        raise ValueError("Empty or entirely unknown queries must not return papers")
    own = next((r for r in expected[1] if r["document_id"] == title_only["_id"]), None)
    if own is None or not np.isclose(own["score"], 1):
        raise ValueError("Title-only paper does not match its own title at cosine 1")
    # Verify query transformation and paper rows share feature columns on bounded records.
    indices = sorted(set(range(min(64, size))) | {ids.index("ivoyalxq"), ids.index(title_only["_id"])})
    transformed = model.vectorizer.transform([docs[i]["title"] + "\n" + docs[i]["text"] for i in indices])
    delta = transformed - matrix[indices]
    if delta.nnz and np.max(np.abs(delta.data)) > 1e-12:
        raise ValueError("Transform disagrees with fitted rows")
    folder = OUT / f"{name}_{size}"
    folder.mkdir()
    artifact = folder / "sample_model.joblib"
    start = perf_counter()
    joblib.dump(model, artifact)
    save_seconds = perf_counter() - start
    del model, matrix, transformed, delta
    gc.collect()
    start = perf_counter()
    restored = joblib.load(artifact)
    load_seconds = perf_counter() - start
    restored.validate()
    restored_hash = hashlib.sha256(restored.matrix.data.tobytes() + restored.matrix.indices.tobytes() + restored.matrix.indptr.tobytes()).hexdigest()
    if restored.ids != ids or restored_hash != matrix_hash:
        raise ValueError("Saved matrix or IDs changed after reload")
    for query, original in zip(queries, expected):
        if restored.search(query) != original:
            raise ValueError("Scores or records changed after reload")
    result = dict(name=name, sample_documents=size, sample_sha256=sha(path),
                  build_seconds=build_seconds, save_seconds=save_seconds, load_seconds=load_seconds,
                  worker_seconds=perf_counter() - started, matrix_shape=shape, matrix_nnz=nnz,
                  sparse_array_bytes=array_bytes, serialized_model_bytes=artifact.stat().st_size,
                  peak_RSS_after_imports_bytes=import_peak, peak_RSS_after_build_bytes=fit_peak,
                  peak_RSS_entire_check_bytes=peak_bytes(),
                  smoke_query_latency_ms=timings, timing_caveat="Four technical probes, no statistical latency benchmark; blank/unknown probes included",
                  zero_vector_document_ids=zero_ids,
                  title_only_paper_self_match=dict(document_id=title_only["_id"], score=own["score"]),
                  checks="PASS: nonempty row norms, empty row, missing fields, IDs, score order, blank/unknown input, bounded transform agreement, save/reload IDs and exact scores",
                  model_sha256=sha(artifact), no_relevance_judgments_read=True,
                  no_final_queries_read=True, no_retrieval_quality_metrics_computed=True)
    write_json(folder / "summary.json", result)
    print(json.dumps(result), flush=True)


def main():
    if OUT.exists():
        raise FileExistsError("Sample-check output exists; refusing to overwrite recorded measurements")
    source = ROOT / "data/raw/corpus.jsonl"
    manifest = json.loads((ROOT / "results/download_manifest.json").read_text())
    expected_hash = next(m["sha256"] for m in manifest["archive_members"] if m["local_path"] == "data/raw/corpus.jsonl")
    if sha(source) != expected_hash:
        raise ValueError("Raw corpus changed")
    protected = json.loads((ROOT.parent / "SciFact/results/experiments/protected_files.json").read_text())
    snapshot = {name: sha(ROOT.parent / name) for name in protected}
    if snapshot != protected:
        raise ValueError("Original protected files changed before technical check")
    # Fixed hash sampling independent of corpus order, query texts and relevance labels.
    pool, edges, longest, full_chars = [], {}, None, 0
    with source.open() as stream:
        for index, line in enumerate(stream):
            d = json.loads(line)
            doc = {k: d[k] for k in ("_id", "title", "text")}
            chars = len(doc["title"] + "\n" + doc["text"])
            full_chars += chars
            if longest is None or chars > longest[0]:
                longest = (chars, index, doc)
            if not doc["title"].strip() and not doc["text"].strip():
                edges["entirely_empty"] = (index, doc)
            elif not doc["title"].strip() and "missing_title" not in edges:
                edges["missing_title"] = (index, doc)
            key = int(hashlib.sha256((SEED + ":" + doc["_id"]).encode()).hexdigest(), 16)
            item = (-key, index, doc)
            if len(pool) < max(SIZES):
                heapq.heappush(pool, item)
            elif item[0] > pool[0][0]:
                heapq.heapreplace(pool, item)
    full_documents = index + 1
    if full_documents != 171332:
        raise ValueError("Unexpected full corpus count")
    edges["longest_combined_text"] = (longest[1], longest[2])
    ordered = sorted(pool, key=lambda item: -item[0])
    OUT.mkdir()
    selection = {}
    for size in SIZES:
        chosen = {doc["_id"]: (ordinal, doc) for _, ordinal, doc in ordered[:size]}
        for ordinal, doc in edges.values():
            chosen[doc["_id"]] = (ordinal, doc)
        for _, _, doc in reversed(ordered[:size]):
            if len(chosen) <= size:
                break
            if doc["_id"] not in {d["_id"] for _, d in edges.values()}:
                del chosen[doc["_id"]]
        docs = [doc for _, doc in sorted(chosen.values())]
        path = OUT / f"sample_{size}.jsonl"
        path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs))
        selection[str(size)] = dict(documents=len(docs), sha256=sha(path),
                                   combined_text_characters=sum(len(d["title"] + "\n" + d["text"]) for d in docs),
                                   missing_title=sum(not d["title"].strip() for d in docs),
                                   missing_text=sum(not d["text"].strip() for d in docs))
    plan = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), sizes=list(SIZES),
                method="Smallest SHA256(seed + ':' + paper ID), then force actual empty, missing-title and longest-text records; remove highest-hash unforced rows to retain exact sizes. Preserve original corpus order afterward.",
                seed=SEED, forced_edge_ids={k: d["_id"] for k, (_, d) in edges.items()},
                caveat="Three intentional edge cases mean samples are not purely random. No quality estimates; technical/resource checks only.",
                full_documents=full_documents, full_combined_text_characters=full_chars,
                source_sha256=expected_hash, samples=selection,
                configurations="Fixed original raw-TF and log-TF + English Snowball stemming from SciFact; no parameter search",
                execution="Four isolated worker processes, sequential; sample-only guard <=10000 papers",
                protected_files=len(snapshot),
                code_sha256={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ROOT / "tfidf_pipeline.py", ROOT / "test_pipeline.py")})
    write_json(OUT / "plan.json", plan)
    summaries = []
    for size in SIZES:
        for name in ("baseline", "improved"):
            print(f"Starting sample: {name}, {size} papers", flush=True)
            subprocess.run([sys.executable, str(Path(__file__)), "--worker", name, "--size", str(size)], check=True)
            summaries.append(json.loads((OUT / f"{name}_{size}/summary.json").read_text()))
    if any(sha(ROOT.parent / name) != expected for name, expected in snapshot.items()) or sha(source) != expected_hash:
        raise ValueError("Protected source data changed during check")
    projections = {}
    for name in ("baseline", "improved"):
        runs = [s for s in summaries if s["name"] == name]
        estimates = [s["build_seconds"] * full_chars / selection[str(s["sample_documents"])]["combined_text_characters"] for s in runs]
        largest = max(runs, key=lambda s: s["sample_documents"])
        factor = full_documents / largest["sample_documents"]
        import_rss = largest["peak_RSS_after_imports_bytes"]
        projections[name] = dict(character_scaled_build_seconds=estimates,
                                 rough_build_seconds_range=[min(estimates) * .5, max(estimates) * 2],
                                 document_scaled_sparse_array_bytes=largest["sparse_array_bytes"] * factor,
                                 document_scaled_peak_RSS_bytes=import_rss + max(0, largest["peak_RSS_entire_check_bytes"] - import_rss) * factor,
                                 caveat="Rough extrapolation, not measured full requirements or a confidence interval. Vocabulary/overhead, long-text weighting, paging and nonlinear costs can change the result.")
    result = dict(status="PASS: sample technical checks only", summaries=summaries,
                  projections=projections, protected_files_unchanged=len(snapshot), full_index_built=False,
                  no_TREC_COVID_queries_or_judgments_read=True, no_quality_evaluation=True)
    write_json(OUT / "summary.json", result)
    print(json.dumps(dict(status=result["status"], projections=projections), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["baseline", "improved"])
    parser.add_argument("--size", type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.size)
    else:
        main()
