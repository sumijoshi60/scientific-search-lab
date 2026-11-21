"""Build the two fixed full-corpus indexes, sequentially, without test queries/qrels."""

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/full_index_build"
INDEX = ROOT / "data/index"
N = 171332
RSS_LIMIT = 3 * 1024 ** 3


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def matrix_hash(matrix):
    result = hashlib.sha256()
    result.update(str(matrix.shape).encode())
    for array in (matrix.data, matrix.indices, matrix.indptr):
        result.update(str(array.dtype).encode())
        result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def worker(name):
    import joblib
    import numpy as np
    from tfidf_pipeline import TfidfPipeline

    started = perf_counter()
    stage = ["loading corpus"]
    stop = threading.Event()
    progress_path = OUT / f"{name}_progress.json"

    def heartbeat():
        while not stop.wait(10):
            peak = peak_bytes()
            state = dict(name=name, stage=stage[0], elapsed_seconds=perf_counter() - started,
                         peak_RSS_bytes=peak, updated_at_utc=datetime.now(timezone.utc).isoformat())
            write_json(progress_path, state)
            print(f"PROGRESS {name}: {stage[0]}, {state['elapsed_seconds']:.0f}s elapsed, peak RSS {peak/2**20:.0f} MiB", flush=True)
            if peak > RSS_LIMIT:
                write_json(OUT / f"{name}_resource_stop.json", dict(**state, reason="3 GiB sampled peak-RSS guard exceeded; discuss resource plan before retry"))
                os._exit(3)

    threading.Thread(target=heartbeat, daemon=True).start()
    plan = json.loads((OUT / "plan.json").read_text())
    source = ROOT / "data/raw/corpus.jsonl"
    if sha(source) != plan["corpus_sha256"]:
        raise ValueError("Corpus changed since configuration freeze")
    documents = []
    longest = (0, 0)
    missing_title = []
    with source.open() as stream:
        for i, line in enumerate(stream):
            raw = json.loads(line)
            doc = {key: raw[key] for key in ("_id", "title", "text")}
            documents.append(doc)
            if not doc["title"].strip():
                missing_title.append(i)
            chars = len(doc["title"] + "\n" + doc["text"])
            if chars > longest[0]:
                longest = (chars, i)
    if len(documents) != N:
        raise ValueError("Full corpus required; refusing a reduced build")
    ids = [d["_id"] for d in documents]
    index_dir = INDEX / name
    staging = INDEX / (name + ".building")
    if index_dir.exists() or staging.exists():
        raise FileExistsError("Refusing to replace an index or an unfinished build")
    staging.mkdir(parents=True)
    stage[0] = "fitting full corpus"
    tick = perf_counter()
    model = TfidfPipeline(documents, name)
    build_seconds = perf_counter() - tick
    del documents
    fit_peak = peak_bytes()
    if fit_peak > RSS_LIMIT:
        raise MemoryError("Build exceeded planned 3 GiB peak-RSS guard")
    stage[0] = "validating full matrix and technical probes"
    matrix = model.matrix
    zero_positions = np.flatnonzero(np.diff(matrix.indptr) == 0).tolist()
    zero_ids = [ids[i] for i in zero_positions]
    if "ivoyalxq" not in zero_ids:
        raise ValueError("Expected empty paper was not retained as a zero row")
    analyzer = model.vectorizer.build_analyzer()
    for i in zero_positions:
        doc = model.documents[i]
        if analyzer(doc["title"] + "\n" + doc["text"]):
            raise ValueError("Zero-vector paper unexpectedly has indexed tokens")
    title_id = "kw2ii44r"  # Fixed title-only technical probe established in sample check.
    title_pos = ids.index(title_id)
    title_query = model.documents[title_pos]["title"]
    if model.documents[title_pos]["text"]:
        raise ValueError("Title-only probe changed")
    probes = ["virus weather temperature", title_query, "", "zzzxxyyunknown"]
    results, timings = [], []
    for query in probes:
        tick = perf_counter()
        rows = model.search(query, top_k=100)
        timings.append((perf_counter() - tick) * 1000)
        if (any(r["document_id"] not in ids or r["document_id"] in zero_ids or not 0 < r["score"] <= 1 + 1e-12 for r in rows)
                or rows != sorted(rows, key=lambda r: (-r["score"], r["document_id"]))):
            raise ValueError("Technical probe ranking/record alignment failed")
        results.append(rows)
    if results[2] or results[3]:
        raise ValueError("Blank/unknown technical probes returned results")
    own = next((r for r in results[1] if r["document_id"] == title_id), None)
    if own is None or not np.isclose(own["score"], 1):
        raise ValueError("Title-only self-match failed")
    positions = sorted(set(range(64)) | set(missing_title) | set(zero_positions) | {title_pos, longest[1]})
    transformed = model.vectorizer.transform([model.documents[i]["title"] + "\n" + model.documents[i]["text"] for i in positions])
    difference = transformed - matrix[positions]
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("Bounded transform check disagrees with fitted rows")
    signature = matrix_hash(matrix)
    idf_signature = hashlib.sha256(memoryview(model.vectorizer.idf_).cast("B")).hexdigest()
    vocab = model.vectorizer.vocabulary_
    config = dict(name=name, documents=N, matrix_shape=list(matrix.shape), matrix_nnz=matrix.nnz,
                  sparse_array_bytes=matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
                  matrix_sha256=signature, idf_array_sha256=idf_signature,
                  settings=dict(plan["baseline_settings"], **(plan["improved_overrides"] if name == "improved" else {})),
                  source_sha256=plan["corpus_sha256"], zero_vector_document_ids=zero_ids,
                  build_seconds=build_seconds, peak_RSS_after_build_bytes=fit_peak,
                  no_final_queries_or_judgments_used=True, fitting="All corpus titles + abstracts; no query/qrel fitting",
                  versions=plan["versions"], code_sha256=plan["code_sha256"],
                  ranking_policy="Positive cosine descending; exact ties by paper ID string ascending; no zero padding")
    write_json(staging / "document_ids.json", ids)
    write_json(staging / "vocabulary.json", {str(term): int(column) for term, column in vocab.items()})
    stage[0] = "saving fitted model"
    tick = perf_counter()
    joblib.dump(model, staging / "model.joblib")
    config["save_seconds"] = perf_counter() - tick
    # Release the fitted object before verifying its saved copy.
    del model, matrix, transformed, difference, vocab, analyzer
    gc.collect()
    stage[0] = "verifying saved model after reload"
    tick = perf_counter()
    restored = joblib.load(staging / "model.joblib")
    config["reload_seconds"] = perf_counter() - tick
    restored.validate()
    if restored.ids != ids or matrix_hash(restored.matrix) != signature:
        raise ValueError("Matrix or ID mapping changed on save/reload")
    if hashlib.sha256(memoryview(restored.vectorizer.idf_).cast("B")).hexdigest() != idf_signature:
        raise ValueError("IDF changed on save/reload")
    for query, expected in zip(probes, results):
        if restored.search(query, top_k=100) != expected:
            raise ValueError("Technical rankings or source records changed after reload")
    checks = dict(status="PASS", full_corpus_documents=N, all_rows_validated=True,
                  zero_vector_document_ids=zero_ids, bounded_transform_rows=len(positions),
                  title_only_self_match=dict(document_id=title_id, cosine=own["score"]),
                  matrix_IDF_and_IDs_reproduced_after_reload=True, technical_probe_results_reproduced=True,
                  probe_latency_ms=timings, latency_caveat="Four fixed technical probes, not a test-query latency benchmark",
                  no_TREC_COVID_test_queries_or_judgments_loaded=True, no_relevance_metrics_computed=True)
    write_json(staging / "technical_checks.json", checks)
    config.update(completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_worker_seconds=perf_counter() - started,
                  peak_RSS_entire_build_and_verification_bytes=peak_bytes(),
                  serialized_model_bytes=(staging / "model.joblib").stat().st_size,
                  artifact_sha256={p.name: sha(p) for p in sorted(staging.iterdir()) if p.is_file()})
    if config["peak_RSS_entire_build_and_verification_bytes"] > RSS_LIMIT:
        raise MemoryError("Verification exceeded the planned memory guard")
    write_json(staging / "build_config.json", config)
    if sha(source) != plan["corpus_sha256"]:
        raise ValueError("Corpus changed during build")
    staging.rename(index_dir)
    stop.set()
    write_json(progress_path, dict(name=name, stage="complete", elapsed_seconds=perf_counter() - started,
                                  peak_RSS_bytes=peak_bytes(), index_path=str(index_dir)))
    print(json.dumps(dict(name=name, status="COMPLETE", build_seconds=build_seconds,
                         shape=config["matrix_shape"], sparse_array_bytes=config["sparse_array_bytes"],
                         peak_RSS_bytes=config["peak_RSS_entire_build_and_verification_bytes"],
                         serialized_model_bytes=config["serialized_model_bytes"])), flush=True)


def main():
    if OUT.exists():
        raise FileExistsError("Full-build run already recorded; refusing to overwrite")
    from tfidf_pipeline import PARAMETERS
    source = ROOT / "data/raw/corpus.jsonl"
    download = json.loads((ROOT / "results/download_manifest.json").read_text())
    expected = next(f["sha256"] for f in download["archive_members"] if f["local_path"] == "data/raw/corpus.jsonl")
    if sha(source) != expected:
        raise ValueError("Corpus does not match verified download")
    sample = json.loads((ROOT / "results/pipeline_check/verification.json").read_text())
    sample_plan = json.loads((ROOT / "results/pipeline_check/plan.json").read_text())
    if sample["status"] != "PASS":
        raise ValueError("Sample check must pass first")
    for name in ("tfidf_pipeline.py", "test_pipeline.py"):
        if sha(ROOT / name) != sample_plan["code_sha256"][name]:
            raise ValueError("Pipeline code changed since sample validation")
    protected = json.loads((ROOT.parent / "SciFact/results/experiments/protected_files.json").read_text())
    frozen = json.loads((ROOT.parent / "SciFact/results/final_test/protocol.json").read_text())
    snapshot = dict(protected)
    snapshot.update({"SciFact/" + name: value for name, value in frozen["input_and_model_sha256"].items()})
    if any(sha(ROOT.parent / name) != value for name, value in snapshot.items()):
        raise ValueError("Protected project files changed")
    code = [Path(__file__), ROOT / "tfidf_pipeline.py", ROOT.parent / "SciFact/build_tfidf.py",
            ROOT.parent / "SciFact/experiment_models.py"]
    OUT.mkdir(parents=True)
    plan = dict(started_at_utc=datetime.now(timezone.utc).isoformat(), authorization="User requested full original and improved indexes in this chat",
                corpus_documents=N, corpus_sha256=expected, baseline_settings=PARAMETERS,
                improved_overrides=dict(sublinear_tf=True, stemming="English Snowball; existing stem_tokens function"),
                code_sha256={str(p.relative_to(ROOT.parent)): sha(p) for p in code},
                versions={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "snowballstemmer", "joblib")},
                python=platform.python_version(), platform=platform.platform(),
                initial_memory_pressure=subprocess.check_output(["memory_pressure", "-Q"], text=True),
                execution="Separate sequential worker processes; one full model at a time; atomic publication after reload checks",
                watchdog="Check peak worker RSS every 10 seconds; stop if it exceeds 3 GiB. This sampled watchdog cannot prevent brief spikes.",
                scope="Corpus indexing and fixed technical probes only; no final-query retrieval or relevance evaluation",
                protected_sha256=snapshot)
    write_json(OUT / "plan.json", plan)
    started = perf_counter()
    configs = {}
    for name in ("baseline", "improved"):
        print(f"START full-corpus {name}: {N} papers", flush=True)
        process = subprocess.run([sys.executable, str(Path(__file__)), "--worker", name])
        if process.returncode:
            write_json(OUT / "status.json", dict(status="STOPPED; inspect failure/resource log before retry", failed_model=name,
                                               exit_code=process.returncode, completed_models=list(configs)))
            raise RuntimeError(f"{name} worker stopped; no automatic reduced-corpus retry")
        configs[name] = json.loads((INDEX / name / "build_config.json").read_text())
    if any(sha(ROOT.parent / name) != value for name, value in snapshot.items()):
        raise ValueError("Protected project files changed during build")
    if any(sha(ROOT.parent / name) != value for name, value in plan["code_sha256"].items()):
        raise ValueError("Source changed during build")
    result = dict(status="COMPLETE: both full indexes built and verified", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  total_worker_wall_seconds=perf_counter() - started, models=configs,
                  protected_project_files_unchanged=len(snapshot), no_final_query_evaluation_run=True,
                  next_step="Discuss fixed evaluation setup and run both saved models on all 50 queries only when authorized")
    write_json(OUT / "summary.json", result)
    write_json(OUT / "status.json", dict(status=result["status"]))
    print(json.dumps(dict(status=result["status"], total_seconds=result["total_worker_wall_seconds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["baseline", "improved"])
    args = parser.parse_args()
    worker(args.worker) if args.worker else main()
