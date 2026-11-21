"""Save top-100 development rankings and check a second independently loaded run."""

import csv
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from search import ROOT, SearchEngine


TOP_K = 100
RUN_TAG = "scifact_tfidf_baseline_dev"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_development_queries(records, split):
    """Select only the working development group; fail on duplicate/missing IDs."""
    queries = {row["_id"]: row["text"] for row in records}
    if len(queries) != len(records):
        raise ValueError("Duplicate query IDs")
    roles = {role: set(split[role]) for role in ("development", "final", "set_aside")}
    if any(len(roles[role]) != len(split[role]) for role in roles):
        raise ValueError("Duplicate IDs in a split")
    if (sum(map(len, roles.values())) != len(set.union(*roles.values()))
            or set.union(*roles.values()) != set(queries)):
        raise ValueError("Split must partition all query IDs without overlap")
    if not roles["development"]:
        raise ValueError("No development queries")
    return [{"query_id": key, "text": queries[key]}
            for key in sorted(roles["development"], key=int)]


def ranking_rows(query_id, result, valid_document_ids, top_k=TOP_K):
    """Reject incomplete or invalid rankings rather than silently padding them."""
    matches = result["results"]
    if len(matches) != top_k:
        raise ValueError(f"Query {query_id} returned {len(matches)}, expected {top_k}; no zero-score padding permitted")
    ids = [row["document_id"] for row in matches]
    if len(set(ids)) != len(ids) or not set(ids) <= valid_document_ids:
        raise ValueError(f"Query {query_id} has duplicate or unknown paper IDs")
    if [row["rank"] for row in matches] != list(range(1, top_k + 1)):
        raise ValueError(f"Query {query_id} has incorrect ranks")
    if any(not math.isfinite(row["score"]) or not 0 < row["score"] <= 1 + 1e-12 for row in matches):
        raise ValueError(f"Query {query_id} has invalid cosine scores")
    if matches != sorted(matches, key=lambda row: (-row["score"], row["document_id"])):
        raise ValueError(f"Query {query_id} is not sorted by the documented policy")
    return [(query_id, row["document_id"], row["rank"], row["score"]) for row in matches]


def run_queries(engine, queries):
    rows, timings = [], []
    valid_ids = set(engine.document_ids)
    for query in queries:
        result = engine.search(query["text"], top_k=TOP_K)
        rows.extend(ranking_rows(query["query_id"], result, valid_ids))
        timings.append(dict(query_id=query["query_id"], returned=result["returned"],
                            status=result["status"], latency_seconds=result["latency_seconds"],
                            known_terms_count=len(result["known_terms"]),
                            ignored_unknown_terms=result["ignored_unknown_terms"]))
    return rows, timings


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))


def main():
    started = perf_counter()
    query_path = ROOT / "data" / "raw" / "queries.parquet"
    split_path = ROOT / "results" / "draft_split" / "split_ids.json"
    config_path = ROOT / "data" / "index" / "tfidf_baseline" / "build_config.json"
    records = pq.read_table(query_path, columns=["_id", "text"]).to_pylist()
    queries = select_development_queries(records, json.loads(split_path.read_text()))
    first_engine = SearchEngine()
    rows, timings = run_queries(first_engine, queries)
    # Reload all index artifacts, then repeat without changing configuration or query order.
    second_engine = SearchEngine()
    repeated, repeated_timings = run_queries(second_engine, queries)
    if first_engine.config_sha256 != second_engine.config_sha256 or rows != repeated:
        raise ValueError("Rankings or scores changed on the independently loaded repeat run")

    output = ROOT / "results" / "runs" / RUN_TAG
    output.mkdir(parents=True, exist_ok=True)
    ranking_path = output / "rankings.tsv"
    with ranking_path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["query_id", "document_id", "rank", "score"])
        writer.writerows((qid, docid, rank, format(score, ".17g")) for qid, docid, rank, score in rows)
    # Verify precision-preserving serialization, not just the in-memory result.
    with ranking_path.open() as stream:
        saved = [(r["query_id"], r["document_id"], int(r["rank"]), float(r["score"]))
                 for r in csv.DictReader(stream, delimiter="\t")]
    if saved != repeated:
        raise ValueError("Saved rankings do not exactly match the repeat run")
    write_jsonl(output / "queries.jsonl", queries)
    write_jsonl(output / "per_query.jsonl", timings)
    write_jsonl(output / "repeat_per_query.jsonl", repeated_timings)
    write_json(output / "index_config.json", json.loads(config_path.read_text()))
    elapsed = np.array([r["latency_seconds"] for r in timings]) * 1000
    summary = dict(
        run_tag=RUN_TAG, completed_at_utc=datetime.now(timezone.utc).isoformat(),
        query_group="development only", queries=len(queries), corpus_documents=first_engine.matrix.shape[0],
        requested_results_per_query=TOP_K, ranking_rows=len(rows), all_queries_returned_top_100=True,
        ranking_policy="Positive cosine scores descending; exact ties by document ID string ascending; no zero-score padding",
        latency_ms=dict(mean=float(elapsed.mean()), median=float(np.median(elapsed)),
                        p95=float(np.percentile(elapsed, 95)), minimum=float(elapsed.min()), maximum=float(elapsed.max())),
        timing_includes="Query transform, token diagnostics, sparse dot product, sorting and result assembly",
        timing_excludes="Engine/index loading, validation, output serialization and disk writes",
        timing_protocol="Sequential queries in numeric ID order; one loaded engine per pass; no explicit warmup; first pass is primary timing, second is a reproducibility check; timings naturally vary",
        total_script_seconds_before_summary=perf_counter() - started,
        reproducibility=dict(status="PASS", independently_loaded_passes=2,
                             query_ids_document_ids_ranks_and_scores_exactly_equal=True,
                             serialized_rankings_match_repeat=True),
        source_sha256=dict(queries=sha256(query_path), query_split=sha256(split_path), index_config=sha256(config_path)),
        code_sha256={name: sha256(ROOT / name) for name in ("search.py", "build_tfidf.py", "save_development_rankings.py")},
        versions=dict(python=platform.python_version(), **{name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "pyarrow", "joblib", "threadpoolctl")}),
        environment=dict(platform=platform.platform(), machine=platform.machine()),
        final_or_set_aside_queries_run=False, relevance_judgments_read=False, quality_metrics_calculated=False,
        output_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "run_summary.json"},
    )
    write_json(output / "run_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
