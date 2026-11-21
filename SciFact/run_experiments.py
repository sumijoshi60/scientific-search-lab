"""Controlled development-only experiments; preserve the deployed baseline."""

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pyarrow.parquet as pq

from evaluate import library_metrics
from experiment_models import ExperimentRanker
from search import ROOT


EXPERIMENTS = ROOT / "results" / "experiments"
BASE_RUN = ROOT / "results" / "runs" / "scifact_tfidf_baseline_dev"
BASE_EVAL = ROOT / "results" / "evaluation" / "tfidf_baseline_dev"
SEED = 20261114


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_check():
    snapshot = json.loads((EXPERIMENTS / "protected_files.json").read_text())
    workspace = ROOT.parent
    changed = [name for name, expected in snapshot.items() if sha(workspace / name) != expected]
    if changed:
        raise ValueError(f"Protected files changed: {changed}")
    return len(snapshot)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_inputs():
    protected_check()
    documents = pq.read_table(ROOT / "data" / "raw" / "corpus.parquet").to_pylist()
    queries = [json.loads(line) for line in (BASE_RUN / "queries.jsonl").read_text().splitlines()]
    split = json.loads((ROOT / "results" / "draft_split" / "split_ids.json").read_text())
    query_ids = {q["query_id"] for q in queries}
    if (query_ids != set(split["development"]) or len(queries) != 619 or len(documents) != 5183
            or query_ids & (set(split["final"]) | set(split["set_aside"]))):
        raise ValueError("Experiments must use the original development group and full corpus")
    judgments = defaultdict(dict)
    with (ROOT / "data" / "raw" / "qrels" / "train.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query-id"] in query_ids:
                judgments[row["query-id"]][row["corpus-id"]] = int(row["score"])
    with (BASE_EVAL / "per_query.tsv").open() as stream:
        baseline_metrics = {row["query_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    baseline_ranks = defaultdict(list)
    with (BASE_RUN / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            baseline_ranks[row["query_id"]].append((row["document_id"], float(row["score"])))
    return documents, queries, dict(judgments), baseline_metrics, baseline_ranks


def judgment_clusters(queries, judgments):
    """Conservative uncertainty groups: queries sharing a supplied relevant paper."""
    parent = {q["query_id"]: q["query_id"] for q in queries}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = {}
    for query in queries:
        qid = query["query_id"]
        for doc, grade in judgments[qid].items():
            if grade < 1:
                continue
            if doc in seen:
                parent[find(qid)] = find(seen[doc])
            seen[doc] = qid
    groups = defaultdict(list)
    for index, query in enumerate(queries):
        groups[find(query["query_id"])].append(index)
    return list(groups.values())


def bootstrap_intervals(deltas, groups, draws=5000):
    rng = np.random.default_rng(SEED)
    query_samples, cluster_samples = [], []
    group_sums = np.array([deltas[group].sum() for group in groups])
    group_sizes = np.array([len(group) for group in groups])
    for _ in range(draws // 100):
        selected = rng.integers(0, len(deltas), size=(100, len(deltas)))
        query_samples.extend(deltas[selected].mean(axis=1))
        clusters = rng.integers(0, len(groups), size=(100, len(groups)))
        cluster_samples.extend(group_sums[clusters].sum(axis=1) / group_sizes[clusters].sum(axis=1))
    return dict(draws=draws, seed=SEED, query_percentile_95=np.quantile(query_samples, [.025, .975]).tolist(),
                shared_relevant_paper_cluster_percentile_95=np.quantile(cluster_samples, [.025, .975]).tolist(),
                clusters=len(groups), limitation="Exploratory development intervals; no multiple-comparison or model-selection adjustment. Shared-paper groups do not capture every dependence.")


def run_one(config, documents, queries, judgments, baseline_metrics, baseline_ranks, groups, plan_hash):
    output = EXPERIMENTS / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = ExperimentRanker(documents, config)
    fit_seconds = perf_counter() - started
    model.search("diffusion imaging newborn brain", top_k=5)  # Fixed synthetic warmup, not an evaluation query.
    ranked, timings = {}, {}
    valid = {d["_id"] for d in documents}
    for query in queries:
        started = perf_counter()
        results = model.search(query["text"], top_k=100)
        timings[query["query_id"]] = (perf_counter() - started) * 1000
        if (len(results) > 100 or len({r["document_id"] for r in results}) != len(results)
                or any(r["document_id"] not in valid or not math.isfinite(r["score"]) or r["score"] <= 0 for r in results)
                or results != sorted(results, key=lambda r: (-r["score"], r["document_id"]))):
            raise ValueError("Invalid experiment ranking")
        ranked[query["query_id"]] = [(r["document_id"], r["score"]) for r in results]
        if config["name"] == "baseline_control":
            expected = baseline_ranks[query["query_id"]]
            if ([d for d, _ in expected] != [d for d, _ in ranked[query["query_id"]]]
                    or any(not math.isclose(a[1], b[1], abs_tol=1e-12, rel_tol=1e-12) for a, b in zip(expected, ranked[query["query_id"]]))):
                raise ValueError("Fresh baseline differs from protected original rankings")
    order = {qid: [doc for doc, _ in rows] for qid, rows in ranked.items()}
    scores, averages = library_metrics(judgments, order)
    per_query = []
    for query in queries:
        qid = query["query_id"]
        relevant = {doc for doc, grade in judgments[qid].items() if grade >= 1}
        first = next((i for i, (doc, _) in enumerate(ranked[qid], 1) if doc in relevant), None)
        per_query.append(dict(query_id=qid, query=query["text"], **scores[qid],
                              delta_nDCG_at_10=scores[qid]["nDCG@10"] - float(baseline_metrics[qid]["nDCG@10"]),
                              delta_recall_at_100=scores[qid]["Recall@100"] - float(baseline_metrics[qid]["Recall@100"]),
                              delta_rr_at_10=scores[qid]["RR@10"] - float(baseline_metrics[qid]["RR@10"]),
                              first_relevant_rank=first, returned=len(ranked[qid]),
                              top_score=ranked[qid][0][1] if ranked[qid] else None, latency_ms=timings[qid]))
    with (output / "rankings.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["query_id", "document_id", "rank", "score"])
        for query in queries:
            for rank, (doc, score) in enumerate(ranked[query["query_id"]], 1):
                writer.writerow([query["query_id"], doc, rank, format(score, ".17g")])
    with (output / "per_query.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_query[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(per_query)
    joblib.dump(model, output / "model.joblib", compress=3)
    # Restore the isolated model and repeat every query's ranking (timing not compared).
    restored = joblib.load(output / "model.joblib")
    for query in queries:
        results = restored.search(query["text"], 100)
        previous = ranked[query["query_id"]]
        if ([r["document_id"] for r in results] != [doc for doc, _ in previous]
                or any(not math.isclose(r["score"], score, rel_tol=1e-12, abs_tol=1e-12) for r, (_, score) in zip(results, previous))):
            raise ValueError("Reloaded experiment model did not reproduce rankings")
    del restored
    deltas = np.array([r["delta_nDCG_at_10"] for r in per_query])
    times = np.array(list(timings.values()))
    matrix = model.matrix
    summary = dict(name=config["name"], config=config, plan_sha256=plan_hash,
                   metrics={"nDCG@10": averages["nDCG@10"], "Recall@100": averages["Recall@100"], "MRR@10": averages["RR@10"]},
                   changes_vs_baseline=dict(mean_nDCG_at_10=float(deltas.mean()), wins=int(sum(deltas > 1e-12)),
                                            ties=int(sum(abs(deltas) <= 1e-12)), regressions=int(sum(deltas < -1e-12))),
                   uncertainty_nDCG_delta=bootstrap_intervals(deltas, groups),
                   index=dict(fit_seconds=fit_seconds, serialized_model_bytes=(output / "model.joblib").stat().st_size,
                              matrix_shape=list(matrix.shape) if matrix is not None else None,
                              sparse_matrix_array_bytes=int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) if matrix is not None else None,
                              size_note="Sparse array bytes omit Python/model overhead; serialized size is not total resident memory; BM25 uses a per-query dense score vector, never an all-query/document matrix"),
                   latency_ms=dict(mean=float(times.mean()), median=float(np.median(times)), p95=float(np.percentile(times, 95))),
                   timing="Same harness for all configurations; query processing, scoring, selection, title/abstract assembly; excludes fit/load, diagnostics beyond retrieval, evaluation and serialization; one fixed warmup",
                   score_kind=model.score_kind, mean_top_score=float(np.mean([r["top_score"] for r in per_query if r["top_score"] is not None])),
                   queries=len(queries), queries_returning_under_100=sum(r["returned"] < 100 for r in per_query),
                   queries_without_relevant_top10=sum(scores[q["query_id"]]["RR@10"] == 0 for q in queries),
                   queries_without_relevant_top100=sum(scores[q["query_id"]]["Recall@100"] == 0 for q in queries),
                   rank_policy="Positive scores only; descending then ID string ascending; up to 100; no zero padding",
                   reproducibility="All 619 queries reproduced after model save/reload (IDs exact; scores to 1e-12)",
                   output_sha256={name: sha(output / name) for name in ("rankings.tsv", "per_query.tsv", "model.joblib")},
                   versions={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "rank-bm25", "snowballstemmer", "ir-measures", "pytrec-eval-terrier")},
                   python=platform.python_version(), completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   source_hashes=dict(corpus=sha(ROOT / "data/raw/corpus.parquet"), queries=sha(BASE_RUN / "queries.jsonl"),
                                      development_qrels=sha(ROOT / "data/raw/qrels/train.tsv"), split=sha(ROOT / "results/draft_split/split_ids.json")),
                   code_hashes={name: sha(ROOT / name) for name in ("run_experiments.py", "experiment_models.py", "evaluate.py")},
                   protected_files_verified=protected_check(), final_queries_run=False, app_default_changed=False)
    write_json(output / "summary.json", summary)
    print(json.dumps({"name": config["name"], "metrics": summary["metrics"], "changes": summary["changes_vs_baseline"], "latency_ms": summary["latency_ms"], "short_rankings": summary["queries_returning_under_100"]}), flush=True)
    del model
    gc.collect()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=EXPERIMENTS / "plan.json")
    parser.add_argument("--names", nargs="+", help="Run only these declared names")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    configs = [c for c in plan["variants"] if args.names is None or c["name"] in args.names]
    if not configs or (args.names and set(args.names) != {c["name"] for c in configs}):
        parser.error("Requested configuration not declared in the plan")
    inputs = read_inputs()
    documents, queries, judgments, base_metrics, base_ranks = inputs
    groups = judgment_clusters(queries, judgments)
    for config in configs:
        run_one(config, documents, queries, judgments, base_metrics, base_ranks, groups, sha(args.plan))
    print(f"Protected files unchanged: {protected_check()}", flush=True)


if __name__ == "__main__":
    main()
