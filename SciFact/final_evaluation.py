"""Review/freeze the existing protocol, then evaluate two saved models once.

No fitting, model selection, downloads, original artifact edits, or set-aside runs.
The output directory is deliberately exclusive: an existing run is never replaced.
"""

import contextlib
import csv
import io
import json
import math
import platform
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

import prepare_draft_split
from compare_queries import words
from evaluate import digest, library_metrics, worked_example
from experiment_models import select_scores
from improved_search import ImprovedSearchEngine
from run_experiments import judgment_clusters, protected_check
from search import ROOT, SearchEngine


OUT = ROOT / "results" / "final_test"
SEED = 20261115
DRAWS = 5000
LABELS = {"nDCG@10": "nDCG@10", "Recall@100": "Recall@100", "MRR@10": "RR@10"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_tsv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def qrels(path, valid_queries, valid_docs):
    result = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid, doc, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in valid_queries or doc not in valid_docs or doc in result[qid] or grade < 0:
                raise ValueError("Invalid, unknown, or duplicate judgment")
            result[qid][doc] = grade
    if any(not any(g >= 1 for g in docs.values()) for docs in result.values()):
        raise ValueError("Query without a positive judgment")
    return dict(result)


def review_protocol():
    protected = protected_check()
    # Reproduce all original review checks, but write only to an isolated temp dir.
    original_out = prepare_draft_split.OUT
    try:
        with tempfile.TemporaryDirectory(prefix="scifact-split-review-") as temp:
            prepare_draft_split.OUT = Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_draft_split.main()
            for name in ("split_ids.json", "reviewed_pairs.tsv", "query_manifest.tsv",
                         "confirmed_textual_families.json", "summary.json"):
                if digest(Path(temp) / name) != digest(original_out / name):
                    raise ValueError(f"Split review reproduction differs: {name}")
    finally:
        prepare_draft_split.OUT = original_out
    split = json.loads((original_out / "split_ids.json").read_text())
    groups = {name: set(ids) for name, ids in split.items()}
    if {k: len(v) for k, v in groups.items()} != {"development": 619, "final": 300, "set_aside": 190}:
        raise ValueError("Unexpected split sizes")
    records = pq.read_table(ROOT / "data/raw/queries.parquet").to_pylist()
    texts = {row["_id"]: row["text"] for row in records}
    documents = pq.read_table(ROOT / "data/raw/corpus.parquet").to_pylist()
    valid_docs = {row["_id"] for row in documents}
    if len(documents) != 5183 or len(valid_docs) != 5183:
        raise ValueError("Full unique corpus required")
    train = qrels(ROOT / "data/raw/qrels/train.tsv", set(texts), valid_docs)
    final = qrels(ROOT / "data/raw/qrels/test.tsv", set(texts), valid_docs)
    if set(final) != groups["final"] or set(train) != groups["development"] | groups["set_aside"]:
        raise ValueError("Official query membership differs from saved split")
    sequences = {qid: tuple(words(text)) for qid, text in texts.items()}
    duplicates = [(a, b) for a in groups["development"] for b in groups["final"]
                  if sequences[a] == sequences[b]]
    if duplicates:
        raise ValueError(f"Normalized exact query duplicates cross the retained split: {duplicates}")
    development_docs = {d for q in groups["development"] for d, g in train[q].items() if g >= 1}
    shared_queries = [q for q in groups["final"] if development_docs &
                      {d for d, g in final[q].items() if g >= 1}]
    review = dict(
        status="PASS: existing protocol reproduced without changing original artifacts",
        counts={k: len(v) for k, v in groups.items()}, corpus_documents=len(documents),
        reviewed_pairs=336, official_test_ids_preserved=True,
        normalized_exact_development_final_duplicates=0,
        final_judgment_rows=sum(map(len, final.values())),
        final_relevance_grades=sorted({g for docs in final.values() for g in docs.values()}),
        final_queries_sharing_a_relevant_paper_with_development=len(shared_queries),
        protected_files_verified=protected,
        checks=["Rebuilt split, manifest, reviewed pairs, families and summary into temporary storage; hashes identical",
                "Original builder rechecked all review decisions, Jaccard values, exclusion paths and propagation coverage",
                "All query groups disjoint, cover all records, and preserve official test membership",
                "All qrel query/document references valid, unique and nonnegative; every query has positive judgments",
                "No normalized exact duplicate between retained development and final queries"],
        limitations=["Agent review, not independent Hritika/Dipesh approval",
                     "Word-overlap screening and nearest-match review do not prove semantic independence",
                     "Queries can share relevant papers; corpus-wide document IDF fitting is permitted, query/qrel fitting is not",
                     "Custom reduced-development protocol uses 619 rather than all 809 official train queries",
                     "Final query texts were previously inspected for overlap; held-out refers to retrieval scores and tuning"],
    )
    return split, texts, documents, final, review


def retrieve(model, query):
    """Common timing path for both saved TF-IDF models, with identical output work."""
    scores = model["matrix"] @ model["vectorizer"].transform([query]).T
    ranked = select_scores(scores, model["ids"], 100)
    return [dict(rank=i, document_id=model["ids"][row], score=value,
                 title=model["documents"][row]["title"], text=model["documents"][row]["text"])
            for i, (row, value) in enumerate(ranked, 1)]


def validate_results(results, valid_docs):
    if (len(results) > 100 or len({r["document_id"] for r in results}) != len(results)
            or [r["rank"] for r in results] != list(range(1, len(results) + 1))
            or any(r["document_id"] not in valid_docs or not math.isfinite(r["score"])
                   or not 0 < r["score"] <= 1 + 1e-12 for r in results)
            or results != sorted(results, key=lambda r: (-r["score"], r["document_id"]))):
        raise ValueError("Invalid final ranking")


def check_development_equivalence(models, split, texts):
    for name, model in models.items():
        path = (ROOT / "results/runs/scifact_tfidf_baseline_dev/rankings.tsv" if name == "baseline"
                else ROOT / "results/experiments/tfidf_log_stemming/rankings.tsv")
        expected = defaultdict(list)
        with path.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                expected[row["query_id"]].append((row["document_id"], float(row["score"])))
        if set(expected) != set(split["development"]):
            raise ValueError("Development reference coverage differs")
        for qid in split["development"]:
            actual = retrieve(model, texts[qid])
            if ([r["document_id"] for r in actual] != [d for d, _ in expected[qid]] or
                    any(not math.isclose(r["score"], old, rel_tol=1e-12, abs_tol=1e-12)
                        for r, (_, old) in zip(actual, expected[qid]))):
                raise ValueError(f"Common scoring path differs from saved development ranking: {name}/{qid}")


def intervals(deltas, groups):
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(deltas), size=(DRAWS, len(deltas)))
    query = deltas[sample].mean(axis=1)
    sums = np.array([deltas[group].sum() for group in groups])
    sizes = np.array([len(group) for group in groups])
    sample = rng.integers(0, len(groups), size=(DRAWS, len(groups)))
    cluster = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return dict(mean_delta=float(deltas.mean()),
                query_paired_percentile_95=np.quantile(query, [.025, .975]).tolist(),
                shared_relevant_paper_cluster_percentile_95=np.quantile(cluster, [.025, .975]).tolist())


def main():
    if OUT.exists():
        raise FileExistsError("Final-test directory already exists; refusing to overwrite or silently repeat")
    split, texts, documents, judgments, review = review_protocol()
    baseline = SearchEngine()
    improved = ImprovedSearchEngine().model
    models = {
        "baseline": dict(vectorizer=baseline.vectorizer, matrix=baseline.matrix,
                         ids=baseline.document_ids, documents=baseline.documents),
        "improved": dict(vectorizer=improved.vectorizer, matrix=improved.matrix,
                         ids=improved.ids, documents=improved.documents),
    }
    canonical_ids = [d["_id"] for d in documents]
    if any(m["ids"] != canonical_ids for m in models.values()):
        raise ValueError("Model row/document alignment differs")
    saved_summary = json.loads((ROOT / "results/experiments/tfidf_log_stemming/summary.json").read_text())
    for name, expected in saved_summary["code_hashes"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Experiment source changed: {name}")
    check_development_equivalence(models, split, texts)
    worked_example()
    review["common_scoring_path"] = "Both models reproduce all 619 saved development rankings; IDs exact, scores within 1e-12"
    frozen_paths = [ROOT / "data/raw/corpus.parquet", ROOT / "data/raw/queries.parquet",
                    ROOT / "data/raw/qrels/train.tsv", ROOT / "data/raw/qrels/test.tsv",
                    ROOT / "results/draft_split/split_ids.json",
                    ROOT / "results/experiments/tfidf_log_stemming/model.joblib",
                    ROOT / "results/experiments/tfidf_log_stemming/summary.json",
                    ROOT / "data/index/tfidf_baseline/build_config.json",
                    ROOT / "data/index/tfidf_baseline/vectorizer.joblib",
                    ROOT / "data/index/tfidf_baseline/document_matrix.npz",
                    ROOT / "data/index/tfidf_baseline/document_ids.json"]
    snapshot = {str(p.relative_to(ROOT)): digest(p) for p in frozen_paths}
    protocol = dict(
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization="User explicitly requested split/setup review followed by final comparison in this chat; Linear is directional per user. No external approval claimed.",
        models={"baseline": "Original saved TF-IDF, raw TF, word unigrams, L2 cosine",
                "improved": saved_summary["config"]}, selection="Fixed before final scores; selected from development evidence",
        query_ids=sorted(split["final"], key=int), excluded_set_aside=190, full_corpus_documents=5183,
        top_k=100, metrics=list(LABELS), primary_metric="nDCG@10",
        qrels="Supplied data/raw/qrels/test.tsv; never passed to retrieval",
        relevance="grade >= 1 for Recall/MRR; linear supplied grade gain and log2(rank+1) discount for nDCG",
        aggregation="Unweighted macro mean over all 300 final queries, including zero scores",
        unjudged="Keep rank positions, award zero relevance credit; absence is not confirmed irrelevance",
        ranking="Positive cosine scores descending; exact ties use ID string ascending; up to 100, no padding",
        evaluator="ir-measures: pytrec_eval nDCG/Recall, msmarco RR; unique order scores preserve saved ranks; direct arithmetic checks every value and aggregate",
        latency="Identical common path: transform query, sparse scoring, top-100 selection, ID/title/abstract assembly. Excludes load/fit, token diagnostics, evaluation and writes. One identical nonfinal warmup per model; alternate model order by query. One measured observation per query/model; machine-specific.",
        reproducibility="Reload both saved models and reproduce every final ranking after the timed retrieval; exact IDs and scores within 1e-12. Verification is excluded from latency and involves no tuning.",
        uncertainty=dict(method="Paired percentile bootstrap of improved-minus-baseline query metrics, plus shared-relevant-paper cluster sensitivity", seed=SEED, draws=DRAWS,
                         interpretation="Primary metric prespecified; secondary intervals descriptive without multiple-comparison adjustment. Clusters do not capture every semantic dependence."),
        decision="Report observed gains, regressions and uncertainty; no preset pass threshold and no selection or tuning from final results",
        input_and_model_sha256=snapshot,
        code_sha256={name: digest(ROOT / name) for name in ("final_evaluation.py", "evaluate.py", "experiment_models.py", "search.py", "improved_search.py")},
        versions={name: version(name) for name in ("numpy", "scipy", "scikit-learn", "snowballstemmer", "ir-measures", "pytrec-eval-terrier", "pyarrow")},
        python=platform.python_version(), software_tests="21 existing tests passed before final execution",
    )
    OUT.mkdir()  # Exclusive creation prevents replacing a prior final run.
    write_json(OUT / "split_setup_review.json", review)
    write_json(OUT / "protocol.json", protocol)
    write_json(OUT / "worked_metric_example.json", worked_example())
    print("Review passed and protocol frozen. Starting final retrieval with no fitting.", flush=True)
    queries = [dict(query_id=qid, text=texts[qid]) for qid in protocol["query_ids"]]
    (OUT / "queries.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries))
    ranks = {name: {} for name in models}
    times = {name: {} for name in models}
    valid_docs = set(canonical_ids)
    for model in models.values():
        retrieve(model, "diffusion imaging newborn brain")
    for index, query in enumerate(queries):
        qid = query["query_id"]
        for name in (list(models) if index % 2 == 0 else list(reversed(models))):
            started = perf_counter()
            results = retrieve(models[name], query["text"])
            times[name][qid] = (perf_counter() - started) * 1000
            validate_results(results, valid_docs)
            ranks[name][qid] = [(r["document_id"], r["score"]) for r in results]
    fresh_baseline = SearchEngine()
    fresh_improved = ImprovedSearchEngine().model
    fresh_models = {
        "baseline": dict(vectorizer=fresh_baseline.vectorizer, matrix=fresh_baseline.matrix,
                         ids=fresh_baseline.document_ids, documents=fresh_baseline.documents),
        "improved": dict(vectorizer=fresh_improved.vectorizer, matrix=fresh_improved.matrix,
                         ids=fresh_improved.ids, documents=fresh_improved.documents),
    }
    for name, model in fresh_models.items():
        for query in queries:
            qid = query["query_id"]
            repeated = retrieve(model, query["text"])
            if ([r["document_id"] for r in repeated] != [d for d, _ in ranks[name][qid]] or
                    any(not math.isclose(r["score"], old, rel_tol=1e-12, abs_tol=1e-12)
                        for r, (_, old) in zip(repeated, ranks[name][qid]))):
                raise ValueError(f"Final ranking changed after reload: {name}/{qid}")
    all_scores, summaries = {}, {}
    for name in models:
        folder = OUT / name
        folder.mkdir()
        write_tsv(folder / "rankings.tsv", [dict(query_id=qid, document_id=doc, rank=i, score=format(score, ".17g"))
                  for qid, ranking in ranks[name].items() for i, (doc, score) in enumerate(ranking, 1)])
        # Evaluate the serialized ranks, not a second unstored ranking.
        saved = defaultdict(list)
        with (folder / "rankings.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                saved[row["query_id"]].append((row["document_id"], float(row["score"])))
        for qid in ranks[name]:
            if saved[qid] != ranks[name][qid]:
                raise ValueError("Ranking TSV round-trip differs")
        order = {qid: [doc for doc, _ in ranks[name][qid]] for qid in protocol["query_ids"]}
        scores, means = library_metrics(judgments, order)
        all_scores[name] = scores
        rows = []
        for qid in protocol["query_ids"]:
            relevant = {d for d, g in judgments[qid].items() if g >= 1}
            first = next((i for i, doc in enumerate(order[qid], 1) if doc in relevant), None)
            rows.append(dict(query_id=qid, query=texts[qid], **scores[qid],
                             first_relevant_rank=first, relevant_papers=len(relevant),
                             relevant_found_top10=len(relevant & set(order[qid][:10])),
                             relevant_found_top100=len(relevant & set(order[qid])),
                             returned=len(order[qid]), latency_ms=times[name][qid]))
        write_tsv(folder / "per_query.tsv", rows)
        latency = np.array(list(times[name].values()))
        summary = dict(metrics={label: means[key] for label, key in LABELS.items()}, queries=len(rows),
                       first_relevant_at_rank1=sum(r["first_relevant_rank"] == 1 for r in rows),
                       queries_with_relevant_top10=sum(r["relevant_found_top10"] > 0 for r in rows),
                       queries_with_relevant_top100=sum(r["relevant_found_top100"] > 0 for r in rows),
                       queries_returning_under_100=sum(r["returned"] < 100 for r in rows),
                       latency_ms=dict(mean=float(latency.mean()), median=float(np.median(latency)), p95=float(np.quantile(latency, .95))))
        write_json(folder / "summary.json", summary)
        summaries[name] = summary
    groups = judgment_clusters(queries, judgments)
    comparison = {}
    for label, key in LABELS.items():
        deltas = np.array([all_scores["improved"][q["query_id"]][key] - all_scores["baseline"][q["query_id"]][key] for q in queries])
        comparison[label] = dict(**intervals(deltas, groups),
                                 wins=int(np.count_nonzero(deltas > 1e-12)), ties=int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
                                 regressions=int(np.count_nonzero(deltas < -1e-12)))
    write_tsv(OUT / "paired_per_query.tsv", [dict(query_id=q["query_id"], query=q["text"],
              **{f"delta_{label}": all_scores["improved"][q["query_id"]][key] - all_scores["baseline"][q["query_id"]][key] for label, key in LABELS.items()}) for q in queries])
    if any(digest(ROOT / path) != expected for path, expected in snapshot.items()):
        raise ValueError("Frozen input/model changed during final test")
    result = dict(status="COMPLETE: evaluation and integrity checks passed; this is not a relevance pass threshold",
                  completed_at_utc=datetime.now(timezone.utc).isoformat(), models=summaries,
                  comparison=comparison, bootstrap_clusters=len(groups), protected_files_verified=protected_check(),
                  final_queries_evaluated=300, set_aside_queries_evaluated=0,
                  all_final_rankings_reproduced_after_model_reload=True,
                  no_model_refitting_or_tuning=True, review=review,
                  output_sha256={str(p.relative_to(OUT)): digest(p) for p in sorted(OUT.rglob("*")) if p.is_file()})
    write_json(OUT / "comparison.json", result)
    print(json.dumps(dict(models=summaries, comparison=comparison, bootstrap_clusters=len(groups), protected_files_verified=result["protected_files_verified"]), indent=2))


if __name__ == "__main__":
    main()
