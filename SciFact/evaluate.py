"""Evaluate only saved development rankings against supplied train judgments."""

import csv
import hashlib
import json
import math
import platform
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import ir_measures
import pyarrow.parquet as pq
from ir_measures import R, RR, nDCG


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results" / "runs" / "scifact_tfidf_baseline_dev"
OUT = ROOT / "results" / "evaluation" / "tfidf_baseline_dev"
MEASURES = {"nDCG@10": nDCG(dcg="log2", judged_only=False) @ 10,
            "Recall@100": R(rel=1, judged_only=False) @ 100,
            "RR@10": RR(rel=1, judged_only=False) @ 10}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_metrics(judgments, ranking):
    """Independent arithmetic check; the established library supplies reported scores."""
    relevant = {key for key, grade in judgments.items() if grade >= 1}
    if not relevant:
        raise ValueError("Query has no positive judgments; define policy before evaluating")
    dcg = math.fsum(judgments.get(doc, 0) / math.log2(rank + 1)
                    for rank, doc in enumerate(ranking[:10], 1))
    ideal = math.fsum(grade / math.log2(rank + 1) for rank, grade in
                      enumerate(sorted(judgments.values(), reverse=True)[:10], 1))
    first = next((rank for rank, doc in enumerate(ranking[:10], 1) if doc in relevant), None)
    return {"nDCG@10": dcg / ideal, "Recall@100": len(relevant & set(ranking[:100])) / len(relevant),
            "RR@10": 1 / first if first else 0.0}


def library_metrics(judgments, rankings):
    qrels = [ir_measures.Qrel(qid, doc, grade) for qid, docs in judgments.items() for doc, grade in docs.items()]
    # Evaluation providers accept scores, not explicit ranks. Unique order scores
    # preserve the saved ranking, including the search engine's exact-tie policy.
    run = [ir_measures.ScoredDoc(qid, doc, float(len(docs) - index))
           for qid, docs in rankings.items() for index, doc in enumerate(docs)]
    providers = [("pytrec_eval", [MEASURES["nDCG@10"], MEASURES["Recall@100"]]),
                 ("msmarco", [MEASURES["RR@10"]])]
    labels = {measure: label for label, measure in MEASURES.items()}
    scores, aggregates = defaultdict(dict), {}
    for name, measures in providers:
        provider = ir_measures.providers.registry[name]
        if not provider.is_available() or not all(provider.supports(m) for m in measures):
            raise RuntimeError(f"Required evaluation provider unavailable: {name}")
        for metric in provider.iter_calc(measures, qrels, run):
            scores[metric.query_id][labels[metric.measure]] = float(metric.value)
        aggregates.update({labels[m]: float(value) for m, value in provider.calc_aggregate(measures, qrels, run).items()})
    if set(scores) != set(judgments) or set(rankings) != set(judgments):
        raise ValueError("The evaluator omitted or added query IDs")
    for qid in judgments:
        expected = direct_metrics(judgments[qid], rankings[qid])
        if set(scores[qid]) != set(MEASURES):
            raise ValueError(f"Missing metric for query {qid}")
        for label in MEASURES:
            if not math.isclose(scores[qid][label], expected[label], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Library/direct disagreement for query {qid}, {label}")
    for label in MEASURES:
        mean = math.fsum(scores[q][label] for q in scores) / len(scores)
        if not math.isclose(mean, aggregates[label], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Macro average disagreement for {label}")
    return dict(scores), aggregates


def worked_example():
    judgments = {"example": {"A": 1, "B": 1, "C": 1}}
    ranking = ["X", "A", "Y", "B"] + [f"U{i}" for i in range(5, 101)]
    scores, _ = library_metrics(judgments, {"example": ranking})
    return dict(description="A at rank 2, B at rank 4, C absent from top 100; all other documents unjudged",
                relevant_documents=judgments["example"], ranks={"A": 2, "B": 4, "C": None},
                dcg_at_10=1 / math.log2(3) + 1 / math.log2(5),
                ideal_dcg_at_10=1 + 1 / math.log2(3) + 1 / math.log2(4),
                manual=direct_metrics(judgments["example"], ranking), library=scores["example"],
                agrees=True)


def main():
    example = worked_example()
    summary_path = RUN / "run_summary.json"
    run_summary = json.loads(summary_path.read_text())
    for name, expected in run_summary["output_sha256"].items():
        if digest(RUN / name) != expected:
            raise ValueError(f"Saved run artifact changed: {name}")
    split_path = ROOT / "results" / "draft_split" / "split_ids.json"
    if digest(split_path) != run_summary["source_sha256"]["query_split"]:
        raise ValueError("Working split changed since the saved ranking run")
    query_path = ROOT / "data" / "raw" / "queries.parquet"
    if digest(query_path) != run_summary["source_sha256"]["queries"]:
        raise ValueError("Query records changed since the saved ranking run")
    split = json.loads(split_path.read_text())
    selected = set(split["development"])
    if selected & (set(split["final"]) | set(split["set_aside"])):
        raise ValueError("Development overlaps a reserved group")
    query_text = {r["_id"]: r["text"] for r in pq.read_table(query_path, columns=["_id", "text"]).to_pylist()}
    snapshot = [json.loads(line) for line in (RUN / "queries.jsonl").read_text().splitlines()]
    if ({r["query_id"] for r in snapshot} != selected or len(snapshot) != len(selected)
            or any(r["text"] != query_text[r["query_id"]] for r in snapshot)):
        raise ValueError("Saved query snapshot does not match the development group")
    corpus_path = ROOT / "data" / "raw" / "corpus.parquet"
    index_config = json.loads((RUN / "index_config.json").read_text())
    if digest(corpus_path) != index_config["source"]["sha256"]:
        raise ValueError("Corpus differs from the saved ranking run")
    corpus_ids = set(pq.read_table(corpus_path, columns=["_id"]).column("_id").to_pylist())
    qrels_path = ROOT / "data" / "raw" / "qrels" / "train.tsv"
    screened = json.loads((ROOT / "results" / "query_overlap" / "summary.json").read_text())
    if digest(qrels_path) != screened["input_sha256"]["data/raw/qrels/train.tsv"]:
        raise ValueError("Train judgments changed since data preparation")
    judgments = defaultdict(dict)
    with qrels_path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid, doc, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in selected:
                continue
            if doc not in corpus_ids or doc in judgments[qid] or grade < 0:
                raise ValueError("Invalid or duplicate development judgment")
            judgments[qid][doc] = grade
    if set(judgments) != selected or any(not any(g >= 1 for g in docs.values()) for docs in judgments.values()):
        raise ValueError("Every development query must have supplied positive judgments")
    rankings = defaultdict(list)
    with (RUN / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query_id"] not in selected or row["document_id"] not in corpus_ids:
                raise ValueError("Ranking references an unexpected query or paper")
            rankings[row["query_id"]].append((int(row["rank"]), row["document_id"], float(row["score"])))
    if set(rankings) != selected:
        raise ValueError("Missing development rankings")
    for qid, rows in rankings.items():
        if (len(rows) != 100 or [r[0] for r in rows] != list(range(1, 101))
                or len({r[1] for r in rows}) != 100
                or any(not math.isfinite(r[2]) or not 0 < r[2] <= 1 + 1e-12 for r in rows)
                or rows != sorted(rows, key=lambda r: (-r[2], r[1]))):
            raise ValueError(f"Invalid saved ranking for {qid}")
    ordered = {qid: [r[1] for r in rows] for qid, rows in rankings.items()}
    scores, averages = library_metrics(dict(judgments), ordered)
    timing_rows = [json.loads(line) for line in (RUN / "per_query.jsonl").read_text().splitlines()]
    if len(timing_rows) != len(selected) or {r["query_id"] for r in timing_rows} != selected:
        raise ValueError("Latency query IDs do not match the development group")
    timing = {row["query_id"]: row["latency_seconds"] * 1000 for row in timing_rows}
    per_query = []
    for qid in sorted(selected, key=int):
        docs, relevant = ordered[qid], {doc for doc, grade in judgments[qid].items() if grade >= 1}
        first = next((rank for rank, doc in enumerate(docs, 1) if doc in relevant), None)
        per_query.append(dict(query_id=qid, query=query_text[qid], **scores[qid], relevant_papers=len(relevant),
                              relevant_found_top10=len(relevant & set(docs[:10])),
                              relevant_found_top100=len(relevant & set(docs)), first_relevant_rank_in_saved100=first,
                              unjudged_top10=sum(doc not in judgments[qid] for doc in docs[:10]), latency_ms=timing[qid]))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_query.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_query[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(per_query)
    totals = dict(development_queries=len(selected), supplied_judgment_rows=sum(map(len, judgments.values())),
                  relevance_grades=sorted({g for docs in judgments.values() for g in docs.values()}),
                  first_relevant_at_rank1=sum(r["first_relevant_rank_in_saved100"] == 1 for r in per_query),
                  queries_with_relevant_in_top10=sum(r["relevant_found_top10"] > 0 for r in per_query),
                  queries_with_relevant_in_top100=sum(r["relevant_found_top100"] > 0 for r in per_query),
                  queries_with_no_relevant_in_top100=sum(r["relevant_found_top100"] == 0 for r in per_query))
    report = dict(status="PASS", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  metrics={"nDCG@10": averages["nDCG@10"], "Recall@100": averages["Recall@100"], "MRR@10": averages["RR@10"]},
                  counts=totals, original_search_latency_ms=run_summary["latency_ms"],
                  timing_includes=run_summary["timing_includes"], timing_excludes=run_summary["timing_excludes"],
                  timing_note="Reused original saved search measurements; evaluation runtime is not search latency",
                  checks="Worked example and direct arithmetic agree with library for every query and macro average; all IDs validated; saved rankings and split hashes verified",
                  held_out_queries_evaluated=False, search_configuration_changed=False,
                  output_sha256={"per_query.tsv": digest(OUT / "per_query.tsv")})
    config = dict(query_group="619 working development queries; final and set-aside excluded",
                  measures={key: str(value) for key, value in MEASURES.items()},
                  providers={"nDCG@10": "ir_measures pytrec_eval", "Recall@100": "ir_measures pytrec_eval", "RR@10": "ir_measures msmarco"},
                  binary_relevance_threshold=1, ndcg_gain="Supplied nonnegative integer grade (linear gain); log2(rank+1) discount; ideal uses all supplied judgments, cut at 10",
                  unjudged_policy="Retain unjudged papers in the ranking and give zero relevance credit. Absence is not proof of irrelevance; no condensed/judged-only evaluation.",
                  aggregation="Unweighted arithmetic mean across all 619 queries, including zero scores; not a pooled count",
                  tie_policy="Preserve saved ranks with unique evaluator order scores 100,99,...,1; original cosine scores are unchanged in source rankings",
                  zero_positive_query_policy="Fail for explicit review instead of silently dropping a query",
                  versions={name: version(name) for name in ("ir-measures", "pytrec-eval-terrier", "numpy", "pyarrow")}, python=platform.python_version(),
                  input_sha256={str(p.relative_to(ROOT)): digest(p) for p in (
                      qrels_path, query_path, corpus_path, split_path, RUN / "rankings.tsv", RUN / "queries.jsonl", RUN / "per_query.jsonl", summary_path, RUN / "index_config.json")},
                  code_sha256=digest(Path(__file__)),
                  documentation=["https://ir-measur.es/en/latest/measures.html", "https://ir-measur.es/en/latest/getting-started.html"])
    for name, value in (("aggregate.json", report), ("evaluation_config.json", config), ("worked_example.json", example)):
        (OUT / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
