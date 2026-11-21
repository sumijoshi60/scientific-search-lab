"""Collect experiment results and inspect changes without promoting a model."""

import csv
import json
import math
from collections import defaultdict

import pyarrow.parquet as pq

from run_experiments import EXPERIMENTS, ROOT, protected_check, sha, write_json


def main():
    protected_check()
    summaries = [json.loads(p.read_text()) for p in sorted(EXPERIMENTS.glob("*/summary.json"))]
    if len(summaries) != 10:
        raise ValueError("Expected the eight declared controls/variants and two followups")
    by_name = {row["name"]: row for row in summaries}
    best = max(summaries, key=lambda row: row["metrics"]["nDCG@10"])
    baseline = by_name["baseline_control"]
    tables = {}
    for summary in summaries:
        folder = EXPERIMENTS / summary["name"]
        for name, expected in summary["output_sha256"].items():
            if sha(folder / name) != expected:
                raise ValueError("An experimental artifact changed")
        with (folder / "per_query.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        tables[summary["name"]] = {row["query_id"]: row for row in rows}
        for field, key in (("nDCG@10", "nDCG@10"), ("Recall@100", "Recall@100"), ("RR@10", "MRR@10")):
            if not math.isclose(math.fsum(float(row[field]) for row in rows) / len(rows), summary["metrics"][key], abs_tol=1e-12):
                raise ValueError("Saved per-query scores disagree with a summary")
    leaderboard = []
    for summary in sorted(summaries, key=lambda row: (-row["metrics"]["nDCG@10"], row["name"])):
        ci = summary["uncertainty_nDCG_delta"]["shared_relevant_paper_cluster_percentile_95"]
        leaderboard.append(dict(name=summary["name"], **summary["metrics"],
                                delta_nDCG=summary["changes_vs_baseline"]["mean_nDCG_at_10"],
                                wins=summary["changes_vs_baseline"]["wins"], ties=summary["changes_vs_baseline"]["ties"],
                                regressions=summary["changes_vs_baseline"]["regressions"],
                                cluster_ci_low=ci[0], cluster_ci_high=ci[1], mean_search_ms=summary["latency_ms"]["mean"],
                                fit_seconds=summary["index"]["fit_seconds"], model_MB=summary["index"]["serialized_model_bytes"] / 1e6,
                                mean_top_score=summary["mean_top_score"], score_kind=summary["score_kind"],
                                queries_under100=summary["queries_returning_under_100"]))
    with (EXPERIMENTS / "leaderboard.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(leaderboard[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(leaderboard)

    # Named examples cover a BM25 win, regression and top-10 boundary change;
    # then a best-candidate win and regression, and the original acronym weakness.
    requested = [("bm25", "375", "BM25 improvement"), ("bm25", "364", "BM25 regression"),
                 ("bm25", "4", "BM25 moves a known result into the first ten"),
                 (best["name"], "126", "Best-candidate improvement"),
                 (best["name"], "211", "Best-candidate regression"),
                 (best["name"], "955", "Original acronym weakness remains partly unresolved")]
    ids = {qid for _, qid, _ in requested}
    docs = {row["_id"]: row for row in pq.read_table(ROOT / "data/raw/corpus.parquet").to_pylist()}
    qrels = defaultdict(dict)
    with (ROOT / "data/raw/qrels/train.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query-id"] in ids:
                qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    rankings = {}
    for name in {"baseline_control", "bm25", best["name"]}:
        rankings[name] = defaultdict(list)
        with (EXPERIMENTS / name / "rankings.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["query_id"] in ids:
                    rankings[name][row["query_id"]].append(row)

    def returned_papers(name, qid):
        result = []
        for row in rankings[name][qid][:3]:
            doc = docs[row["document_id"]]
            result.append(dict(document_id=doc["_id"], rank=int(row["rank"]), score=float(row["score"]),
                               title=doc["title"], abstract=doc["text"],
                               judgment="supplied relevant" if qrels[qid].get(doc["_id"], 0) >= 1 else "unjudged"))
        return result
    examples = []
    analyses = {
        ("bm25", "375"): "The supplied mortality paper moves from 27 to 1. The old first result repeatedly discusses mitochondrial processes in yeast. BM25's term-frequency saturation and length normalization plausibly reduce that repetition advantage. This comparison changes the complete scoring formula, so it does not isolate which component caused the gain.",
        ("bm25", "364"): "The supplied Egr2/Egr3 paper falls from 1 to 13, while a myelination paper comes first. The supplied expected abstract focuses on lymphocytes; the new first result matches myelination context. This is a regression under the provided qrels, not proof that the unjudged myelination paper is useless.",
        ("bm25", "4"): "The expected colon-screening paper moves from 13 to 10. It crosses the top-ten cutoff, so nDCG and RR become nonzero while Recall@100 remains 1. The first paper does not change. A small rank movement can matter at an evaluation cutoff.",
        (best["name"], "126"): "The supplied HTLV paper moves from 36 to 1. Stemming joins infected/infection and people/peoples-style forms where present, while logarithmic TF reduces repetition advantages. Token-level inspection confirms new contributions from infect and peopl in the expected paper. This demonstrates a useful combination, not universal synonym understanding.",
        (best["name"], "211"): "The supplied COPI paper falls from 1 to 14. Its baseline cosine contribution from copi was about 0.422; in the combined model it is about 0.146. Damping repetition reduces the exact identifier advantage, and broader viral/replication matches rise. The expected abstract itself discusses lipid homeostasis rather than viral replication, illustrating limitations of abstract-only supplied judgments.",
        (best["name"], "955"): "Expected papers move from outside 100 and rank 79 to ranks 69 and 42. Recall improves from 0.5 to 1, but neither reaches the first ten. Stemming adds interact matches; it does not equate OCT3/4 with Oct4. A Pax7 pioneer-factor paper comes first, so the specific-entity problem remains.",
    }
    for name, qid, purpose in requested:
        expected = []
        for doc_id, grade in qrels[qid].items():
            if grade >= 1:
                expected.append(dict(document_id=doc_id, title=docs[doc_id]["title"], abstract=docs[doc_id]["text"],
                                     rank_in_baseline100=next((int(r["rank"]) for r in rankings["baseline_control"][qid] if r["document_id"] == doc_id), None),
                                     rank_in_candidate100=next((int(r["rank"]) for r in rankings[name][qid] if r["document_id"] == doc_id), None)))
        examples.append(dict(configuration=name, query_id=qid, purpose=purpose,
                             analysis=analyses[(name, qid)],
                             query=tables[name][qid]["query"], expected=expected,
                             baseline_metrics={key: float(tables["baseline_control"][qid][key]) for key in ("nDCG@10", "Recall@100", "RR@10")},
                             candidate_metrics={key: float(tables[name][qid][key]) for key in ("nDCG@10", "Recall@100", "RR@10")},
                             baseline_top3=returned_papers("baseline_control", qid), candidate_top3=returned_papers(name, qid)))
    write_json(EXPERIMENTS / "comparison_examples.json", dict(caveat="Post-hoc illustrative examples, not an unbiased sample. Missing judgments do not establish irrelevance; score scales differ across models.", cases=examples))
    diagnosis = json.loads((EXPERIMENTS / "cosine_diagnosis.json").read_text())
    report = dict(status="Development experiments complete; no app/default or final-test change", tested_configurations=len(summaries),
                  recommended_candidate=best["name"], selection_metric="development nDCG@10", baseline=baseline["metrics"], candidate=best["metrics"],
                  absolute_nDCG_gain=best["metrics"]["nDCG@10"] - baseline["metrics"]["nDCG@10"],
                  relative_nDCG_gain=(best["metrics"]["nDCG@10"] / baseline["metrics"]["nDCG@10"] - 1),
                  candidate_query_changes=best["changes_vs_baseline"], uncertainty=best["uncertainty_nDCG_delta"],
                  top10_misses_before=baseline["queries_without_relevant_top10"], top10_misses_after=best["queries_without_relevant_top10"],
                  top100_misses_before=baseline["queries_without_relevant_top100"], top100_misses_after=best["queries_without_relevant_top100"],
                  scores_not_accuracy=dict(baseline_mean_top_cosine=baseline["mean_top_score"], candidate_mean_top_cosine=best["mean_top_score"],
                                           log_tf_mean_top_cosine=by_name["tfidf_log_tf"]["mean_top_score"], listed_relevant_below_half=diagnosis["counterexamples"]["listed_relevant_top1_below_0_5"]),
                  protected_files_verified=protected_check(), final_or_set_aside_queries_evaluated=False,
                  app_default_changed=False, limitations="Development selection and multiple comparisons; exploratory intervals are not confirmatory; incomplete supplied judgments and query dependencies remain.",
                  summary_sha256={row["name"]: sha(EXPERIMENTS / row["name"] / "summary.json") for row in summaries})
    write_json(EXPERIMENTS / "findings.json", report)
    print(json.dumps(report, indent=2))
    for case in examples:
        print(case["configuration"],case["query_id"],case["query"])
        for doc in case["expected"]:
            print(' EXPECTED',doc['document_id'],doc['rank_in_baseline100'],'->',doc['rank_in_candidate100'],doc['title'])
        print(' BASE TOP1',case['baseline_top3'][0]['title'])
        print(' NEW TOP1',case['candidate_top3'][0]['title'])


if __name__ == "__main__":
    main()
