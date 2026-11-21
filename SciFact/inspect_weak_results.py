"""Save evidence for three development failures without changing the baseline."""

import csv
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from search import ROOT, SearchEngine, rank_positive_scores


SELECTED = {
    "173": dict(category="Specific entity names missing from the searchable text",
                explanation="The query's bcp1 and rpl23 tokens are absent from the fitted vocabulary. The listed paper also lacks chaperone in its title/abstract; only a, is and for contribute to its score. The first result scores strongly on chaperone but does not identify the requested entities.",
                interpretation="This is a limitation of matching the supplied titles/abstracts. A listed relevant paper need not state the specific claim in its abstract. This observation does not establish that the qrel is wrong or that another algorithm would recover the missing evidence.",
                possible_followup="After discussing improvements, investigate entity-aware retrieval or additional source text. Stemming alone cannot invent absent entity names."),
    "955": dict(category="Acronym and word-form mismatch",
                explanation="The tokenizer splits OCT3/4 into oct3 and 4. Both listed papers instead use Oct4. It also keeps interacts distinct from interactions/interacting, and remodeling distinct from modifying. The first result obtains most of its score from oct3, while one listed paper is at 79 and the other at 162.",
                interpretation="The high-ranked paper mentions the query's exact acronym but is not listed in this query's judgments. That does not prove it irrelevant. The lexical representation favors exact forms over the interaction relation requested by the query.",
                possible_followup="Discuss controlled abbreviation normalization and word/character n-gram experiments on development queries; do not assume they will improve results."),
    "4": dict(category="Retrieved relevant paper but poor placement in the first ten",
              explanation="The supplied relevant paper is at rank 13. Its title/abstract lacks regional, distant and metastases, while the first result contains metastases repeatedly and receives a large score contribution from that word. This produces Recall@100 of 1 but nDCG@10 and RR@10 of 0.",
              interpretation="The first paper is topically plausible but unjudged for this query. This is a failure against the supplied benchmark expectation, not proof that the first result is useless. The unusual original query wording 1-1% is preserved as supplied, not corrected.",
              possible_followup="Inspect term weighting and title/body effects as later controlled experiments. Keep the original query and judgments intact."),
}


def main():
    output = ROOT / "results" / "evaluation" / "tfidf_baseline_dev"
    split = json.loads((ROOT / "results" / "draft_split" / "split_ids.json").read_text())
    if not set(SELECTED) <= set(split["development"]):
        raise ValueError("Failure inspection is restricted to development queries")
    queries = {r["_id"]: r["text"] for r in pq.read_table(ROOT / "data" / "raw" / "queries.parquet").to_pylist()}
    judgments = {qid: {} for qid in SELECTED}
    with (ROOT / "data" / "raw" / "qrels" / "train.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query-id"] in judgments:
                judgments[row["query-id"]][row["corpus-id"]] = int(row["score"])
    with (output / "per_query.tsv").open() as stream:
        metrics = {r["query_id"]: r for r in csv.DictReader(stream, delimiter="\t") if r["query_id"] in SELECTED}
    saved = {qid: [] for qid in SELECTED}
    with (ROOT / "results" / "runs" / "scifact_tfidf_baseline_dev" / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query_id"] in saved:
                saved[row["query_id"]].append(row)
    engine = SearchEngine()
    columns = engine.vectorizer.get_feature_names_out()
    row_by_id = {doc: i for i, doc in enumerate(engine.document_ids)}
    cases = []
    for qid, annotation in SELECTED.items():
        query_vector = engine.vectorizer.transform([queries[qid]])
        query_tokens = set(engine.vectorizer.build_analyzer()(queries[qid]))
        complete = rank_positive_scores(engine.matrix, query_vector, engine.document_ids, len(engine.document_ids))
        ranks = {engine.document_ids[row]: (rank, score) for rank, (row, score) in enumerate(complete, 1)}
        if [engine.document_ids[row] for row, _ in complete[:100]] != [r["document_id"] for r in saved[qid]]:
            raise ValueError("Diagnostic rerun order differs from saved top 100")
        if any(not math.isclose(ranks[r["document_id"]][1], float(r["score"]), abs_tol=1e-12, rel_tol=1e-12) for r in saved[qid]):
            raise ValueError("Diagnostic scores disagree with saved run")

        def evidence(doc_id):
            row = row_by_id[doc_id]
            doc = engine.documents[row]
            product = engine.matrix.getrow(row).multiply(query_vector).tocsr()
            strongest = sorted(zip(product.indices, product.data), key=lambda pair: (-pair[1], pair[0]))[:10]
            text_tokens = set(engine.vectorizer.build_analyzer()(doc["title"] + "\n" + doc["text"]))
            rank, score = ranks.get(doc_id, (None, 0.0))
            saved_rank = next((int(r["rank"]) for r in saved[qid] if r["document_id"] == doc_id), None)
            return dict(document_id=doc_id, title=doc["title"], abstract=doc["text"],
                        supplied_relevance=judgments[qid].get(doc_id),
                        judgment_status="supplied relevant" if judgments[qid].get(doc_id, 0) >= 1 else "unjudged" if doc_id not in judgments[qid] else "explicit nonrelevant",
                        rank_in_saved_top100=saved_rank, diagnostic_rank_among_positive_scores=rank,
                        diagnostic_cosine=score,
                        query_terms_missing_from_paper=sorted(query_tokens - text_tokens),
                        strongest_score_contributions=[dict(term=str(columns[col]), contribution=float(weight)) for col, weight in strongest])

        cases.append(dict(query_id=qid, query=queries[qid], **annotation,
                          metrics={name: float(metrics[qid][name]) for name in ("nDCG@10", "Recall@100", "RR@10")},
                          unknown_query_terms=sorted(query_tokens - engine.vectorizer.vocabulary_.keys()),
                          expected_papers=[evidence(doc) for doc, grade in judgments[qid].items() if grade >= 1],
                          returned_top3=[evidence(r["document_id"]) for r in saved[qid][:3]]))
    report = dict(selection="Three illustrative weaknesses chosen after development evaluation: an absent top-100 match, acronym/word-form mismatch, and an outside-top-10 match. They are not a representative sample or a frequency estimate.",
                  diagnostic_policy="Same fitted index, tokenizer and scoring settings. Full positive-score ranks inspected only for these three development queries; saved rankings unchanged. Diagnostic score agreement checked to 1e-12.",
                  qrels_caveat="Expected means listed in supplied BEIR judgments, not independently verified evidence or factual agreement. Unjudged returned papers are not relabeled irrelevant.",
                  search_configuration_changed=False, final_queries_inspected=False,
                  index_config_sha256=engine.config_sha256,
                  evaluation_aggregate_sha256=hashlib.sha256((output / "aggregate.json").read_bytes()).hexdigest(),
                  diagnostic_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=cases)
    (output / "weak_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Three weak development results", "", report["selection"], "", report["diagnostic_policy"], "", report["qrels_caveat"]]
    for case in cases:
        lines += ["", f"## Query {case['query_id']}: {case['category']}", "", f"Query: {case['query']}", "",
                  f"nDCG@10: {case['metrics']['nDCG@10']:.4f}; Recall@100: {case['metrics']['Recall@100']:.4f}; reciprocal rank @10: {case['metrics']['RR@10']:.4f}.", "", "### Supplied expected papers", ""]
        for doc in case["expected_papers"]:
            lines += [f"- {doc['document_id']}: {doc['title']} (diagnostic rank {doc['diagnostic_rank_among_positive_scores']}; saved top-100 rank {doc['rank_in_saved_top100']}).", "", doc["abstract"], ""]
        lines += ["### First three returned papers", ""]
        for doc in case["returned_top3"]:
            lines += [f"- Rank {doc['rank_in_saved_top100']}, {doc['document_id']}: {doc['title']} ({doc['judgment_status']})."]
        lines += ["", "### Explanation", "", case["explanation"], "", case["interpretation"], "",
                  "Possible later investigation (not implemented): " + case["possible_followup"], "",
                  "The companion weak_results.json contains full returned abstracts and token-level score contributions."]
    (output / "WEAK_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps([dict(query_id=c["query_id"], metrics=c["metrics"], expected_ranks=[d["diagnostic_rank_among_positive_scores"] for d in c["expected_papers"]]) for c in cases], indent=2))


if __name__ == "__main__":
    main()
