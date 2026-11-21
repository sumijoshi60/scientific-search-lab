"""Explain low cosine numbers using protected baseline artifacts, without changing scores."""

import csv
import json
import math
from collections import defaultdict

import numpy as np

from search import ROOT, SearchEngine
from run_experiments import BASE_RUN, EXPERIMENTS, protected_check, write_json


def main():
    protected_check()
    query_rows = [json.loads(line) for line in (BASE_RUN / "queries.jsonl").read_text().splitlines()]
    texts = {row["query_id"]: row["text"] for row in query_rows}
    selected = set(texts)
    judgments = defaultdict(set)
    with (ROOT / "data/raw/qrels/train.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["query-id"] in selected and int(row["score"]) >= 1:
                judgments[row["query-id"]].add(row["corpus-id"])
    first = []
    with (BASE_RUN / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["rank"] == "1":
                first.append(dict(query_id=row["query_id"], document_id=row["document_id"],
                                  cosine=float(row["score"]), listed_relevant=row["document_id"] in judgments[row["query_id"]]))
    engine = SearchEngine()
    query = "diffusion imaging newborn brain"
    result = engine.search(query, 1)
    doc_id = result["results"][0]["document_id"]
    row = engine.document_ids.index(doc_id)
    doc_vector = engine.matrix.getrow(row)
    q_vector = engine.vectorizer.transform([query])
    shared = set(q_vector.indices) & set(doc_vector.indices)
    matched_mass = math.fsum(float(doc_vector[0, col]) ** 2 for col in shared)
    terms = engine.vectorizer.get_feature_names_out()
    contribution = doc_vector.multiply(q_vector).tocsr()
    self_cosine = float((doc_vector @ doc_vector.T)[0, 0])
    if not math.isclose(self_cosine, 1, abs_tol=1e-12) or result["results"][0]["score"] > math.sqrt(matched_mass) + 1e-12:
        raise ValueError("Cosine normalization or bound check failed")
    def describe(record):
        doc = engine.documents[engine.document_ids.index(record["document_id"])]
        return dict(record, query=texts[record["query_id"]], title=doc["title"])
    scores = np.array([r["cosine"] for r in first])
    diagnostic = dict(
        explanation="Cosine is the angle-based alignment of L2-normalized vocabulary vectors, not probability or percent accuracy. Short queries activate few dimensions; full abstracts contain many other weighted dimensions, so useful matches need not approach 1.",
        checks=dict(document_self_cosine=self_cosine, baseline_artifacts_validated=True),
        baseline_top1_distribution=dict(queries=len(first), mean=float(scores.mean()), median=float(np.median(scores)),
                                       minimum=float(scores.min()), maximum=float(scores.max()),
                                       at_least_0_5=int(sum(scores >= .5)), below_0_5=int(sum(scores < .5))),
        counterexamples=dict(
            listed_relevant_top1_below_0_5=sum(r["listed_relevant"] and r["cosine"] < .5 for r in first),
            unjudged_top1_at_least_0_5=sum(not r["listed_relevant"] and r["cosine"] >= .5 for r in first),
            low_score_listed_relevant=[describe(r) for r in first if r["listed_relevant"] and r["cosine"] < .2][:3],
            high_score_unjudged=[describe(r) for r in first if not r["listed_relevant"] and r["cosine"] > .7][:3],
            caveat="Unjudged does not mean confirmed irrelevant. These examples refute a universal relevance-percent interpretation, not label the papers useless."),
        geometric_example=dict(query=query, document_id=doc_id, title=engine.documents[row]["title"],
                               cosine=result["results"][0]["score"], query_nonzero_features=q_vector.nnz,
                               document_nonzero_features=doc_vector.nnz, shared_features=len(shared),
                               fraction_of_document_squared_weight_in_query_dimensions=matched_mass,
                               maximum_possible_cosine_for_this_fixed_document_and_query_support=math.sqrt(matched_mass),
                               word_contributions=[dict(term=str(terms[col]), contribution=float(value))
                                                   for col, value in zip(contribution.indices, contribution.data)]),
        other_causes="Raw TF overweights repetition; exact tokenization misses aliases and word forms; common words still participate; title/body weighting and vocabulary representation change geometry. These are hypotheses tested separately in the experiment plan.",
        decision="Optimize held-out relevance ranking, not a chosen cosine threshold. No score inflation, rescaling, final evaluation, or app change performed.",
        protected_files_verified=protected_check())
    write_json(EXPERIMENTS / "cosine_diagnosis.json", diagnostic)
    print(json.dumps(diagnostic, indent=2))


if __name__ == "__main__":
    main()
