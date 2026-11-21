"""Validate the full SciFact corpus and references, without running retrieval."""

import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from compare_queries import load_inputs


def main():
    root = Path(__file__).resolve().parent
    raw = root / "data" / "raw"
    documents = pq.read_table(raw / "corpus.parquet", columns=["_id", "title", "text"]).to_pylist()
    ids = [row["_id"] for row in documents]
    errors = []
    if len(documents) != 5183:
        errors.append(f"Expected 5183 documents, found {len(documents)}")
    if any(not isinstance(key, str) or not key.strip() for key in ids):
        errors.append("Document IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        errors.append("Duplicate document IDs")
    if any(not isinstance(row["title"], str) for row in documents):
        errors.append("Non-string or null title")
    if any(not isinstance(row["text"], str) or not row["text"].strip() for row in documents):
        errors.append("Non-string, null or empty abstract")
    queries, splits = load_inputs(raw)
    doc_ids = set(ids)
    qrel_checks = {}
    for split in ("train", "test"):
        with (raw / "qrels" / f"{split}.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        pairs = [(row["query-id"], row["corpus-id"]) for row in rows]
        missing_docs = sorted({doc for _, doc in pairs} - doc_ids)
        missing_queries = sorted({query for query, _ in pairs} - queries.keys())
        duplicates = len(pairs) - len(set(pairs))
        qrel_checks[split] = dict(rows=len(rows), queries=len(splits[split]),
                                 referenced_documents=len({doc for _, doc in pairs}),
                                 missing_document_ids=missing_docs, missing_query_ids=missing_queries,
                                 duplicate_query_document_pairs=duplicates)
        if missing_docs or missing_queries or duplicates:
            errors.append(f"Invalid qrel references or duplicate pairs in {split}")
    working = json.loads((root / "results" / "draft_split" / "split_ids.json").read_text())
    groups = {role: set(keys) for role, keys in working.items()}
    if (set.union(*groups.values()) != set(queries)
            or sum(map(len, groups.values())) != len(queries)
            or groups["final"] != splits["test"]
            or not groups["development"] <= splits["train"]
            or not groups["set_aside"] <= splits["train"]):
        errors.append("Working query groups do not partition the original queries correctly")
    # The query records and judgments must still match the reviewed inputs.
    original = json.loads((root / "results" / "query_overlap" / "summary.json").read_text())
    for name, expected in original["input_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            errors.append(f"Reviewed input changed: {name}")
    report = dict(status="PASS" if not errors else "FAIL", errors=errors,
                  corpus=dict(documents=len(documents), unique_document_ids=len(doc_ids),
                              empty_titles=sum(not row["title"] for row in documents),
                              empty_abstracts=sum(not row["text"] for row in documents)),
                  queries=len(queries), qrels=qrel_checks,
                  working_groups={role: len(keys) for role, keys in groups.items()},
                  retrieval_or_evaluation_run=False,
                  final_judgments_usage="ID-reference validation only; no ranking or metric calculation",
                  corpus_source="https://huggingface.co/datasets/BeIR/scifact/resolve/59b30fe/corpus/corpus-00000-of-00001.parquet",
                  corpus_sha256=hashlib.sha256((raw / "corpus.parquet").read_bytes()).hexdigest())
    output = root / "results" / "data_validation.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
