"""Shared input, metric and paired-uncertainty rules for fixed and exploratory runs."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# The pipeline installs the shared SciFact source path, preserving actual reuse.
from tfidf_pipeline import TfidfPipeline
from evaluate import library_metrics

ROOT = Path(__file__).resolve().parent
LABELS = {"nDCG@10": "nDCG@10", "Recall@100": "Recall@100", "MRR@10": "RR@10"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_tsv(path, rows, fields=None):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_inputs():
    manifest = json.loads((ROOT / "results/download_manifest.json").read_text())
    for item in manifest["archive_members"]:
        if sha(ROOT / item["local_path"]) != item["sha256"]:
            raise ValueError("Raw dataset changed")
    queries = [json.loads(line) for line in (ROOT / "data/raw/queries.jsonl").read_text().splitlines()]
    queries.sort(key=lambda q: int(q["_id"]))
    ids = {q["_id"] for q in queries}
    if len(queries) != 50 or len(ids) != 50:
        raise ValueError("All 50 unique queries required")
    judgments, skipped = defaultdict(dict), []
    seen = set()
    with (ROOT / "data/raw/qrels/test.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid, doc, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in ids or (qid, doc) in seen or grade not in (-1, 0, 1, 2):
                raise ValueError("Invalid or duplicate supplied judgment")
            seen.add((qid, doc))
            if grade == -1:
                skipped.append(row)
            else:
                judgments[qid][doc] = grade
    if len(skipped) != 2 or set(judgments) != ids or any(not any(g >= 1 for g in d.values()) for d in judgments.values()):
        raise ValueError("Judgment coverage or sentinel inventory changed")
    return queries, dict(judgments), skipped


def clusters(queries, judgments):
    parent = {q["_id"]: q["_id"] for q in queries}
    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q
    seen = {}
    for q in queries:
        qid = q["_id"]
        for doc, grade in judgments[qid].items():
            if grade >= 1:
                if doc in seen:
                    parent[find(qid)] = find(seen[doc])
                seen[doc] = qid
    groups = defaultdict(list)
    for i, q in enumerate(queries):
        groups[find(q["_id"])].append(i)
    return list(groups.values())


def paired(deltas, groups):
    values = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(20261116)
    selected = rng.integers(0, len(values), size=(5000, len(values)))
    interval = np.quantile(values[selected].mean(axis=1), [.025, .975]).tolist()
    cluster_interval = None
    if len(groups) >= 2:
        sums = np.array([values[g].sum() for g in groups])
        sizes = np.array([len(g) for g in groups])
        selected = rng.integers(0, len(groups), size=(5000, len(groups)))
        cluster_interval = np.quantile(sums[selected].sum(axis=1) / sizes[selected].sum(axis=1), [.025, .975]).tolist()
    return dict(mean_delta=float(values.mean()), query_paired_percentile_95=interval,
                shared_paper_cluster_percentile_95=cluster_interval, clusters=len(groups),
                cluster_note="Not estimable: fewer than two connected groups" if len(groups) < 2 else "Sensitivity analysis; shared-paper groups do not capture every dependence",
                wins=int(np.count_nonzero(values > 1e-12)), ties=int(np.count_nonzero(np.abs(values) <= 1e-12)),
                regressions=int(np.count_nonzero(values < -1e-12)), draws=5000, seed=20261116)
