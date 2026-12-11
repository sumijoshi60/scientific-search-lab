"""Validate a null-only full-text patch and recompute bounds from saved rankings.

This offline script never searches, reranks, reads credentials, or calls an API.
Run only after fulltext_patch.json contains all 578 eligible baseline-null pairs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
EVAL = ROOT / "results/new_questions_stage_eval_v1"
# The frozen manifest includes old bytecode as well as source files.
sys.dont_write_bytecode = True
sys.path.insert(0, str(EVAL))
from unknown_metrics import metric_bounds, paired_delta_bounds

STAGES = ("bm25", "minilm", "haiku")
PAIRS = (("bm25", "minilm"), ("minilm", "haiku"), ("bm25", "haiku"))
BOUND_KEYS = ("ndcg_min", "ndcg_max", "mrr_min", "mrr_max")
TOLERANCE = 1e-10
PATCH_FIELDS = {"query_id", "paper_id", "grade", "status", "evidence_excerpt", "rationale", "uncertainty",
                "evidence_scope", "source_path", "source_url", "source_sha256", "source_locator"}
REQUIRED_PATCH_FIELDS = PATCH_FIELDS - {"source_path", "source_url", "source_sha256", "source_locator"}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: ("null" if row.get(field) is None else
                                     json.dumps(row[field], ensure_ascii=False) if isinstance(row[field], (list, dict))
                                     else row[field]) for field in fields})


def check_protected(manifest):
    require(isinstance(manifest, dict) and len(manifest) == 670, "Expected the frozen 670-file protection manifest")
    for name, expected in manifest.items():
        path = (BASE / name).resolve()
        require(path.is_relative_to(BASE.resolve()) and path.is_file(), f"Invalid/missing protected file: {name}")
        require(sha(path) == expected, f"Protected source, ranking, code, or judgment changed: {name}")


def source_path(value):
    require(isinstance(value, str) and bool(value.strip()), "A new non-null grade requires source_path")
    supplied = Path(value)
    if supplied.is_absolute():
        path = supplied.resolve()
    elif supplied.parts and supplied.parts[0] in ("sources", "evidence"):
        path = (HERE / supplied).resolve()
    else:
        path = (BASE / supplied).resolve()
    allowed = path.is_relative_to(HERE.resolve()) and any(
        path.is_relative_to((HERE / folder).resolve()) for folder in ("sources", "evidence")
    )
    require(allowed and path.is_file() and path.suffix.lower() == ".json",
            "Evidence source must be an existing JSON file under this run's sources/ or evidence/")
    return path


def load_bindings(path, eligible_paper_ids):
    """Bind corpus identities to parent-verified immutable retrieval evidence."""
    records = read(path)
    require(isinstance(records, list), "evidence_sources.json must be a list")
    fields = {"paper_id", "source_path", "source_sha256", "source_url", "identity_verified", "version_verified",
              "retrieval_record_path", "retrieval_record_sha256"}
    bindings, hashes = {}, {}
    for row in records:
        require(isinstance(row, dict) and fields <= set(row), "Incomplete verified-source binding")
        paper_id = row["paper_id"]
        require(paper_id in eligible_paper_ids and paper_id not in bindings, "Ineligible/duplicate source-binding paper ID")
        require(row["identity_verified"] is True and row["version_verified"] is True,
                "A source binding must affirm identity and version verification")
        source = source_path(row["source_path"])
        require(sha(source) == row["source_sha256"], f"Bound source bytes changed: {paper_id}")
        url = row["source_url"]
        require(isinstance(url, str) and urlparse(url).scheme in ("http", "https") and bool(urlparse(url).netloc),
                "A verified-source binding requires its primary source URL")
        supplied = Path(row["retrieval_record_path"])
        retrieval = (supplied if supplied.is_absolute() else BASE / supplied).resolve()
        require(retrieval.is_relative_to(HERE.resolve())
                and retrieval.is_relative_to((HERE / "retrieval_records").resolve())
                and retrieval.suffix.lower() == ".json" and retrieval.is_file(),
                "Retrieval record must be JSON inside this run's retrieval_records/")
        require(retrieval.name == f"{paper_id}.json", "Retrieval record filename must identify its corpus paper ID")
        require(sha(retrieval) == row["retrieval_record_sha256"], f"Retrieval-record hash mismatch: {paper_id}")
        retrieved = read(retrieval)
        require(isinstance(retrieved, dict), "Retrieval record must be an object")
        if "paper_id" in retrieved:
            require(retrieved["paper_id"] == paper_id, "Retrieval record belongs to another paper")
        normalized = copy.deepcopy(row)
        normalized["source_path"] = str(source.relative_to(BASE))
        normalized["retrieval_record_path"] = str(retrieval.relative_to(BASE))
        bindings[paper_id] = normalized
        for actual, digest in ((source, row["source_sha256"]), (retrieval, row["retrieval_record_sha256"])):
            name = str(actual.relative_to(BASE))
            require(name not in hashes or hashes[name] == digest, "Conflicting hashes for a reused source")
            hashes[name] = digest
    return bindings, hashes


def validate_binding(patch, bindings):
    paper_id = patch["paper_id"]
    require(paper_id in bindings, f"No identity/version-verified source binding for {paper_id}")
    expected = bindings[paper_id]
    canonical = str(source_path(patch.get("source_path")).relative_to(BASE))
    require(canonical == expected["source_path"] and patch.get("source_sha256") == expected["source_sha256"]
            and patch.get("source_url") == expected["source_url"],
            f"Patch evidence does not match its paper's immutable verified source binding: {paper_id}")
    return canonical


def validate_evidence(patch, source_cache):
    """Verify local source bytes, locator and exact <=25-word quotation."""
    path = source_path(patch.get("source_path"))
    expected_hash = patch.get("source_sha256")
    require(isinstance(expected_hash, str) and re.fullmatch(r"[0-9a-f]{64}", expected_hash), "Missing/invalid source SHA256")
    if path not in source_cache:
        content = path.read_bytes()
        source_cache[path] = {"sha256": hashlib.sha256(content).hexdigest(), "document": json.loads(content)}
    cached = source_cache[path]
    require(cached["sha256"] == expected_hash, f"Evidence source hash mismatch: {path.name}")
    source = cached["document"]
    require(isinstance(source, dict) and isinstance(source.get("blocks"), list) and source["blocks"],
            f"Full-text source lacks located blocks: {path.name}")
    blocks = source["blocks"]
    locators = []
    for block in blocks:
        require(isinstance(block, dict) and {"locator", "kind", "section_path", "text"} <= set(block),
                f"Incomplete source block: {path.name}")
        require(isinstance(block["locator"], str) and block["locator"]
                and isinstance(block["kind"], str) and isinstance(block["text"], str)
                and isinstance(block["section_path"], (str, list)), f"Invalid source block types: {path.name}")
        locators.append(block["locator"])
    require(len(locators) == len(set(locators)), f"Duplicate block locators: {path.name}")
    locator = patch.get("source_locator")
    require(isinstance(locator, str) and locator in locators, f"Evidence locator absent from source: {path.name}")
    block = blocks[locators.index(locator)]
    require(block["kind"].strip().casefold() not in {"title", "abstract", "reference", "references", "bibliography", "citation"},
            "A new full-text grade cannot rely on a title, abstract or reference block")
    quote = patch["evidence_excerpt"]
    require(isinstance(quote, str) and bool(quote.strip()) and len(quote.split()) <= 25,
            "A new grade requires a nonempty exact quotation of at most 25 words")
    require(quote in block["text"], f"Evidence quotation is not in the located full-text block: {path.name}/{locator}")
    url = patch.get("source_url")
    require(isinstance(url, str) and urlparse(url).scheme in ("http", "https") and bool(urlparse(url).netloc),
            "A new non-null grade requires the primary source URL")
    scope = patch["evidence_scope"]
    require(scope == "verified_full_text" or
            (isinstance(scope, str) and scope.startswith("verified_full_text") and "supplement" in scope),
            "New grades require verified_full_text or explicit verified full-text/supplement scope")
    return str(path.relative_to(BASE)), expected_hash


def merge_patch(baseline, patch, expected_eligible=578, bindings=None):
    require(isinstance(baseline, list) and isinstance(patch, list), "Baseline and fulltext_patch.json must be lists")
    original = {}
    for row in baseline:
        require(isinstance(row, dict), "Invalid baseline row")
        key = (row["query_id"], row["paper_id"])
        require(key not in original, f"Duplicate baseline pair: {key}")
        require(row["grade"] is None or (type(row["grade"]) is int and row["grade"] in (0, 1, 2)), "Invalid baseline grade")
        original[key] = row
    eligible = {key for key, row in original.items() if row["grade"] is None}
    require(len(eligible) == expected_eligible and len(patch) == expected_eligible,
            f"Patch must contain exactly the {expected_eligible} eligible baseline-null pairs")
    patch_by_pair, sources = {}, {}
    bindings = {} if bindings is None else bindings
    for row in patch:
        require(isinstance(row, dict) and REQUIRED_PATCH_FIELDS <= set(row) and set(row) <= PATCH_FIELDS,
                "Patch row has missing or unauthorized fields")
        key = (row["query_id"], row["paper_id"])
        require(key in eligible and key not in patch_by_pair, f"Ineligible or duplicate patch pair: {key}")
        grade = row["grade"]
        require(grade is None or (type(grade) is int and grade in (0, 1, 2)), f"Invalid patch grade: {key}")
        for field in ("evidence_excerpt", "rationale", "uncertainty", "evidence_scope"):
            require(isinstance(row[field], str), f"Patch field must be a string: {key}/{field}")
        require(bool(row["rationale"].strip()), f"Patch requires a rationale: {key}")
        updated = copy.deepcopy(row)
        if grade is None:
            require(row["status"] == "needs_review", f"Unresolved patch must remain needs_review: {key}")
            if row.get("source_path") not in (None, ""):
                updated["source_path"] = validate_binding(row, bindings)
        else:
            require(row["status"] == "graded", f"Non-null patch must be graded: {key}")
            validate_binding(row, bindings)
            canonical_path, digest = validate_evidence(row, sources)
            updated["source_path"], updated["source_sha256"] = canonical_path, digest
        patch_by_pair[key] = updated
    require(set(patch_by_pair) == eligible, "Patch pair inventory differs from baseline-null inventory")
    merged = []
    for row in baseline:
        key = (row["query_id"], row["paper_id"])
        updated = copy.deepcopy(row)
        if key in eligible:
            updated.update(patch_by_pair[key])
            # Provenance stays AI-only even where full text resolves uncertainty.
            updated["assessor_type"] = "AI"
            updated["human_validated"] = False
        merged.append(updated)
    require(len(merged) == len(baseline) and {(r["query_id"], r["paper_id"]) for r in merged} == set(original),
            "Merge added or removed judgment pairs")
    old_known = [row for row in baseline if row["grade"] is not None]
    new_known_original = [row for row in merged if (row["query_id"], row["paper_id"]) not in eligible]
    require(old_known == new_known_original, "An existing non-null judgment dictionary changed")
    require(all(row.get("assessor_type") == "AI" and row.get("human_validated") is False for row in merged),
            "Judgment provenance must stay AI-only and not human validated")
    return merged, sources, {"baseline_pairs": len(baseline), "eligible_pairs": len(eligible),
        "baseline_non_null_preserved": len(old_known), "preserved_non_null_dictionaries_sha256": object_sha(old_known),
        "resolved": sum(row["grade"] is not None for row in patch),
        "remaining_unknown": sum(row["grade"] is None for row in patch),
        "new_grade_counts": dict(Counter(str(row["grade"]) for row in patch if row["grade"] is not None)),
        "patch_status_counts": dict(Counter(row["status"] for row in patch)), "verified_source_files": len(sources),
        "verified_source_paper_bindings": len(bindings)}


def labels_by_query(rows, expected_ids):
    labels = defaultdict(dict)
    for row in rows:
        require(row["query_id"] in expected_ids, "Unexpected judgment query ID")
        labels[row["query_id"]][row["paper_id"]] = row["grade"]
    require(set(labels) == set(expected_ids), "Missing judgment query ID")
    return dict(labels)


def nested(before, after, context):
    for metric in ("ndcg", "mrr"):
        old_low, old_high = before[metric + "_min"], before[metric + "_max"]
        new_low, new_high = after[metric + "_min"], after[metric + "_max"]
        require(all(math.isfinite(value) for value in (old_low, old_high, new_low, new_high)),
                f"Nonfinite metric interval: {context}/{metric}")
        require(new_low >= old_low - TOLERANCE and new_high <= old_high + TOLERANCE
                and new_low <= new_high + TOLERANCE, f"New interval is not nested in old interval: {context}/{metric}")


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def summarize(query_rows, version):
    result = {"query_count": 50, "gain": "linear relevance 0/1/2", "discount": "1/log2(rank+1)", "cutoff": 10,
              "pool_conditional": True, "interval_type": "exact missing-label completion bounds, not confidence intervals",
              "stages": {}, "paired_deltas": {}}
    for stage in STAGES:
        rows = [row["stages"][stage][version] for row in query_rows]
        result["stages"][stage] = {**{key: mean(row[key] for row in rows) for key in BOUND_KEYS},
            "judged_top10_slots": sum(row["judged_at10"] for row in rows),
            "unknown_top10_slots": sum(row["unknown_at10"] for row in rows),
            "judged_fraction_at10": sum(row["judged_at10"] for row in rows) / 500,
            "queries_with_unknown_at10": sum(row["unknown_at10"] > 0 for row in rows)}
    for a, b in PAIRS:
        name = f"{b}_minus_{a}"
        rows = [row["paired_deltas"][name][version] for row in query_rows]
        result["paired_deltas"][name] = {**{key: mean(row[key] for row in rows) for key in BOUND_KEYS},
            "query_count": 50, "direction": "b_minus_a", "max_unknown_union": max(row["unknown_union"] for row in rows)}
    return result


def compare_saved(before, saved):
    for group in ("stages", "paired_deltas"):
        require(set(before[group]) == set(saved[group]), f"Saved primary inventory differs: {group}")
        for name in before[group]:
            for key in BOUND_KEYS:
                require(math.isclose(before[group][name][key], saved[group][name][key], rel_tol=0, abs_tol=TOLERANCE),
                        f"Recomputed baseline differs from saved baseline: {group}/{name}/{key}")


def report_text(result):
    counts = result["judgment_extension"]
    lines = ["# Full-text extension of the AI-judged evaluation", "",
        f"Verified full-text evidence resolved **{counts['resolved']} of 578** previously unknown query–paper labels; "
        f"**{counts['remaining_unknown']} remain unknown**. The original 1,901 non-null judgment dictionaries are preserved exactly. "
        "All source judgments remain AI-only and have not been human validated.", "",
        "All50 questions and all saved BM25, MiniLM and Haiku rankings are unchanged. This is a null-only evidence extension: "
        "no new search, reranking, retry, model/prompt change or API spending occurred. "
        "The relevance guides remain fixed; the evidence scope now additionally permits verified primary full text for the original null records.", "",
        "## Before and after missing-label bounds", "",
        "Ranges are exact pool-conditional bounds over the remaining unknown 0/1/2 labels, **not confidence intervals**. "
        "nDCG@10 uses linear gains and recalculates IDCG over the whole pooled label set. MRR@10 treats grades≥1 as relevant. "
        "Every new per-query and macro interval was checked to lie inside its original interval within1e-10. "
        "The bounds do not cover AI-label mistakes or documents outside the pool.", "",
        "| Stage | Metric | Original bounds | Full-text extension bounds |", "|---|---|---:|---:|"]
    for stage in STAGES:
        old, new = result["primary_before"]["stages"][stage], result["primary"]["stages"][stage]
        for metric, label in (("ndcg", "nDCG@10"), ("mrr", "MRR@10")):
            lines.append(f"| {stage} | {label} | [{old[metric+'_min']:.4f}, {old[metric+'_max']:.4f}] | "
                         f"[{new[metric+'_min']:.4f}, {new[metric+'_max']:.4f}] |")
    lines += ["", "Paired differences below use the same hypothetical labels within each query and average exact per-query bounds across all50 questions.", "",
              "| Later − earlier | Metric | Original paired bounds | Full-text extension paired bounds |", "|---|---|---:|---:|"]
    for name in result["primary"]["paired_deltas"]:
        old, new = result["primary_before"]["paired_deltas"][name], result["primary"]["paired_deltas"][name]
        for metric, label in (("ndcg", "nDCG@10"), ("mrr", "MRR@10")):
            lines.append(f"| {name} | {label} | [{old[metric+'_min']:.4f}, {old[metric+'_max']:.4f}] | "
                         f"[{new[metric+'_min']:.4f}, {new[metric+'_max']:.4f}] |")
    lines += ["", "## Evidence and preservation", "",
        f"Every new non-null label has an exact quote of at most25 words, a unique block locator and a checked source-file SHA256. "
        f"The extension uses {counts['verified_source_files']} verified local full-text source files. "
        "Each supplied source matches its corpus paper's unique identity/version-verified binding and immutable retrieval-record hash; "
        "aliases may share a source without merging corpus identities. "
        "Unavailable, ambiguous or insufficient sources remain unresolved. New grades are not inferred from abstracts or citation/reference blocks. "
        "Original title/abstract grades remain unchanged, so the new judgment version combines those preserved grades with explicit full-text evidence for resolved nulls.", "",
        "The frozen 670-file protection manifest was rechecked, including old code, all earlier labels, original comparisons and saved rankings. "
        "The baseline labels and ranking TSV retain their original hashes. Sources and input patch were checked unchanged during recomputation. "
        "patch_verification.json records source hashes, input/output hashes, pair counts and interval-nesting checks.", "",
        "## Latency, cost and scope", "",
        "Latency and cost fields are copied unchanged from the original saved comparison; they are not newly measured. "
        "There are no retry/cost changes and no secondary subset reselection or new point-score claims. "
        "The existing42-question conditional-reference result is left in its original report. No corpus-wide recall or human-validated accuracy is claimed.", "",
        "Artifacts: ai_relevance_judgments_v2.json/csv, ai_qrels_v2.tsv (graded pairs only), ungraded_v2.csv, "
        "comparison_v2.json, per_query_metrics_v2.json/csv, patch_verification.json.", ""]
    return "\n".join(lines)


def self_check():
    labels = {"a": 1, "b": None, "c": None}
    completion = {"a": 1, "b": 2, "c": None}
    ranking_a, ranking_b = ["a", "b", "c"], ["b", "a", "c"]
    for ranking in (ranking_a, ranking_b):
        nested(metric_bounds(labels, ranking), metric_bounds(completion, ranking), "fixture")
    nested(paired_delta_bounds(labels, ranking_a, ranking_b), paired_delta_bounds(completion, ranking_a, ranking_b), "paired fixture")
    snapshot = copy.deepcopy(labels)
    metric_bounds(labels, ranking_a)
    require(labels == snapshot, "Metric helper mutated labels")
    try:
        nested({"ndcg_min": 0.2, "ndcg_max": 0.5, "mrr_min": 0, "mrr_max": 1},
               {"ndcg_min": 0.1, "ndcg_max": 0.5, "mrr_min": 0, "mrr_max": 1}, "invalid fixture")
    except ValueError:
        pass
    else:
        raise AssertionError("Nesting validator accepted an expanded interval")
    baseline = [{"query_id": "Q", "paper_id": "known", "grade": 2, "assessor_type": "AI", "human_validated": False},
                {"query_id": "Q", "paper_id": "unknown", "grade": None, "assessor_type": "AI", "human_validated": False}]
    patch = [{"query_id": "Q", "paper_id": "unknown", "grade": None, "status": "needs_review", "evidence_excerpt": "",
              "rationale": "Full text unavailable.", "uncertainty": "Unresolved", "evidence_scope": "unavailable"}]
    merged, _, counts = merge_patch(baseline, patch, expected_eligible=1)
    require(merged[0] == baseline[0] and counts["remaining_unknown"] == 1, "Null-only merge fixture failed")
    return {"status": "passed", "checks": ["individual nesting", "paired nesting", "expanded interval rejection",
            "helper immutability", "null-only merge", "known dictionary preservation"], "files_written": 0, "API_calls": 0}


def main():
    protocol_path, patch_path = HERE / "protocol.json", HERE / "fulltext_patch.json"
    bindings_path = HERE / "evidence_sources.json"
    manifest_path = HERE / "protected_before.json"
    protocol, manifest = read(protocol_path), read(manifest_path)
    check_protected(manifest)
    require(protocol["eligible_pairs"] == 578 and protocol["old_artifacts_preserved"] is True
            and protocol["paid_API_calls"] == 0, "Full-text extension protocol changed")
    baseline_path = (BASE / protocol["baseline_labels"]).resolve()
    require(baseline_path.is_relative_to(BASE.resolve()) and sha(baseline_path) == protocol["baseline_labels_sha256"], "Baseline label hash mismatch")
    require(sha(EVAL / "rankings.tsv") == protocol["baseline_rankings_sha256"], "Baseline ranking TSV hash mismatch")
    require(patch_path.is_file() and bindings_path.is_file(), "fulltext_patch.json or evidence_sources.json is not ready")
    initial_hashes = {str(p.relative_to(BASE)): sha(p) for p in (protocol_path, manifest_path, patch_path, bindings_path, HERE / "inventory.json", baseline_path,
                      EVAL / "comparison.json", EVAL / "protocol.json", EVAL / "rankings.tsv", EVAL / "unknown_metrics.py")}
    baseline, patch = read(baseline_path), read(patch_path)
    eligible_paper_ids = {row["paper_id"] for row in baseline if row["grade"] is None}
    inventory = read(HERE / "inventory.json")
    require(isinstance(inventory, list) and len(inventory) == len(eligible_paper_ids) == protocol["corpus_paper_ids"]
            and {row["paper_id"] for row in inventory} == eligible_paper_ids, "Frozen paper inventory differs from eligible baseline records")
    bindings, binding_hashes = load_bindings(bindings_path, eligible_paper_ids)
    merged, source_cache, counts = merge_patch(baseline, patch, bindings=bindings)
    require(counts["baseline_non_null_preserved"] == 1901 and counts["baseline_pairs"] == 2479, "Frozen baseline judgment inventory differs")
    old_comparison = read(EVAL / "comparison.json")
    old_protocol = read(EVAL / "protocol.json")
    ids = old_comparison["query_ids"]
    require(ids == [f"DRAFT-{i:02}" for i in range(1, 51)] and len(ids) == 50, "Exactly the frozen50 query IDs are required")
    require({p.stem for p in (EVAL / "queries").glob("*.json")} == set(ids), "Saved query inventory changed")
    old_labels, new_labels = labels_by_query(baseline, ids), labels_by_query(merged, ids)
    question_text = {q["query_id"]: q["text"] for q in old_protocol["questions"]}
    per_query, ranking_hashes = [], {}
    nesting_checks = 0
    for qid in ids:
        path = EVAL / "queries" / f"{qid}.json"
        ranking_hashes[str(path.relative_to(BASE))] = sha(path)
        saved = read(path)
        require(saved["query_id"] == qid and saved["query"] == question_text[qid], "Saved question text changed")
        rankings = saved["rankings"]
        require(set(rankings) == set(STAGES), "Saved stage inventory changed")
        require(all(len(rankings[s]) == len(set(rankings[s])) == 100 for s in STAGES), "Invalid saved100 ranking")
        require(set(rankings["bm25"]) == set(rankings["minilm"]) == set(rankings["haiku"]), "Candidate membership differs")
        require(set(rankings["haiku"][:20]) == set(rankings["minilm"][:20])
                and rankings["haiku"][20:] == rankings["minilm"][20:], "Haiku membership/tail differs")
        row = {"query_id": qid, "query": question_text[qid], "stages": {}, "paired_deltas": {}}
        for stage in STAGES:
            before, after = metric_bounds(old_labels[qid], rankings[stage]), metric_bounds(new_labels[qid], rankings[stage])
            nested(before, after, f"{qid}/{stage}")
            nesting_checks += 2
            row["stages"][stage] = {"before": before, "after": after}
        for a, b in PAIRS:
            name = f"{b}_minus_{a}"
            before = paired_delta_bounds(old_labels[qid], rankings[a], rankings[b])
            after = paired_delta_bounds(new_labels[qid], rankings[a], rankings[b])
            nested(before, after, f"{qid}/{name}")
            nesting_checks += 2
            row["paired_deltas"][name] = {"before": before, "after": after}
        per_query.append(row)
    primary_before, primary_after = summarize(per_query, "before"), summarize(per_query, "after")
    compare_saved(primary_before, old_comparison["primary"])
    for group in ("stages", "paired_deltas"):
        for name in primary_before[group]:
            nested(primary_before[group][name], primary_after[group][name], f"macro/{group}/{name}")
            nesting_checks += 2
    source_hashes = {str(path.relative_to(BASE)): value["sha256"] for path, value in source_cache.items()}
    result = {"title": "Null-only full-text extension of the AI-judged50-question evaluation", "query_ids": ids,
        "baseline_comparison_sha256": initial_hashes[str((EVAL / "comparison.json").relative_to(BASE))],
        "judgment_extension": counts, "primary_before": primary_before, "primary": primary_after,
        "latency": copy.deepcopy(old_comparison["latency"]), "cost": copy.deepcopy(old_comparison["cost"]),
        "latency_and_cost_reused_unchanged": True, "secondary_subset_reselected": False,
        "new_secondary_point_scores_claimed": False, "inference_rerun": False, "application_changes": False,
        "assessor_type": "AI", "human_validated": False, "corpus_recall_claimed": False,
        "evidence_protocol_sha256": initial_hashes[str(protocol_path.relative_to(BASE))],
        "interval_nesting_tolerance": TOLERANCE}
    require(result["latency"] == old_comparison["latency"] and result["cost"] == old_comparison["cost"], "Latency/cost changed")
    check_protected(manifest)
    for name, expected in {**initial_hashes, **source_hashes, **binding_hashes, **ranking_hashes}.items():
        require(sha(BASE / name) == expected, f"Input/evidence changed during recomputation: {name}")

    fields = list(dict.fromkeys(field for row in merged for field in row))
    write_json(HERE / "ai_relevance_judgments_v2.json", merged)
    write_csv(HERE / "ai_relevance_judgments_v2.csv", merged, fields)
    write_csv(HERE / "ungraded_v2.csv", [row for row in merged if row["grade"] is None], fields)
    with (HERE / "ai_qrels_v2.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerows((row["query_id"], 0, row["paper_id"], row["grade"]) for row in merged if row["grade"] is not None)
    write_json(HERE / "comparison_v2.json", result)
    write_json(HERE / "per_query_metrics_v2.json", {"query_count": 50, "interval_type": primary_after["interval_type"], "queries": per_query})
    flat = []
    for row in per_query:
        for group, kind in (("stages", "stage"), ("paired_deltas", "paired_delta")):
            for name, versions in row[group].items():
                flat.append({"query_id": row["query_id"], "kind": kind, "name": name,
                    **{f"{version}_{key}": values[key] for version, values in versions.items() for key in BOUND_KEYS},
                    "before_judged_at10": versions["before"].get("judged_at10", ""),
                    "after_judged_at10": versions["after"].get("judged_at10", ""),
                    "before_unknown_at10": versions["before"].get("unknown_at10", ""),
                    "after_unknown_at10": versions["after"].get("unknown_at10", "")})
    write_csv(HERE / "per_query_metrics_v2.csv", flat, list(flat[0]))
    (HERE / "REPORT.md").write_text(report_text(result))
    # Verify the actual written judgment version, rather than only the in-memory merge.
    written = read(HERE / "ai_relevance_judgments_v2.json")
    require(written == merged, "Written judgment version differs from verified merge")
    original_known_keys = {(r["query_id"], r["paper_id"]) for r in baseline if r["grade"] is not None}
    require([r for r in written if (r["query_id"], r["paper_id"]) in original_known_keys]
            == [r for r in baseline if r["grade"] is not None], "Written known dictionaries changed")
    check_protected(manifest)
    for name, expected in {**initial_hashes, **source_hashes, **binding_hashes, **ranking_hashes}.items():
        require(sha(BASE / name) == expected, f"Input/evidence changed before final verification: {name}")
    outputs = ("ai_relevance_judgments_v2.json", "ai_relevance_judgments_v2.csv", "ai_qrels_v2.tsv", "ungraded_v2.csv",
               "comparison_v2.json", "per_query_metrics_v2.json", "per_query_metrics_v2.csv", "REPORT.md")
    verification = {"status": "passed", **counts, "no_pairs_added_or_removed": True,
        "all_original_non_null_dictionaries_preserved_exactly": True, "baseline_labels_unchanged": True,
        "source_quote_word_limit": 25, "quotes_exact_in_unique_located_blocks": True,
        "sources_restricted_to_new_run_folder": True,
        "source_identity_verification": "Parent-verified paper/source bindings and immutable retrieval-record hashes checked; identity is not inferred anew by this script",
        "every_supplied_source_bound_to_its_paper": True, "one_verified_source_per_paper_checked": True,
        "protected_old_files_unchanged": len(manifest), "frozen_ranking100_per_stage_per_query": True,
        "individual_and_paired_metric_interval_nesting_checks": nesting_checks,
        "nesting_tolerance": TOLERANCE, "all_intervals_nested": True,
        "latency_and_cost_copied_unchanged": True, "secondary_subset_reselected": False,
        "assessor_type": "AI", "human_validated": False, "API_calls": 0, "key_access": False,
        "source_sha256": source_hashes, "verified_binding_and_retrieval_sha256": binding_hashes,
        "input_sha256": initial_hashes, "ranking_input_sha256": ranking_hashes,
        "recompute_script_sha256": sha(Path(__file__)), "output_sha256": {name: sha(HERE / name) for name in outputs}}
    write_json(HERE / "patch_verification.json", verification)
    print(json.dumps({"status": "passed", "resolved": counts["resolved"], "remaining_unknown": counts["remaining_unknown"],
                      "all_intervals_nested": True, "report": str(HERE / "REPORT.md")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="run pure in-memory fixtures without writing evaluation outputs")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check(), indent=2))
    else:
        main()
