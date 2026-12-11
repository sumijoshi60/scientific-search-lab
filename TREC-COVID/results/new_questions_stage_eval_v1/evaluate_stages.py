"""Offline evaluation of the frozen 50-query stage run; never performs inference."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
SOURCE = ROOT / "results/ai_judging_full_v1"
PILOT = ROOT / "results/ai_judging_pilot_v1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# Importing this module does not instantiate a search engine or read a key.
from run_stages import check_preserved
from unknown_metrics import metric_bounds, paired_delta_bounds
from haiku_pilot_support import INPUT_RATE, OUTPUT_RATE, as_permutation_response, schema, usage_cost
from llm_consensus import validated_order

STAGES = ("bm25", "minilm", "haiku")
PAIRS = (("bm25", "minilm"), ("minilm", "haiku"), ("bm25", "haiku"))
BOUND_KEYS = ("ndcg_min", "ndcg_max", "mrr_min", "mrr_max")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message):
    require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), message)


def finite_seconds(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, f"Invalid elapsed time: {name}")
    return float(value)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, rows, delimiter=","):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def latency_summary(values):
    values = sorted(values)
    require(len(values) == 50, "Latency summaries require exactly 50 observations")
    # Linear empirical quantile, identical to numpy.quantile(..., method='linear').
    position = (len(values) - 1) * 0.95
    lower = math.floor(position)
    p95 = values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower)
    return {"n": len(values), "mean": mean(values), "median": statistics.median(values),
            "p95": p95, "max": max(values), "unit": "seconds", "p95_method": "linear empirical quantile"}


def load_labels(expected_ids):
    path = SOURCE / "ai_relevance_judgments.json"
    rows = read(path)
    labels = defaultdict(dict)
    statuses = Counter()
    for row in rows:
        qid, doc, grade = row["query_id"], row["paper_id"], row["grade"]
        require(qid in expected_ids, f"Unexpected judgment query: {qid}")
        require(doc not in labels[qid], f"Duplicate judgment: {qid}/{doc}")
        require(grade is None or (type(grade) is int and grade in (0, 1, 2)), "Invalid AI grade")
        require(row.get("assessor_type") == "AI" and row.get("human_validated") is False,
                "Judgment provenance changed")
        labels[qid][doc] = grade
        statuses[row.get("status", "unspecified")] += 1
    require(set(labels) == set(expected_ids), "Judgment query inventory differs from frozen questions")
    require(all(any(g is not None and g >= 1 for g in pool.values()) for pool in labels.values()),
            "Every query must have a graded positive")
    return dict(labels), {"path": str(path.relative_to(BASE)), "sha256": sha(path),
                          "pairs": len(rows), "graded": sum(g is not None for p in labels.values() for g in p.values()),
                          "unknown": sum(g is None for p in labels.values() for g in p.values()),
                          "status_counts": dict(statuses), "human_validated": False}


class OfflineRequestStopped(Exception):
    """A saved native failure or unverifiable usage stopped the original client."""


def audit_query(qid, text, record, local, entries, labels, protocol):
    """Replay validation against saved responses only, without any network client."""
    require(record["query_id"] == local["query_id"] == qid and record["query"] == local["query"] == text,
            f"Question changed: {qid}")
    require(set(record["rankings"]) == set(STAGES), f"Unexpected stages: {qid}")
    rankings = record["rankings"]
    for stage in STAGES:
        ids = rankings[stage]
        require(isinstance(ids, list) and len(ids) == len(set(ids)) == 100,
                f"Expected 100 distinct ranking IDs: {qid}/{stage}")
        require(all(doc in labels for doc in ids[:10]), f"Top10 absent from judgment pool: {qid}/{stage}")
    require(set(rankings["bm25"]) == set(rankings["minilm"]) == set(rankings["haiku"]),
            f"Stage candidate membership differs: {qid}")
    require(set(rankings["haiku"][:20]) == set(rankings["minilm"][:20])
            and rankings["haiku"][20:] == rankings["minilm"][20:], f"Haiku membership/tail changed: {qid}")
    require(record.get("complete_result_cache_used") is False, f"Complete result cache used: {qid}")
    require(record.get("top20_membership_and_tail_preserved") is True
            and record.get("pool_rankings_reproduced") is True, f"Missing runner integrity flags: {qid}")
    for stage in ("bm25", "minilm"):
        saved = local[stage]
        require(saved["query"] == text and saved["ranking_ids"] == rankings[stage], f"Local ranking differs: {qid}/{stage}")
        require([paper["document_id"] for paper in saved["results"]] == rankings[stage],
                f"Local record order differs: {qid}/{stage}")
        close(record["latency_seconds"][stage], saved["request_seconds"], f"Local latency differs: {qid}/{stage}")
    pool_path = SOURCE / f"private_{qid}.json"
    if not pool_path.exists():
        pool_path = PILOT / pool_path.name
    pool = read(pool_path)
    require(rankings["bm25"][:20] == [d for d, _ in pool["rankings"]["multifield_bm25"]], f"BM25 pool ranking changed: {qid}")
    require(rankings["minilm"][:20] == [d for d, _ in pool["rankings"]["bm25_minilm_fp32_batch8_top100"]],
            f"MiniLM pool ranking changed: {qid}")

    settings, cost_protocol = protocol["search_settings"], protocol["cost"]
    trace = record["haiku_trace"]
    require(trace["model"] == protocol["model"] and trace["prompt_version"] == protocol["prompt_version"],
            f"Trace model/prompt changed: {qid}")
    require(Decimal(trace["session_cap_usd"]) == Decimal(cost_protocol["session_reservation_cap_USD"]), "Trace cap changed")
    require(len(entries) <= 2 and [a["attempt"] for a in entries] == list(range(1, len(entries) + 1)),
            f"Invalid attempt sequence: {qid}")
    require(trace["api_calls"] == len(entries), f"Trace/ledger attempt count differs: {qid}")
    require(trace["retried"] is (len(entries) == 2), f"Trace retry flag differs: {qid}")

    opaque = [f"D{i:03}" for i in range(1, 21)]
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    random.Random(seed).shuffle(opaque)
    mapping = dict(zip(opaque, rankings["minilm"][:20]))
    original_message = json.dumps({"query": text, "papers": [
        {"id": label, "title": paper["title"], "abstract": paper["text"]}
        for label, paper in zip(opaque, local["minilm"]["results"][:20])]}, ensure_ascii=False)
    messages = [{"role": "system", "content": protocol["prompt"]}, {"role": "user", "content": original_message}]
    verified_cost = Decimal(0)
    unknown_cost = False
    observed_input = observed_output = 0
    usage_responses = failed_attempts = invalid_rankings = 0
    native_seconds = 0.0
    reservation = Decimal(0)
    response_validation = []
    bodies = {}
    responses = {}
    for entry in entries:
        number = entry["attempt"]
        reservation += Decimal(entry["reservation_USD"])
        require(Decimal(entry["reservation_USD"]) == Decimal(cost_protocol["per_generation_reservation_USD"]),
                f"Generation reservation changed: {qid}/{number}")
        native_seconds += finite_seconds(entry.get("seconds"), f"{qid}/{number}/native")
        body = read(HERE / "payloads" / f"{qid}_{number}.json")
        body_digest = hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()
        require(body_digest == entry["payload_sha256"], f"Payload hash differs: {qid}/{number}")
        require(set(body) == {"model", "system", "messages", "max_tokens", "thinking", "output_config"},
                f"Unexpected request parameters: {qid}/{number}")
        require(body["model"] == protocol["model"] and body["system"] == protocol["prompt"]
                and body["max_tokens"] == settings["output_cap"]
                and body["thinking"] == {"type": settings["thinking"]}
                and body["output_config"] == {"format": {"type": "json_schema", "schema": schema(mapping)}},
                f"Frozen request settings changed: {qid}/{number}")
        bodies[number] = body
        response_path = HERE / "responses" / f"{qid}_{number}.json"
        if entry["status"] == "response":
            require(response_path.exists(), f"Missing raw response: {qid}/{number}")
            response = read(response_path)
            require(response.get("usage") == entry.get("usage") and response.get("model") == entry.get("model"),
                    f"Ledger/raw response differs: {qid}/{number}")
            require(response.get("model") == protocol["model"], f"Unexpected response model: {qid}/{number}")
            usage = response.get("usage", {})
            for field in ("input_tokens", "output_tokens"):
                value = usage.get(field)
                if type(value) is int and value >= 0:
                    if field == "input_tokens":
                        observed_input += value
                    else:
                        observed_output += value
            try:
                amount = usage_cost(usage)
            except (ValueError, TypeError, KeyError):
                unknown_cost = True
                responses[number] = None
            else:
                require(amount <= Decimal(entry["reservation_USD"]), f"Usage exceeds reservation: {qid}/{number}")
                verified_cost += amount
                usage_responses += 1
                responses[number] = response
        else:
            require(entry["status"] == "failed_or_interrupted_unknown_billing", f"Unfinished/unrecognized paid attempt: {qid}/{number}")
            require(not response_path.exists(), f"Failed attempt unexpectedly has a response: {qid}/{number}")
            unknown_cost = True
            failed_attempts += 1
            responses[number] = None
    require(reservation <= Decimal(cost_protocol["per_query_native_cap_USD"]), f"Per-query native cap exceeded: {qid}")

    consumed = []

    def saved_send(current_messages, attempt):
        if attempt not in bodies:
            raise OfflineRequestStopped()
        consumed.append(attempt)
        require(bodies[attempt]["messages"] == current_messages[1:], f"Initial/retry message changed: {qid}/{attempt}")
        if responses[attempt] is None:
            raise OfflineRequestStopped()
        return as_permutation_response(responses[attempt])

    try:
        outcome = validated_order(messages, mapping, saved_send)
    except OfflineRequestStopped:
        outcome = None
    require(consumed == [a["attempt"] for a in entries], f"Extra generation after valid response: {qid}")
    if outcome is not None:
        response_validation = outcome["attempts"]
        invalid_rankings = sum(not a["valid"] for a in response_validation)
        require(trace["validation_attempts"] == response_validation, f"Saved validation trace differs: {qid}")
    expected_ids = ([mapping[d] for d in outcome["ranking"]] + rankings["minilm"][20:]
                    if outcome is not None and outcome["valid"] else rankings["minilm"])
    expected_fallback = outcome is None or not outcome["valid"]
    require(rankings["haiku"] == expected_ids, f"Haiku order is not first valid saved response/fallback: {qid}")
    require(trace["fallback"] is expected_fallback, f"Fallback flag differs: {qid}")
    require(trace["status"] == ("fallback" if expected_fallback else "reranked"), f"Status differs: {qid}")
    require(Decimal(trace["known_cost_usd"]) == verified_cost, f"Trace known cost differs: {qid}")
    require((trace["estimated_cost_usd"] is None) == unknown_cost, f"Unknown cost flag differs: {qid}")
    if not unknown_cost:
        require(Decimal(trace["estimated_cost_usd"]) == verified_cost, f"Trace estimated cost differs: {qid}")

    raw = {stage: finite_seconds(record["latency_seconds"][stage], f"{qid}/{stage}") for stage in STAGES}
    trace_seconds = finite_seconds(trace["seconds"], f"{qid}/Haiku trace")
    generation_seconds = finite_seconds(trace["generation_seconds"], f"{qid}/generation wrapper")
    close(raw["haiku"], raw["minilm"] + trace_seconds, f"Cumulative Haiku latency differs: {qid}")
    removed = generation_seconds - native_seconds
    require(removed >= -1e-8, f"Native timing exceeds wrapper timing: {qid}")
    corrected_incremental = trace_seconds - generation_seconds + native_seconds
    require(corrected_incremental >= 0, f"Negative corrected Haiku latency: {qid}")
    lookup = finite_seconds(local["minilm"]["retrieval_and_lookup_seconds"], f"{qid}/lookup")
    incremental_minilm = raw["minilm"] - lookup
    require(incremental_minilm >= 0, f"Negative MiniLM increment: {qid}")
    timing = {"bm25": raw["bm25"], "minilm": raw["minilm"],
              "haiku": raw["minilm"] + corrected_incremental,
              "minilm_incremental": incremental_minilm, "haiku_incremental": corrected_incremental,
              "raw_haiku_cumulative": raw["haiku"], "raw_haiku_incremental": trace_seconds,
              "checkpoint_wrapper_overhead_removed": removed, "native_generation_seconds": native_seconds}
    return {"known_usage_cost_USD": str(verified_cost), "unknown_cost": unknown_cost,
            "reserved_USD": str(reservation), "generations": len(entries), "retried": len(entries) == 2,
            "fallback": expected_fallback, "failed_attempts": failed_attempts,
            "invalid_ranking_responses": invalid_rankings, "verified_usage_responses": usage_responses,
            "observed_input_tokens": observed_input, "observed_output_tokens": observed_output,
            "response_validation": response_validation, "timing_seconds": timing}


def conditional_reference(labels, rankings, common_ids):
    """Validate the fixed subset with the established, read-only SciFact evaluator."""
    graded = {qid: {doc: grade for doc, grade in labels[qid].items() if grade is not None} for qid in common_ids}
    for qid in common_ids:
        require(all(labels[qid][doc] is not None for doc in rankings[qid]["minilm"][:20]),
                f"Frozen common subset is not fully judged at MiniLM20: {qid}")
        for stage in STAGES:
            require(all(labels[qid][doc] is not None for doc in rankings[qid][stage][:10]),
                    f"Conditional point metric has an unknown top10: {qid}/{stage}")
    module_path = BASE / "SciFact/evaluate.py"
    spec = importlib.util.spec_from_file_location("_new50_scifact_saved_evaluation", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    by_query = {qid: {} for qid in common_ids}
    aggregate = {}
    for stage in STAGES:
        saved_rankings = {qid: rankings[qid][stage] for qid in common_ids}
        scores, averages = module.library_metrics(graded, saved_rankings)
        for qid in common_ids:
            direct = metric_bounds(graded[qid], saved_rankings[qid])
            close(direct["ndcg_min"], scores[qid]["nDCG@10"], f"Conditional nDCG library mismatch: {qid}/{stage}")
            close(direct["mrr_min"], scores[qid]["RR@10"], f"Conditional RR library mismatch: {qid}/{stage}")
            by_query[qid][stage] = {"ndcg_at10": scores[qid]["nDCG@10"], "mrr_at10": scores[qid]["RR@10"]}
        aggregate[stage] = {"ndcg_at10": averages["nDCG@10"], "mrr_at10": averages["RR@10"]}
    return {"query_count": len(common_ids), "query_ids": common_ids,
            "meaning": "Conditional judged-reference scores on the predetermined common fully judged top20 subset; IDCG uses only graded pooled records. Not full50 true point scores or corpus scores.",
            "unknown_labels_omitted_from_reference_not_assigned_zero": True,
            "library_validation": {"source": str(module_path.relative_to(BASE)), "sha256": sha(module_path),
                                   "function": "library_metrics", "providers": ["ir_measures/pytrec_eval", "ir_measures/msmarco"],
                                   "query_stage_checks": len(common_ids) * len(STAGES)},
            "stages": aggregate, "per_query": by_query}


def sign_counts(rows, metric):
    counts = Counter({"positive": 0, "negative": 0, "tie": 0, "ambiguous": 0})
    for row in rows:
        lower, upper = row[f"{metric}_min"], row[f"{metric}_max"]
        if lower > 1e-12:
            counts["positive"] += 1
        elif upper < -1e-12:
            counts["negative"] += 1
        elif abs(lower) <= 1e-12 and abs(upper) <= 1e-12:
            counts["tie"] += 1
        else:
            counts["ambiguous"] += 1
    return dict(counts)


def render_report(result):
    def interval(row, prefix):
        return f"[{row[prefix + '_min']:.4f}, {row[prefix + '_max']:.4f}]"
    lines = ["# AI-judged evaluation on 50 new questions", "",
             "One frozen run per question compares BM25, BM25 → MiniLM, and BM25 → MiniLM → Haiku. "
             "The supplied AI judgments are incomplete and have not been human validated. All 50 questions remain in the primary comparison.", "",
             "## Primary missing-label bounds", "",
             "These exact pool-conditional ranges cover every 0/1/2 completion of unknown judgments, including unknowns outside the top10. "
             "They are missing-label bounds, **not confidence intervals**, and do not cover AI-label mistakes or documents outside the pool. "
             "nDCG uses linear gains, logarithmic discounts, and a recalculated completed-pool ideal ranking; MRR@10 treats grades ≥1 as relevant. "
             "Unknown source labels remain null. No corpus-wide recall is claimed.", "",
             "| Stage | Macro nDCG@10 bounds | Macro MRR@10 bounds | Judged top10 slots | Queries with unknown top10 |",
             "|---|---:|---:|---:|---:|"]
    for stage in STAGES:
        row = result["primary"]["stages"][stage]
        lines.append(f"| {stage} | {interval(row, 'ndcg')} | {interval(row, 'mrr')} | {row['judged_top10_slots']}/500 | {row['queries_with_unknown_at10']} |")
    lines += ["", "The paired differences below share the same hypothetical labels within each query. "
              "Bounds are averaged across all50 queries; they are not differences between independently chosen marginal endpoints.", "",
              "| Later − earlier | Mean nDCG difference bounds | Mean MRR difference bounds | nDCG positive / negative / tie / ambiguous |",
              "|---|---:|---:|---:|"]
    for name, row in result["primary"]["paired_deltas"].items():
        counts = row["ndcg_signs"]
        signs = " / ".join(str(counts[k]) for k in ("positive", "negative", "tie", "ambiguous"))
        lines.append(f"| {name} | {interval(row, 'ndcg')} | {interval(row, 'mrr')} | {signs} |")
    lines += ["", "Sign counts are descriptive: positive/negative require the entire paired range to lie above/below zero; "
              "tie means both endpoints are zero within 1e-12. MRR sign counts and every query's bounds are in comparison.json and per_query_metrics.json.", "",
              "## Secondary conditional reference", "",
              "The predetermined 42-question subset has fully judged MiniLM top20 and BM25 top10. Haiku permutes those same20. "
              "This subset was frozen before Haiku inference. Scores below use only graded pooled records for IDCG, omit unresolved labels from that reference, "
              "and are conditional incomplete-reference scores—not full50 true point scores. Established ir_measures providers and independent arithmetic agree.", "",
              "| Stage | Judged-reference nDCG@10 | MRR@10 |", "|---|---:|---:|"]
    for stage in STAGES:
        row = result["secondary"]["stages"][stage]
        lines.append(f"| {stage} | {row['ndcg_at10']:.4f} | {row['mrr_at10']:.4f} |")
    lines += ["", "## Warm uncached core latency", "",
              "All50 measured requests are included. Haiku primary timing is derived checkpoint-corrected cumulative latency: "
              "MiniLM request + Haiku trace − outer generation-wrapper time + summed native-attempt elapsed time. "
              "This removes checkpoint instrumentation measured inside the generation wrapper; raw timings and each correction remain saved. "
              "These are backend/core measurements, excluding browser rendering, initialization/model load and checkpoint I/O removed by this derivation. "
              "Access checks, token counting, retries, validation and fallback remain included.", "",
              "| Stage/increment | Mean seconds | Median | p95 | Maximum |", "|---|---:|---:|---:|---:|"]
    for name in ("bm25", "minilm", "haiku", "minilm_incremental", "haiku_incremental"):
        row = result["latency"]["checkpoint_corrected"][name]
        lines.append(f"| {name} | {row['mean']:.3f} | {row['median']:.3f} | {row['p95']:.3f} | {row['max']:.3f} |")
    lines += ["", "MiniLM increment is its own request minus retrieval/lookup, rather than subtraction of a separately timed BM25 request. "
              "Haiku increment is the corrected added stage. p95 uses linear empirical interpolation.", "", "## Generations, retries and cost", ""]
    cost = result["cost"]
    lines += [f"All {cost['generations']} native generation attempts are accounted for, including retries and failures. "
              f"There were {cost['retried_queries']} retried queries, {cost['fallback_queries']} full-MiniLM fallbacks, and {cost['failed_attempts']} failed attempts.", "",
              f"Observed usage: {cost['observed_input_tokens']:,} input and {cost['observed_output_tokens']:,} output tokens. "
              f"Verified usage-based cost: **${cost['known_usage_cost_USD']}**; reserved amount: ${cost['reserved_USD']} against the $0.50 native session cap. "
              f"Unknown billing flag: **{str(cost['unknown_cost']).lower()}**. "
              "Any unknown-billing attempt remains unknown, not zero. This is an estimate from saved provider usage, not an invoice.", "",
              f"Pricing frozen on {cost['price_verified']}: ${cost['input_USD_per_million']}/million input tokens and "
              f"${cost['output_USD_per_million']}/million output tokens ([provider pricing]({cost['pricing_source']})). "
              "Local-stage API cost is $0; local hardware/electricity is not monetized.", "", "## Scope and verification", "",
              "All three stages retain the same100 candidates; Haiku changes only MiniLM's first20 ordering. "
              "The evaluator verified the saved request hashes, frozen prompt/model/settings, SHA256(query) opaque-ID mapping, "
              "first valid response, at most one corrective retry, exact ranking/fallback, token ledger and reservations. "
              "Source judgments, the316 prior protected files, and every full AI-judging artifact were rehashed unchanged. "
              "No inference, key access, API calls, browser work or production edits occur in this offline evaluator. "
              "A single generative run does not estimate run-to-run model variability.", "",
              "Artifacts: comparison.json, per_query_metrics.json, per_query_metrics.csv, rankings.tsv, final_verification.json.", ""]
    return "\n".join(lines)


def main():
    check_preserved()
    protocol = read(HERE / "protocol.json")
    questions = protocol["questions"]
    ids = [q["query_id"] for q in questions]
    require(len(ids) == len(set(ids)) == 50 and ids == [f"DRAFT-{i:02}" for i in range(1, 51)], "Exactly the frozen 50 IDs are required")
    require(protocol["stages"] == list(STAGES) and protocol["complete_result_cache_used"] is False
            and protocol["Compare_used"] is False, "Frozen stage/cache protocol changed")
    require(protocol["search_settings"]["candidate_depth"] == 100
            and protocol["search_settings"]["haiku_depth"] == 20
            and protocol["search_settings"]["corrective_retry"] == 1, "Unsupported stage protocol")
    completion = read(HERE / "inference_complete.json")
    require(completion["all50_complete"] is True and completion["questions"] == 50, "Inference is incomplete")
    for folder in ("queries", "local"):
        require({p.stem for p in (HERE / folder).glob("*.json")} == set(ids), f"Missing/extra {folder} query IDs")
    attempts = read(HERE / "attempts.json")
    by_query = defaultdict(list)
    for entry in attempts:
        require(entry["query_id"] in ids, "Unexpected ledger query ID")
        by_query[entry["query_id"]].append(entry)
    expected_payloads = {f"{a['query_id']}_{a['attempt']}" for a in attempts}
    expected_responses = {f"{a['query_id']}_{a['attempt']}" for a in attempts if a["status"] == "response"}
    require(len(expected_payloads) == len(attempts), "Duplicate ledger attempt IDs")
    require({p.stem for p in (HERE / "payloads").glob("*.json")} == expected_payloads, "Payload/ledger inventory differs")
    require({p.stem for p in (HERE / "responses").glob("*.json")} == expected_responses, "Response/ledger inventory differs")
    cost_protocol = protocol["cost"]
    require(INPUT_RATE == Decimal(cost_protocol["input_USD_per_million"]) / 1_000_000
            and OUTPUT_RATE == Decimal(cost_protocol["output_USD_per_million"]) / 1_000_000, "Usage helper and frozen pricing differ")
    reserved = sum((Decimal(a["reservation_USD"]) for a in attempts), Decimal(0))
    require(len(attempts) <= cost_protocol["maximum_generations"] and reserved <= Decimal("0.50")
            and reserved <= Decimal(cost_protocol["session_reservation_cap_USD"]), "Native session cap exceeded")
    require(completion["generations"] == len(attempts) and Decimal(completion["reserved_USD"]) == reserved,
            "Completion ledger summary differs")
    preparation = read(HERE / "preparation.json")
    require(preparation["paid_warmup_calls"] == 0 and preparation["report"]["internal_requests"] == 2,
            "Unexpected warmup/inference accounting")
    require(preparation["model_worker"]["device"] == "mps" and preparation["model_worker"]["batch_size"] == 8,
            "MiniLM device/batch changed")

    input_paths = [HERE / n for n in ("protocol.json", "attempts.json", "preparation.json", "inference_complete.json", "protected_before.json")]
    for folder in ("queries", "local", "payloads", "responses"):
        input_paths.extend(sorted((HERE / folder).glob("*.json")))
    if (HERE / "timing_correction.json").exists():
        input_paths.append(HERE / "timing_correction.json")
    initial_hashes = {str(p.relative_to(HERE)): sha(p) for p in input_paths}
    labels, judgment_inventory = load_labels(ids)
    records = {qid: read(HERE / "queries" / f"{qid}.json") for qid in ids}
    rankings = {qid: records[qid]["rankings"] for qid in ids}
    audits, per_query = {}, []
    cumulative_reserved = Decimal(0)
    for question in questions:
        qid = question["query_id"]
        audits[qid] = audit_query(qid, question["text"], records[qid], read(HERE / "local" / f"{qid}.json"),
                                   by_query[qid], labels[qid], protocol)
        cumulative_reserved += Decimal(audits[qid]["reserved_USD"])
        require(Decimal(records[qid]["haiku_trace"]["session_reserved_usd"]) == cumulative_reserved,
                f"Cumulative trace reservation differs: {qid}")
        stages = {stage: metric_bounds(labels[qid], rankings[qid][stage]) for stage in STAGES}
        pairs = {f"{b}_minus_{a}": paired_delta_bounds(labels[qid], rankings[qid][a], rankings[qid][b]) for a, b in PAIRS}
        per_query.append({"query_id": qid, "query": question["text"], "stages": stages,
                          "paired_deltas": pairs, "audit": audits[qid]})

    primary = {"query_count": 50, "gain": "linear relevance 0/1/2", "discount": "1/log2(rank+1)",
               "cutoff": 10, "pool_conditional": True, "interval_type": "exact missing-label completion bounds, not confidence intervals",
               "stages": {}, "paired_deltas": {}}
    for stage in STAGES:
        rows = [q["stages"][stage] for q in per_query]
        primary["stages"][stage] = {**{key: mean(row[key] for row in rows) for key in BOUND_KEYS},
            "judged_top10_slots": sum(row["judged_at10"] for row in rows),
            "unknown_top10_slots": sum(row["unknown_at10"] for row in rows),
            "mean_judged_at10": mean(row["judged_at10"] for row in rows),
            "judged_fraction_at10": sum(row["judged_at10"] for row in rows) / 500,
            "queries_with_unknown_at10": sum(row["unknown_at10"] > 0 for row in rows)}
    for a, b in PAIRS:
        name = f"{b}_minus_{a}"
        rows = [q["paired_deltas"][name] for q in per_query]
        primary["paired_deltas"][name] = {**{key: mean(row[key] for row in rows) for key in BOUND_KEYS},
            "query_count": 50, "direction": "b_minus_a", "ndcg_signs": sign_counts(rows, "ndcg"),
            "mrr_signs": sign_counts(rows, "mrr"), "sign_tolerance": 1e-12,
            "max_unknown_union": max(row["unknown_union"] for row in rows), "bootstrap_confidence_interval": None}

    common = protocol["secondary"]["query_ids"]
    require(len(common) == len(set(common)) == 42 and set(common) <= set(ids), "Frozen 42-query subset changed")
    reconstructed_common = [qid for qid in ids if all(labels[qid][doc] is not None for doc in rankings[qid]["minilm"][:20])]
    require(common == reconstructed_common, "Frozen subset no longer matches label coverage")
    secondary = conditional_reference(labels, rankings, common)
    for row in per_query:
        row["secondary_conditional_reference"] = secondary["per_query"].get(row["query_id"])

    timing_names = ("bm25", "minilm", "haiku", "minilm_incremental", "haiku_incremental")
    latency = {"checkpoint_corrected": {name: latency_summary(audits[qid]["timing_seconds"][name] for qid in ids) for name in timing_names},
               "raw_saved_haiku": {name: latency_summary(audits[qid]["timing_seconds"][name] for qid in ids)
                                    for name in ("raw_haiku_cumulative", "raw_haiku_incremental", "checkpoint_wrapper_overhead_removed")},
               "meaning": "Derived checkpoint-corrected warmed uncached core/backend latency; raw clocks retained. Excludes browser and initialization/load.",
               "correction_formula": "haiku = minilm_request + trace.seconds - trace.generation_seconds + sum(native_attempt.seconds)",
               "minilm_increment_formula": "minilm_request - same_request.retrieval_and_lookup_seconds",
               "paid_warmup_calls": 0, "preparation_seconds_excluded": preparation["report"]["preparation_seconds"]}
    known_cost = sum((Decimal(audits[q]["known_usage_cost_USD"]) for q in ids), Decimal(0))
    cost = {"known_usage_cost_USD": str(known_cost), "unknown_cost": any(audits[q]["unknown_cost"] for q in ids),
            "unknown_cost_query_ids": [q for q in ids if audits[q]["unknown_cost"]], "reserved_USD": str(reserved),
            "native_cap_USD": "0.50", "native_cap_checked": True, "generations": len(attempts),
            "retried_queries": sum(audits[q]["retried"] for q in ids),
            "retry_query_ids": [q for q in ids if audits[q]["retried"]],
            "fallback_queries": sum(audits[q]["fallback"] for q in ids),
            "fallback_query_ids": [q for q in ids if audits[q]["fallback"]],
            "failed_attempts": sum(audits[q]["failed_attempts"] for q in ids),
            "invalid_ranking_responses": sum(audits[q]["invalid_ranking_responses"] for q in ids),
            "verified_usage_responses": sum(audits[q]["verified_usage_responses"] for q in ids),
            "observed_input_tokens": sum(audits[q]["observed_input_tokens"] for q in ids),
            "observed_output_tokens": sum(audits[q]["observed_output_tokens"] for q in ids),
            "input_USD_per_million": cost_protocol["input_USD_per_million"],
            "output_USD_per_million": cost_protocol["output_USD_per_million"],
            "pricing_source": cost_protocol["source"], "price_verified": cost_protocol["price_verified"],
            "actual_invoice_claimed": False, "local_stage_API_cost_USD": "0", "local_hardware_cost": "not monetized"}
    result = {"title": "AI-judged evaluation on 50 new questions", "protocol_sha256": initial_hashes["protocol.json"],
              "source_judgments": judgment_inventory, "primary": primary, "secondary": secondary,
              "latency": latency, "cost": cost, "query_ids": ids, "one_run_per_query": True,
              "application_changes": False, "corpus_recall_claimed": False}

    check_preserved()
    require(initial_hashes == {str(p.relative_to(HERE)): sha(p) for p in input_paths}, "Saved inference artifacts changed during evaluation")
    require(sha(SOURCE / "ai_relevance_judgments.json") == judgment_inventory["sha256"], "AI labels changed")
    flat_rows = []
    ranking_rows = []
    for row in per_query:
        qid = row["query_id"]
        for stage in STAGES:
            bounds = row["stages"][stage]
            conditional = row["secondary_conditional_reference"]
            flat_rows.append({"query_id": qid, "stage": stage, **{key: bounds[key] for key in BOUND_KEYS},
                "judged_at10": bounds["judged_at10"], "unknown_at10": bounds["unknown_at10"],
                "corrected_cumulative_seconds": audits[qid]["timing_seconds"][stage],
                "secondary_subset": conditional is not None,
                "secondary_judged_reference_ndcg_at10": conditional[stage]["ndcg_at10"] if conditional else "",
                "secondary_mrr_at10": conditional[stage]["mrr_at10"] if conditional else ""})
            for rank, doc in enumerate(rankings[qid][stage], 1):
                grade = labels[qid].get(doc)
                ranking_rows.append({"query_id": qid, "stage": stage, "rank": rank, "paper_id": doc,
                    "in_label_pool": doc in labels[qid], "grade": "null" if grade is None else grade})
    write_json(HERE / "comparison.json", result)
    write_json(HERE / "per_query_metrics.json", {"query_count": 50, "interval_type": primary["interval_type"], "queries": per_query})
    write_csv(HERE / "per_query_metrics.csv", flat_rows)
    write_csv(HERE / "rankings.tsv", ranking_rows, delimiter="\t")
    (HERE / "REPORT.md").write_text(render_report(result))
    check_preserved()
    protected = read(HERE / "protected_before.json")
    previous = read(SOURCE / "protected_before.json")
    source_files = [p for p in SOURCE.rglob("*") if p.is_file()]
    require(len(previous) == 316, "Prior protected inventory changed")
    require(all(str(p.relative_to(BASE)) in protected for p in source_files), "Full AI artifact absent from protection manifest")
    require(initial_hashes == {str(p.relative_to(HERE)): sha(p) for p in input_paths}, "Saved artifacts changed before final verification")
    outputs = ("comparison.json", "per_query_metrics.json", "per_query_metrics.csv", "rankings.tsv", "REPORT.md")
    verification = {"status": "passed", "queries": 50, "stages": list(STAGES), "ranking_rows": len(ranking_rows),
                    "top10_pool_membership_checked": True, "shared100_candidates_checked": True,
                    "haiku_top20_membership_and_tail_checked": True, "payload_hashes_checked": len(attempts),
                    "saved_response_validation_and_query_sha_mapping_checked": True,
                    "at_most_one_corrective_retry_checked": True, "ledger_and_response_usage_checked": True,
                    "native_session_cap_checked": True, "unknown_labels_preserved": judgment_inventory["unknown"],
                    "AI_judgments_sha256_unchanged": judgment_inventory["sha256"],
                    "prior_protected_files_unchanged": len(previous), "all_protected_files_unchanged": len(protected),
                    "full_AI_artifacts_unchanged": len(source_files), "protected_manifest_sha256": initial_hashes["protected_before.json"],
                    "inference_input_sha256": initial_hashes, "output_sha256": {name: sha(HERE / name) for name in outputs},
                    "conditional_library_query_stage_checks": secondary["library_validation"]["query_stage_checks"],
                    "network_calls_by_evaluator": 0, "key_access_by_evaluator": False, "production_changes": False}
    write_json(HERE / "final_verification.json", verification)
    print(json.dumps({"status": "passed", "queries": 50, "known_usage_cost_USD": str(known_cost),
                      "unknown_cost": cost["unknown_cost"], "report": str(HERE / "REPORT.md")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
