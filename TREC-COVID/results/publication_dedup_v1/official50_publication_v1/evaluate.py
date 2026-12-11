"""Offline publication-level late-filter versus early-dedup comparison.

Saved original rankings are collapsed in their existing order. No query,
corpus, official judgment, model, prompt or saved search result is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
sys.path.insert(0, str(ROOT))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


official = module('preserved_official50_evaluator', HERE.parent / 'official50_eval_v1/evaluate.py')
core = module('preserved_publication_evaluator', ROOT / 'evaluate_publication_dedup.py')
metrics = core.metrics
from evaluation_support import read_inputs
from publication_identity import PublicationGroups

IDS = [str(i) for i in range(1, 51)]
VIEWS = ('late_filter', 'early_unique')
BOUND_KEYS = ('ndcg_min', 'ndcg_max', 'mrr_min', 'mrr_max', 'recall_min', 'recall_max')
MAX_UNKNOWN_UNION = 12
require, read, sha, write = official.require, official.read, official.sha, official.write


def immutable(path, value):
    if path.exists():
        require(read(path) == value, 'Refusing to change frozen evaluation policy: ' + str(path))
    else:
        write(path, value)


def publication_pool(judgments, rankings, group_for):
    """One label per publication, with disagreements explicitly unresolved."""
    rows = [dict(paper_id=doc, grade=grade) for doc, grade in judgments.items()]
    labels, conflicts, _ = core.publication_labels(rows, group_for)
    supplied_groups = set(labels)
    for ranking in rankings:
        for doc in ranking:
            labels.setdefault(group_for(doc), None)
    return labels, dict(
        supplied_judged_publications=len(supplied_groups),
        conflicting_publication_grades=conflicts,
        entirely_unjudged_returned_publications=sorted(set(labels) - supplied_groups),
        grade_counts=dict(Counter('unknown' if g is None else str(g) for g in labels.values())),
        known_positive_publications=sum(g is not None and g >= 1 for g in labels.values()),
        known_grade2_publications=sum(g == 2 for g in labels.values()),
        unknown_publications=sum(g is None for g in labels.values()), pool_size=len(labels))


def stable_rows(ranking, group_for):
    """Keep the first actual record; no grade or abstract chooses a replacement."""
    seen, kept, duplicates = {}, [], []
    for rank, doc in enumerate(ranking, 1):
        group = group_for(doc)
        if group in seen:
            duplicates.append(dict(document_id=doc, source_rank=rank, publication_group=group,
                                   retained_document_id=seen[group]))
        else:
            seen[group] = doc
            kept.append(dict(publication_group=group, document_id=doc,
                             source_rank=rank, rank=len(kept) + 1))
    return kept, duplicates


def validate_publication_ranking(labels, ranking, cutoff=100):
    require(type(cutoff) is int and cutoff > 0, 'Invalid recall cutoff')
    require(len(ranking) == len(set(ranking)), 'A publication gets repeated credit')
    require(all(doc in labels for doc in ranking), 'Publication missing from shared pool')
    require(all(g is None or (type(g) is int and g in (0, 1, 2)) for g in labels.values()),
            'Invalid publication grade')
    known = sum(g is not None and g >= 1 for g in labels.values())
    require(known > 0, 'Recall requires at least one known positive publication; no query is dropped')
    return set(ranking[:cutoff]), known


def recall_bounds(labels, ranking, cutoff=100):
    selected, known = validate_publication_ranking(labels, ranking, cutoff)
    hits = sum(labels[d] is not None and labels[d] >= 1 for d in selected)
    inside = sum(labels[d] is None for d in selected)
    outside = sum(g is None for g in labels.values()) - inside
    return dict(recall_min=hits / (known + outside),
                recall_max=(hits + inside) / (known + inside),
                known_relevant_retrieved=hits, unknown_retrieved=inside,
                unknown_outside=outside, known_relevant_pool=known,
                ranked_publications_at100=len(selected))


def paired_recall_bounds(labels, ranking_a, ranking_b, cutoff=100):
    """Exact B-minus-A completion bounds, sharing every unknown relevance label.

    A-only unknown relevance monotonically lowers the difference; B-only raises
    it. Common/outside unknowns affect only the denominator, whose endpoint is
    chosen from the sign of the fixed numerator. No exponential enumeration.
    """
    a, known = validate_publication_ranking(labels, ranking_a, cutoff)
    b, _ = validate_publication_ranking(labels, ranking_b, cutoff)
    unknown = {d for d, g in labels.items() if g is None}
    a_only, b_only = len(unknown & (a - b)), len(unknown & (b - a))
    neutral = len(unknown) - a_only - b_only
    h_a = sum(labels[d] is not None and labels[d] >= 1 for d in a)
    h_b = sum(labels[d] is not None and labels[d] >= 1 for d in b)
    low, high = h_b - h_a - a_only, h_b - h_a + b_only
    return dict(recall_min=low / (known + a_only + (neutral if low >= 0 else 0)),
                recall_max=high / (known + b_only + (neutral if high <= 0 else 0)),
                direction='early_unique_minus_late_filter', known_hit_difference=h_b - h_a,
                unknown_a_only=a_only, unknown_b_only=b_only,
                unknown_common_or_outside=neutral, known_relevant_pool=known)


def evaluate_one(labels, a, b):
    marginal = {}
    for name, ranking in zip(VIEWS, (a, b)):
        marginal[name] = dict(**metrics.metric_bounds(labels, ranking),
                              **recall_bounds(labels, ranking))
    unknown_union = {d for d in a[:10] + b[:10] if labels[d] is None}
    require(len(unknown_union) <= MAX_UNKNOWN_UNION,
            'Exact paired top10 guard exceeded; stop rather than approximate or omit a query')
    paired = {**metrics.paired_delta_bounds(labels, a, b, max_unknown_union=MAX_UNKNOWN_UNION),
              **paired_recall_bounds(labels, a, b)}
    return dict(**marginal, early_minus_late=paired)


def mean_bounds(rows):
    return {key: statistics.mean(row[key] for row in rows) for key in BOUND_KEYS}


def classifications(queries, metric):
    counts, rows = Counter(), []
    for query in queries:
        low, high = [query['metrics']['early_minus_late'][metric + suffix] for suffix in ('_min', '_max')]
        if low > 1e-12:
            kind = 'definite_early_win'
        elif high < -1e-12:
            kind = 'definite_late_win'
        elif abs(low) <= 1e-12 and abs(high) <= 1e-12:
            kind = 'definite_tie'
        else:
            kind = 'unresolved'
        counts[kind] += 1
        rows.append(dict(query_id=query['query_id'], classification=kind, minimum=low, maximum=high))
    return dict(counts=dict(counts), queries=rows,
                rule='Only shared-label bounds strictly above/below zero establish a win; no midpoint selection.')


def initialize(args):
    protected = official.check_manifest(args.protected_manifest)
    frozen_path = args.frozen_manifest or args.input.parent / 'frozen_inputs.json'
    frozen = official.check_manifest(frozen_path, frozen=True)
    source_queries, judgments, sentinel = read_inputs()
    data = read(args.input)
    groups_path = Path(data['groups'])
    groups = PublicationGroups.load(groups_path)
    rows = official.validate_run(data, source_queries, groups)
    inputs = official.verify_query_files(rows, args.input)
    paths = [args.input, args.protected_manifest, frozen_path, groups_path,
             groups_path.with_name('manifest.json'), ROOT / 'data/raw/queries.jsonl',
             ROOT / 'data/raw/qrels/test.tsv', ROOT / 'results/download_manifest.json',
             ROOT / 'evaluation_support.py', ROOT / 'evaluate_publication_dedup.py',
             core.METRICS, HERE.parent / 'official50_eval_v1/evaluate.py', Path(__file__)]
    inputs.update({str(p.resolve()): sha(p) for p in paths})
    policy = dict(
        status='frozen_before_publication_metric_calculation', query_ids=IDS, query_count=50,
        stage='saved final Haiku ranking', original_records_per_route=100,
        late_filter='Stable first-publication collapse of all saved original100, then first10 distinct publications; preserve actual retained IDs/order.',
        early_unique='Existing saved100-publication route, unchanged; first10 used for nDCG/MRR.',
        group_map_sha256=groups.revision,
        labels='One grade per query/publication from agreeing supplied nonnegative alias grades. Any known-grade disagreement is unresolved; no max/min selection or new AI grading.',
        unknown_domain=[0, 1, 2], entirely_unjudged_returned_groups='unknown',
        conflict_domain='Conservative full0/1/2 unknown even if observed disagreements are1versus2.',
        pool='One shared per-query pool: all supplied nonnegative qrel publication groups plus union of both saved returned publication sets. Unjudged unreturned corpus publications are outside this estimand.',
        metrics='Exact nDCG@10/MRR@10 and pooled publication Recall@100 missing-grade completion bounds; not confidence intervals or corpus-wide recall.',
        paired='Shared unknown labels for early-minus-late bounds, no subtraction of independent marginal endpoints.',
        late_depth='Use actual available distinct publications from saved100; no invented backfill to100 or new retrieval.',
        timing='Saved backend latency/cost retained as historical observations; pure late-filter CPU overhead measured separately, no fresh end-to-end timing claim.',
        additional_API_calls=0, additional_API_cost_USD='0', source_judgments='supplied official TREC-COVID qrels',
        new_AI_judgments=False, supplied_qrels_modified=False, production_changes=False,
        skipped_negative_sentinel_rows=sentinel, source_sha256=inputs)
    immutable(HERE / 'protocol.json', policy)
    inputs[str((HERE / 'protocol.json').resolve())] = sha(HERE / 'protocol.json')
    return rows, judgments, groups, inputs, protected, frozen, frozen_path


def report_text(result):
    a, b, delta = [result['aggregate'][k] for k in (*VIEWS, 'early_minus_late')]
    lines = ['# Original50 publication-level comparison', '',
        'All50 original TREC-COVID queries reuse the preserved final saved rankings. No searches, model/API calls or new relevance judgments were made.', '',
        'Late filtering keeps the first occurrence of each publication in the original complete100-record ranking, then fills the displayed top10 from that saved list. Early filtering uses the current saved unique-papers route. Each publication earns credit once in both routes.', '',
        'Agreeing supplied alias grades provide one publication grade. Every known-grade disagreement and entirely unjudged returned publication stays unresolved (domain0/1/2); no maximum grade is selected. These derived analysis labels do not replace official qrels or the earlier official document-ID report.', '',
        '| Metric | Remove duplicates at the end | Current early unique-papers route |',
        '|---|---:|---:|',
        f"| nDCG@10 | {a['ndcg_min']:.4f}–{a['ndcg_max']:.4f} | {b['ndcg_min']:.4f}–{b['ndcg_max']:.4f} |",
        f"| MRR@10 | {a['mrr_min']:.4f}–{a['mrr_max']:.4f} | {b['mrr_min']:.4f}–{b['mrr_max']:.4f} |",
        f"| Pooled publication Recall@100 | {100*a['recall_min']:.2f}%–{100*a['recall_max']:.2f}% | {100*b['recall_min']:.2f}%–{100*b['recall_max']:.2f}% |", '',
        'Ranges are exact missing-grade completion bounds conditional on the shared pool, not statistical confidence intervals. The pool contains supplied judged publication groups and both returned sets; relevant unjudged papers elsewhere in the corpus are outside this calculation.', '',
        '## Paired differences: early minus late', '',
        '| Metric | Shared-label difference bounds |', '|---|---:|',
        f"| nDCG@10 | {delta['ndcg_min']:+.4f}–{delta['ndcg_max']:+.4f} |",
        f"| MRR@10 | {delta['mrr_min']:+.4f}–{delta['mrr_max']:+.4f} |",
        f"| Recall@100 | {100*delta['recall_min']:+.2f}–{100*delta['recall_max']:+.2f} percentage points |", '',
        'A difference interval crossing zero does not establish which route is better under unresolved grades. Per-query wins are classified only when the shared-label difference has a definite sign; midpoints are not used.', '',
        '## Available result depth and duplicates', '',
        f"Late filtering has {result['late_publication_depth']['mean']:.2f} distinct publications on average, range {int(result['late_publication_depth']['minimum'])}–{int(result['late_publication_depth']['maximum'])}, from its saved100 records. The early route has100 per query. Both provide10 distinct displayed papers. Late filtering cannot refill to100 distinct papers without retrieving/reranking additional records, which this saved-ranking comparison does not do.", '',
        f"Late publication candidate sets are subsets of the early route in {result['candidate_set_relationship']['late_subset_of_early_queries']}/50 queries. This checks the actual saved sets rather than assuming containment. Where containment holds, early publication Recall cannot be lower under any shared relevance assignment; its larger candidate coverage is a genuine route difference.", '',
        f"The original raw top10 contained {result['duplicate_audit']['original_top10_duplicate_slots']} repeated slots; both displayed top10 lists now have zero. The raw saved original100 contained {result['duplicate_audit']['original_top100_duplicate_slots']} duplicate slots.", '',
        '## Label coverage', '',
        f"Conflicting query–publication grades: {result['label_summary']['conflicting_query_publication_groups']}. Entirely unjudged returned query–publication groups: {result['label_summary']['entirely_unjudged_returned_query_publication_groups']}. All remain unknown. Detailed labels, conflicts and collapse decisions are retained alongside this report.", '',
        '## Timing and cost', '',
        'No paid calls were made for this comparison. Existing backend measurements are reused, not remeasured:', '',
        '| Saved backend | Mean | P95 | API cost,50 queries |', '|---|---:|---:|---:|']
    for view, variant in [('Original backend before final filter', 'reference'), ('Current early route', 'deduplicated')]:
        m = result['saved_backend_measurements'][variant]
        t, c = m['request_latency_seconds'], m['api_cost_usd']
        lines.append(f"| {view} | {t['mean']:.3f}s | {t['p95']:.3f}s | ${c['known_total']} |")
    t = result['late_filter_processing_seconds']
    lines += ['', f"Separately measured pure late-filter processing averaged {1000*t['mean']:.3f}ms per query (P95 {1000*t['p95']:.3f}ms). This is an offline CPU operation measurement, not a new full-request latency result.", '',
        'Both versions and all earlier official scores remain preserved. These repeatedly reused topics and one saved generative ranking per route/query are an exploratory comparison; missing-grade bounds do not account for assessor error or generative variability. No application default was changed.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--protected-manifest', type=Path, required=True)
    parser.add_argument('--frozen-manifest', type=Path)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'final')
    parser.add_argument('--initialize-only', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    require(output.is_relative_to(HERE.resolve()), 'Outputs must stay inside official50_publication_v1')
    rows, judgments, groups, inputs, protected, frozen, frozen_path = initialize(args)
    if args.initialize_only:
        print(json.dumps(dict(status='frozen_before_calculation', queries=50, protected_files=protected,
                              frozen_search_inputs=frozen, protocol_sha256=sha(HERE / 'protocol.json'))))
        return
    original_labels = json.dumps(judgments, sort_keys=True)
    query_results, label_records, ranking_records, processing = [], [], [], []
    duplicate_totals = Counter()
    for row in rows:
        qid = row['query_id']
        old, new = row['reference_rankings']['haiku'], row['deduplicated_rankings']['haiku']
        tick = perf_counter()
        late_rows, removed = stable_rows(old, groups.group_for)
        processing.append(perf_counter() - tick)
        early_rows, early_removed = stable_rows(new, groups.group_for)
        require(not early_removed and len(early_rows) == 100, 'Saved early route is not100 unique publications')
        require(len(late_rows) >= 10, 'Saved original ranking cannot fill10 distinct displayed papers')
        a, b = [[p['publication_group'] for p in selected] for selected in (late_rows, early_rows)]
        labels, audit = publication_pool(judgments[qid], (old, new), groups.group_for)
        measured = evaluate_one(labels, a, b)
        duplicate_totals['original_top10_duplicate_slots'] += sum(p['source_rank'] <= 10 for p in removed)
        duplicate_totals['original_top100_duplicate_slots'] += len(removed)
        query_results.append(dict(query_id=qid, query=row['query'], metrics=measured,
                                  late_available_publications=len(a), early_available_publications=len(b),
                                  late_candidate_set_subset_of_early=set(a) <= set(b),
                                  label_coverage={k: v for k, v in audit.items() if not isinstance(v, list)}))
        label_records.append(dict(query_id=qid, labels=labels, **audit))
        ranking_records.append(dict(query_id=qid, late_filter=late_rows, early_unique=early_rows,
                                    removed_original_records=removed))
    aggregate = {view: mean_bounds([q['metrics'][view] for q in query_results]) for view in (*VIEWS, 'early_minus_late')}
    label_summary = dict(conflicting_query_publication_groups=sum(len(r['conflicting_publication_grades']) for r in label_records),
                         entirely_unjudged_returned_query_publication_groups=sum(len(r['entirely_unjudged_returned_publications']) for r in label_records),
                         unknown_query_publication_groups=sum(r['unknown_publications'] for r in label_records))
    result = dict(status='passed', query_count=50, query_ids=IDS, stage='haiku', aggregate=aggregate,
        per_query_decisions={m: classifications(query_results, m) for m in ('ndcg', 'mrr', 'recall')},
        late_publication_depth=official.summary([q['late_available_publications'] for q in query_results]),
        early_publication_depth=official.summary([q['early_available_publications'] for q in query_results]),
        candidate_set_relationship=dict(late_subset_of_early_queries=sum(q['late_candidate_set_subset_of_early'] for q in query_results),
                                        non_subset_query_ids=[q['query_id'] for q in query_results if not q['late_candidate_set_subset_of_early']]),
        duplicate_audit=dict(duplicate_totals, late_display_top10_duplicates=0, early_display_top10_duplicates=0),
        label_summary=label_summary, saved_backend_measurements=official.measurements(rows),
        late_filter_processing_seconds=dict(**official.summary(processing),
                                           measurement='One pure offline first-occurrence collapse per saved100-record list; not full-request latency.'),
        additional_API_calls=0, additional_API_cost_USD='0', source_judgments='supplied official TREC-COVID qrels',
        new_AI_judgments=False, supplied_qrels_modified=False, saved_rankings_modified=False,
        production_changes=False, corpus_wide_recall_claimed=False, fresh_blind_test_claimed=False,
        uncertainty='Exact missing-grade completion bounds, not confidence intervals; every unknown ranges0/1/2.',
        input_sha256=inputs, protected_old_files_unchanged=protected, frozen_search_inputs_unchanged=frozen)
    require(json.dumps(judgments, sort_keys=True) == original_labels, 'In-memory official qrels changed')
    require(official.check_manifest(args.protected_manifest) == protected, 'Protected inventory changed')
    require(official.check_manifest(frozen_path, frozen=True) == frozen, 'Frozen search input inventory changed')
    require(all(sha(path) == digest for path, digest in inputs.items()), 'Evaluation input changed during calculation')
    write(output / 'per_query.json', query_results)
    write(output / 'publication_judgments.json', label_records)
    write(output / 'collapsed_rankings.json', ranking_records)
    write(output / 'comparison.json', result)
    (output / 'REPORT.md').write_text(report_text(result))
    verification = dict(status='passed', exact_official50_inventory=True, saved_search_files_matched=100,
        each_publication_counted_once=True, conflicting_grades_unresolved=True,
        shared_publication_pool_per_query=True, paired_unknown_labels_shared=True,
        all_old_files_preserved=protected, frozen_search_inputs_preserved=frozen,
        new_searches=0, model_calls=0, network_calls=0, credential_access=False,
        input_sha256=inputs, output_sha256={p.name: sha(p) for p in output.iterdir()
            if p.name in ('per_query.json', 'publication_judgments.json', 'collapsed_rankings.json', 'comparison.json', 'REPORT.md')})
    write(output / 'verification.json', verification)
    print(json.dumps(dict(status='passed', queries=50, aggregate=aggregate, label_summary=label_summary,
                          output=str(output))))


if __name__ == '__main__':
    main()
