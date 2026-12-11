"""Offline official TREC-COVID50 evaluation; supplied corpus-ID qrels stay unchanged.

No search/model/network calls and no credential access. Output is confined to this
new evaluation folder. Publication aliases are diagnostics, never primary qrels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
sys.path.insert(0, str(ROOT))
from evaluation_support import read_inputs, library_metrics
from publication_identity import PublicationGroups

IDS = [str(i) for i in range(1, 51)]
VARIANTS = ('reference', 'deduplicated')
STAGES = ('bm25', 'minilm', 'haiku')
METRICS = {'nDCG@10': 'nDCG@10', 'Recall@100': 'Recall@100', 'MRR@10': 'RR@10'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def check_manifest(path, frozen=False):
    rows = read(path)
    require(isinstance(rows, dict) and rows, 'Empty protection/freeze manifest')
    for name, record in rows.items():
        file = (BASE / name).resolve()
        require(file.is_relative_to(BASE.resolve()) and file.is_file(), 'Missing/outside protected file: ' + name)
        digest = record['sha256'] if frozen else record
        require(sha(file) == digest, 'Protected/frozen file changed: ' + name)
    return len(rows)


def finite_nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def validate_run(data, queries, groups):
    rows = data['queries']
    require([r['query_id'] for r in rows] == IDS, 'All official query IDs1 through50 in order required')
    text = {q['_id']: q['text'] for q in queries}
    require(set(text) == set(IDS), 'Wrong official query inventory')
    for row in rows:
        qid = row['query_id']
        require(row['query'] == text[qid], 'Official query text changed: ' + qid)
        for variant in VARIANTS:
            rankings = row[variant + '_rankings']
            require(set(rankings) == set(STAGES), 'Wrong stage inventory: ' + qid + '/' + variant)
            require(all(isinstance(rankings[s], list) and len(rankings[s]) == len(set(rankings[s])) == 100
                        for s in STAGES), 'Expected100 distinct original corpus IDs per stage')
            require(all(isinstance(doc, str) and doc in groups.known_ids
                        for s in STAGES for doc in rankings[s]), 'Unknown/invalid returned corpus ID')
            require(set(rankings['bm25']) == set(rankings['minilm']) == set(rankings['haiku']), 'Cascade changed candidate membership')
            require(rankings['haiku'][20:] == rankings['minilm'][20:] and
                    set(rankings['haiku'][:20]) == set(rankings['minilm'][:20]), 'Haiku changed top20 membership or tail')
            if variant == 'deduplicated':
                require(all(len({groups.group_for(d) for d in rankings[s]}) == 100 for s in STAGES),
                        'Unique route repeats a verified publication')
            m = row[variant + '_measurements']
            require(finite_nonnegative(m.get('request_latency_seconds')), 'Missing/invalid request latency')
            require(type(m.get('retried')) is bool and type(m.get('fallback')) is bool, 'Incomplete retry/fallback coverage')
            require(type(m.get('api_generations')) is int and m['api_generations'] >= 0, 'Incomplete generation count')
            if m['fallback']:
                require(rankings['haiku'] == rankings['minilm'], 'Fallback did not preserve complete MiniLM order')
            cost = m.get('api_cost_usd')
            if cost is not None:
                amount = Decimal(str(cost))
                require(amount.is_finite() and amount >= 0, 'Invalid API usage cost')
    return rows


def verify_query_files(rows, input_path):
    checked = {}
    folder = input_path.parent / 'queries'
    expected = {f'{q}_{v}.json' for q in IDS for v in VARIANTS}
    require({p.name for p in folder.glob('*.json')} == expected, 'Saved result inventory differs from50x2')
    for row in rows:
        for variant in VARIANTS:
            path = folder / f"{row['query_id']}_{variant}.json"
            item = read(path)
            require(item['query_id'] == row['query_id'] and item['query'] == row['query'] and item['mode'] == variant,
                    'Saved result identity differs from evaluation input')
            require(item['rankings'] == row[variant + '_rankings'] and item['measurements'] == row[variant + '_measurements'],
                    'Saved rankings/measurements differ from evaluation input')
            checked[str(path.resolve())] = sha(path)
    return checked


def quantile(values, probability):
    ordered = sorted(values)
    require(ordered and 0 <= probability <= 1, 'Invalid quantile input')
    pos = (len(ordered) - 1) * probability
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summary(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                p95=quantile(values, .95), maximum=max(values), minimum=min(values),
                p95_method='linear empirical quantile')


def measurements(rows):
    result = {}
    for variant in VARIANTS:
        measured = [r[variant + '_measurements'] for r in rows]
        known = [Decimal(str(m['api_cost_usd'])) for m in measured if m.get('api_cost_usd') is not None]
        result[variant] = dict(
            request_latency_seconds=summary([m['request_latency_seconds'] for m in measured]),
            api_cost_usd=dict(known_total=str(sum(known, Decimal(0))),
                              all_queries_have_known_cost=len(known) == len(rows),
                              unknown_query_ids=[r['query_id'] for r, m in zip(rows, measured) if m.get('api_cost_usd') is None]),
            paid_generations=sum(m['api_generations'] for m in measured),
            retried_query_ids=[r['query_id'] for r, m in zip(rows, measured) if m['retried']],
            fallback_query_ids=[r['query_id'] for r, m in zip(rows, measured) if m['fallback']],
            searches=len(rows))
    return result


def duplicate_audit(ranking, group_for):
    first, repeats = {}, []
    for rank, doc in enumerate(ranking, 1):
        group = group_for(doc)
        if group in first:
            repeats.append(dict(document_id=doc, rank=rank, publication_group=group,
                                first_document_id=first[group][0], first_rank=first[group][1]))
        else:
            first[group] = doc, rank
    return dict(duplicate_top10_slots=sum(r['rank'] <= 10 for r in repeats),
                duplicate_top100_slots=len(repeats), unique_publications_top100=len(first), repeated_records=repeats)


def publication_diagnostics(rows, judgments, groups):
    """Counts only; never substitute alias grades into official document-ID qrels."""
    details, totals = [], defaultdict(Counter)
    for row in rows:
        qid = row['query_id']
        observed = defaultdict(list)
        unmapped = []
        for doc, grade in judgments[qid].items():
            if doc in groups.known_ids:
                observed[groups.group_for(doc)].append(dict(document_id=doc, grade=grade))
            else:
                unmapped.append(doc)
        conflicts = [dict(publication_group=g, observed_alias_judgments=items) for g, items in observed.items()
                     if len({x['grade'] for x in items}) > 1]
        query = dict(query_id=qid, official_judged_documents=len(judgments[qid]),
                     official_relevant_document_ids=sum(g >= 1 for g in judgments[qid].values()),
                     conflicting_alias_grade_groups=conflicts, qrel_ids_outside_group_corpus=unmapped,
                     variants={})
        for variant in VARIANTS:
            diagnostics = {}
            for stage in STAGES:
                ranking = row[variant + '_rankings'][stage]
                duplicates = duplicate_audit(ranking, groups.group_for)
                alias_only = []
                for rank, doc in enumerate(ranking, 1):
                    if doc in judgments[qid]:
                        continue
                    positives = [x['document_id'] for x in observed[groups.group_for(doc)] if x['grade'] >= 1]
                    if positives:
                        alias_only.append(dict(document_id=doc, rank=rank, publication_group=groups.group_for(doc),
                                               officially_relevant_other_alias_ids=positives))
                stage_diagnostic = dict(**duplicates,
                    unjudged_returned_records_with_positive_alias=alias_only,
                    unjudged_top10_records_with_positive_alias=sum(x['rank'] <= 10 for x in alias_only),
                    unjudged_top100_records_with_positive_alias=len(alias_only),
                    unjudged_top10_records=sum(d not in judgments[qid] for d in ranking[:10]),
                    unjudged_top100_records=sum(d not in judgments[qid] for d in ranking))
                diagnostics[stage] = stage_diagnostic
                counter = totals[variant + '/' + stage]
                for key in ('duplicate_top10_slots', 'duplicate_top100_slots', 'unique_publications_top100',
                            'unjudged_top10_records_with_positive_alias', 'unjudged_top100_records_with_positive_alias',
                            'unjudged_top10_records', 'unjudged_top100_records'):
                    counter[key] += stage_diagnostic[key]
                counter['queries_with_top10_duplicates'] += duplicates['duplicate_top10_slots'] > 0
                counter['queries_with_top100_duplicates'] += duplicates['duplicate_top100_slots'] > 0
            query['variants'][variant] = diagnostics
        unique_ids = set(row['deduplicated_rankings']['bm25'])
        unique_by_group = {groups.group_for(d): d for d in unique_ids}
        removed_positive = []
        for doc in row['reference_rankings']['bm25']:
            if judgments[qid].get(doc, 0) >= 1 and doc not in unique_ids and groups.group_for(doc) in unique_by_group:
                kept = unique_by_group[groups.group_for(doc)]
                removed_positive.append(dict(officially_relevant_removed_id=doc, supplied_grade=judgments[qid][doc],
                    retained_alias_id=kept, retained_alias_supplied_grade=judgments[qid].get(kept),
                    retained_alias_is_unjudged=kept not in judgments[qid]))
        query['positive_reference_candidate_ids_excluded_while_alias_retained'] = removed_positive
        details.append(query)
    return dict(
        policy='Diagnostic counts only. Aliases never inherit relevance in primary scoring; conflicting official grades are recorded without resolution.',
        qrel_alias_grade_conflict_groups=sum(len(q['conflicting_alias_grade_groups']) for q in details),
        queries_with_qrel_alias_grade_conflicts=sum(bool(q['conflicting_alias_grade_groups']) for q in details),
        positive_reference_ids_excluded_while_alias_retained=sum(len(q['positive_reference_candidate_ids_excluded_while_alias_retained']) for q in details),
        totals={key: dict(value) for key, value in totals.items()}, queries=details)


def evaluate_quality(rows, judgments):
    primary = {}
    for stage in STAGES:
        stage_result = {}
        for variant in VARIANTS:
            rankings = {r['query_id']: r[variant + '_rankings'][stage] for r in rows}
            per_query, macro = library_metrics(judgments, rankings)
            stage_result[variant] = dict(metrics={label: macro[key] for label, key in METRICS.items()}, per_query=per_query)
        differences = {}
        for label, key in METRICS.items():
            delta = {r['query_id']: stage_result['deduplicated']['per_query'][r['query_id']][key] -
                     stage_result['reference']['per_query'][r['query_id']][key] for r in rows}
            differences[label] = dict(mean_delta=statistics.mean(delta.values()),
                wins=sum(v > 1e-12 for v in delta.values()), losses=sum(v < -1e-12 for v in delta.values()),
                ties=sum(abs(v) <= 1e-12 for v in delta.values()), per_query=delta)
        stage_result['unique_minus_original'] = differences
        primary[stage] = stage_result
    return primary


def historical_context():
    path = ROOT / 'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1/comparison.json'
    saved = read(path)
    key = 'MiniLM + Haiku: clearer relevance prompt'
    return dict(path=str(path.resolve()), sha256=sha(path), metrics=saved['metrics'][key],
                latency=saved['latency'][key], estimated_api_cost_usd=saved['estimated_api_cost_usd'][key],
                note='Historical context only; earlier runtime/client/batch conditions and provider generation differ. Fresh paired runs are the main comparison.')


def report_text(result):
    lines = ['# Official50 TREC-COVID: original versus unique papers', '',
        'Both fixed versions ran all50 original BEIR TREC-COVID questions afresh. These are the repeatedly used official topics, '
        'not the50 AI-authored DRAFT questions and not a newly independent holdout.', '',
        '## Supplied-judgment quality', '',
        'Primary scores use the exact returned corpus IDs and unchanged supplied judgments. No duplicate collapse, alias relevance '
        'transfer, new AI grades, max-grade selection or unknown-completion range is used. Linear grades0/1/2 score nDCG@10; '
        'positive grades>=1 score Recall@100 and MRR@10. The two -1 sentinel rows are omitted as in earlier evaluations. '
        'Unjudged IDs receive zero evaluation credit, which does not establish scientific irrelevance.', '',
        '| Stage | Version | nDCG@10 | Recall@100 | MRR@10 | Duplicate top10 slots /500 | Duplicate top100 slots /5000 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for stage in STAGES:
        for variant in VARIANTS:
            m = result['primary_document_id_metrics'][stage][variant]['metrics']
            d = result['publication_diagnostics']['totals'][variant + '/' + stage]
            lines.append(f"| {stage} | {variant} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {d['duplicate_top10_slots']} | {d['duplicate_top100_slots']} |")
    lines += ['', 'All reported primary values come from the established ir_measures providers, independently checked against direct '
        'arithmetic for every query and aggregate. Recall is relative to supplied positive document IDs, not every relevant paper in the corpus.', '',
        '## Paired final-stage differences', '', '| Metric | Unique minus original | Improved / tied / worsened queries |', '|---|---:|---:|']
    for name, delta in result['primary_document_id_metrics']['haiku']['unique_minus_original'].items():
        lines.append(f"| {name} | {delta['mean_delta']:+.6f} | {delta['wins']} / {delta['ties']} / {delta['losses']} |")
    lines += ['', 'One fresh generation per version/query under the unchanged validation, one corrective retry and complete-MiniLM '
        'fallback policy. This paired observation does not remove generative/provider variability or reuse-of-topics bias.', '',
        '## Latency and cost', '', '| Version | Mean | Median | P95 | Maximum | Usage-priced API cost | Retries / fallbacks |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for variant in VARIANTS:
        m = result['measurements'][variant]; t = m['request_latency_seconds']; c = m['api_cost_usd']
        cost = '$' + c['known_total'] + ('' if c['all_queries_have_known_cost'] else ' (incomplete billing coverage)')
        lines.append(f"| {variant} | {t['mean']:.3f}s | {t['median']:.3f}s | {t['p95']:.3f}s | {t['maximum']:.3f}s | {cost} | {len(m['retried_query_ids'])} / {len(m['fallback_query_ids'])} |")
    lines += ['', 'Warmed uncached backend requests, Compare disabled. Initialization, browser rendering and separately measured '
        'artifact/checkpoint capture overhead are excluded as documented in the runner protocol. Costs are returned-usage price estimates; '
        'the provider invoice is authoritative. No paid warm-up, repeated quality-based requests or automatic production promotion.', '',
        '## Publication identity diagnostics', '',
        'The unique route retains the first highest-BM25-ranked matching record in each verified publication group. If that ID is unjudged '
        'but a different alias was judged relevant, the primary official evaluation still grants the returned ID zero credit. Conversely, '
        'the official document-ID denominator can count several aliases as separate relevant records. These effects are reported, not repaired '
        'by editing the answer sheet. Existing alias-grade disagreements are preserved.', '',
        f"Official alias-grade conflict groups across questions: {result['publication_diagnostics']['qrel_alias_grade_conflict_groups']}. "
        f"Relevant original candidate IDs excluded while another verified alias was retained: {result['publication_diagnostics']['positive_reference_ids_excluded_while_alias_retained']}.", '',
        'Per-query alias-only positive matches, removed judged IDs and duplicate records are in comparison.json; no secondary relevance '
        'scores are substituted for the primary benchmark.', '', '## Historical context', '',
        'The preserved clearer-prompt historical report scored nDCG@10 '
        f"{result['historical_context']['metrics']['nDCG@10']:.4f}, Recall@100 {result['historical_context']['metrics']['Recall@100']:.4f}, "
        f"MRR@10 {result['historical_context']['metrics']['MRR@10']:.4f}. Its earlier latency is historical context only; "
        'the contemporaneous original-versus-unique run above is the main speed and quality comparison.', '',
        f"Preservation checks passed for {result['protected_old_files_unchanged']} original files and "
        f"{result['frozen_input_files_unchanged']} frozen run inputs. Official qrels and earlier results remain unchanged.", '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--protected-manifest', type=Path, required=True)
    parser.add_argument('--frozen-manifest', type=Path)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'final')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    require(output.is_relative_to(HERE.resolve()), 'Output must stay under official50_eval_v1')
    frozen_path = args.frozen_manifest or args.input.parent / 'frozen_inputs.json'
    protected = check_manifest(args.protected_manifest)
    frozen = check_manifest(frozen_path, frozen=True)
    queries, judgments, sentinel = read_inputs()
    data = read(args.input)
    groups_path = Path(data['groups'])
    groups = PublicationGroups.load(groups_path)
    rows = validate_run(data, queries, groups)
    inputs = verify_query_files(rows, args.input)
    paths = [args.input, args.protected_manifest, frozen_path, groups_path, groups_path.with_name('manifest.json'),
             ROOT / 'data/raw/queries.jsonl', ROOT / 'data/raw/qrels/test.tsv', ROOT / 'results/download_manifest.json',
             ROOT / 'evaluation_support.py', ROOT.parent / 'SciFact/evaluate.py', Path(__file__)]
    inputs.update({str(p.resolve()): sha(p) for p in paths})
    qrels_before = json.dumps(judgments, sort_keys=True)
    primary = evaluate_quality(rows, judgments)
    diagnostics = publication_diagnostics(rows, judgments, groups)
    require(json.dumps(judgments, sort_keys=True) == qrels_before, 'In-memory supplied qrels changed')
    history = historical_context()
    inputs[history['path']] = history['sha256']
    result = dict(status='passed', query_count=50, searches=100, query_ids=IDS,
        primary_document_id_metrics=primary, publication_diagnostics=diagnostics,
        measurements=measurements(rows), historical_context=history,
        supplied_usable_qrel_rows=sum(len(v) for v in judgments.values()), skipped_minus_one_sentinel_rows=len(sentinel),
        qrel_grade_counts=dict(Counter(str(g) for q in judgments.values() for g in q.values())),
        primary_qrels_modified=False, primary_alias_relevance_transfer=False, new_AI_judgments=False,
        official_topics_reused=True, fresh_blind_test_claimed=False,
        group_map_sha256=groups.revision, protected_old_files_unchanged=protected,
        frozen_input_files_unchanged=frozen, input_sha256=inputs,
        metric_providers={'nDCG@10': 'ir_measures/pytrec_eval', 'Recall@100': 'ir_measures/pytrec_eval', 'MRR@10': 'ir_measures/msmarco'},
        independent_direct_metric_checks=True, inference_rerun=False, network_calls=0, credential_access=False)
    require(check_manifest(args.protected_manifest) == protected and check_manifest(frozen_path, frozen=True) == frozen,
            'Protection/freeze inventory changed during evaluation')
    require(all(sha(path) == digest for path, digest in inputs.items()), 'Evaluation input changed during calculation')
    write(output / 'comparison.json', result)
    (output / 'REPORT.md').write_text(report_text(result))
    verification = dict(status='passed', exact_official50_inventory=True, saved_search_files_matched=100,
        established_library_and_direct_metrics_agree=True, supplied_qrels_preserved=True,
        primary_alias_grade_transfer=False, old_files_preserved=protected, frozen_files_preserved=frozen,
        ranking_or_judgment_mutations=False, network_calls=0, inference_calls=0, credential_access=False,
        input_sha256=inputs, output_sha256={p.name: sha(p) for p in output.iterdir()
            if p.name in ('comparison.json', 'REPORT.md')})
    write(output / 'verification.json', verification)
    print(json.dumps(dict(status='passed', query_count=50, searches=100, output=str(output),
                          final_stage={v: primary['haiku'][v]['metrics'] for v in VARIANTS})))


if __name__ == '__main__':
    main()
