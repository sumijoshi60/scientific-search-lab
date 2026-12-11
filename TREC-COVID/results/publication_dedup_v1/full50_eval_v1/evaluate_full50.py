"""Offline, fixed-ranking full-50 comparison before/after new evidence.

Reads no credentials, starts no models, and performs no network calls. Raw
judgment files and saved results remain unchanged. All output stays here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import importlib.util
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
spec = importlib.util.spec_from_file_location('fixed_publication_evaluator', ROOT/'evaluate_publication_dedup.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from publication_identity import PublicationGroups

IDS = [f'DRAFT-{n:02}' for n in range(1, 51)]
STAGES = ('bm25', 'minilm', 'haiku')
TOL = 1e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def check_protected(path):
    manifest = read(path)
    require(isinstance(manifest, dict) and bool(manifest), 'Protection manifest is empty')
    for name, digest in manifest.items():
        file = (BASE/Path(name)).resolve()
        require(file.is_relative_to(BASE.resolve()) and file.is_file(), 'Invalid/missing protected file: '+name)
        require(core.sha(file) == digest, 'Protected file changed: '+name)
    return len(manifest)


def validate_run(data):
    rows = data['queries']
    require([r['query_id'] for r in rows] == IDS, 'Exactly DRAFT-01 through DRAFT-50 in frozen order are required')
    questions = {r['query_id']:r['text'] for r in read(ROOT/'results/new_questions_stage_eval_v1/protocol.json')['questions']}
    for row in rows:
        qid = row['query_id']
        require(row['query'] == questions[qid], 'Frozen question text changed: '+qid)
        for variant in core.VARIANTS:
            rankings = row[variant+'_rankings']
            require(set(rankings) == set(STAGES), 'Wrong stage inventory: '+qid+'/'+variant)
            require(all(len(rankings[s]) == len(set(rankings[s])) == 100 for s in STAGES), 'Expected 100 original IDs per stage: '+qid+'/'+variant)
            require(set(rankings['bm25']) == set(rankings['minilm']) == set(rankings['haiku']), 'Candidate membership changed inside cascade: '+qid+'/'+variant)
            require(rankings['haiku'][20:] == rankings['minilm'][20:] and set(rankings['haiku'][:20]) == set(rankings['minilm'][:20]), 'Haiku did not preserve top-20 permutation/tail: '+qid+'/'+variant)
            measurements = row.get(variant+'_measurements')
            require(isinstance(measurements, dict), 'Missing measurements: '+qid+'/'+variant)
            elapsed = measurements.get('request_latency_seconds')
            require(isinstance(elapsed, Real) and not isinstance(elapsed, bool) and math.isfinite(elapsed) and elapsed >= 0, 'Missing/invalid measured latency: '+qid+'/'+variant)
            require(type(measurements.get('fallback')) is bool and type(measurements.get('retried')) is bool, 'Retry/fallback coverage is incomplete: '+qid+'/'+variant)
    return rows


def index_labels(rows):
    result = {}
    for row in rows:
        key = row['query_id'], row['paper_id']
        require(key not in result, 'Duplicate question-paper judgment')
        require(row['query_id'] in IDS, 'Judgment for an unexpected query')
        grade = row['grade']
        require(grade is None or (type(grade) is int and grade in (0, 1, 2)), 'Invalid judgment grade')
        result[key] = row
    return result


def label_extension(before, after):
    old, new = index_labels(before), index_labels(after)
    require(set(old) <= set(new), 'A previous question-paper judgment disappeared')
    known = {key for key,row in old.items() if row['grade'] is not None}
    require(all(old[key] == new[key] for key in known), 'A previously known judgment dictionary changed')
    resolved = [key for key,row in old.items() if row['grade'] is None and new[key]['grade'] is not None]
    added = [key for key in new if key not in old]
    return dict(original_pairs=len(old), after_pairs=len(new), previous_known_dictionaries_preserved=len(known),
        previous_unknown_pairs_resolved=len(resolved), added_pairs=len(added),
        newly_added_graded_pairs=sum(new[k]['grade'] is not None for k in added),
        before_unknown_pairs=sum(r['grade'] is None for r in before),
        after_unknown_pairs=sum(r['grade'] is None for r in after),
        new_grade_counts=dict(Counter(str(new[k]['grade']) for k in resolved+added)))


def pooled_group_labels(query_rows, labels, group_for):
    by_query = defaultdict(list)
    for row in labels:
        by_query[row['query_id']].append(row)
    result = {}
    for query in query_rows:
        qid = query['query_id']
        grouped, _, _ = core.publication_labels(by_query[qid], group_for)
        for variant in core.VARIANTS:
            for ids in query[variant+'_rankings'].values():
                for doc in ids:
                    grouped.setdefault(group_for(doc), None)
        result[qid] = grouped
    return result


def check_refinement(query_rows, before_labels, after_labels, group_for):
    old = pooled_group_labels(query_rows, before_labels, group_for)
    new = pooled_group_labels(query_rows, after_labels, group_for)
    for qid in IDS:
        require(set(old[qid]) == set(new[qid]), 'Judging changed the shared publication pool: '+qid)
        require(all(new[qid][g] == grade for g,grade in old[qid].items() if grade is not None),
                'New evidence contradicted an existing known publication label; explicit conflict review is needed: '+qid)
    return old, new


def assert_nested(before, after, label):
    for metric in ('ndcg', 'mrr'):
        require(after[metric+'_min'] >= before[metric+'_min']-TOL and after[metric+'_max'] <= before[metric+'_max']+TOL,
                'Evidence amendment expanded a fixed-pool bound: '+label+'/'+metric)


def verify_interval_refinement(before, after):
    checks = 0
    for a,b in zip(before['queries'], after['queries']):
        require(a['query_id'] == b['query_id'] and a['pool_size'] == b['pool_size'], 'Per-query pool changed')
        for stage in STAGES:
            for variant in core.VARIANTS:
                assert_nested(a['stages'][stage][variant], b['stages'][stage][variant], a['query_id']+'/'+stage+'/'+variant)
                checks += 2
            ap,bp = a['stages'][stage]['paired_delta'],b['stages'][stage]['paired_delta']
            if ap['available'] and bp['available']:
                assert_nested(ap,bp,a['query_id']+'/'+stage+'/paired')
                checks += 2
    for stage in STAGES:
        for variant in core.VARIANTS:
            assert_nested(before['stages'][stage][variant],after['stages'][stage][variant],'macro/'+stage+'/'+variant)
            checks += 2
        ap,bp=before['stages'][stage]['paired_delta'],after['stages'][stage]['paired_delta']
        if ap['available'] and bp['available']:
            assert_nested(ap,bp,'macro/'+stage+'/paired')
            checks += 2
    return checks


def actual_display_metrics(query_rows, pool, group_for, max_unknown_union=12):
    """Zero later duplicate gain without moving the original visible positions.

    Zero sentinels exist only inside this calculation, never in saved qrels.
    Adding known-zero labels leaves the common publication-pool IDCG unchanged.
    """
    result=[]
    for query in query_rows:
        qid=query['query_id'];labels=dict(pool[qid]);positions={v:{} for v in core.VARIANTS}
        duplicate_counts={v:{} for v in core.VARIANTS}
        for variant in core.VARIANTS:
            for stage in STAGES:
                seen=set();ranked=[];duplicates=0
                for rank,doc in enumerate(query[variant+'_rankings'][stage],1):
                    group=group_for(doc)
                    if group in seen:
                        sentinel=('known_zero_duplicate_slot',variant,stage,rank,doc)
                        labels[sentinel]=0;ranked.append(sentinel);duplicates+=rank<=10
                    else:
                        seen.add(group);ranked.append(group)
                positions[variant][stage]=ranked;duplicate_counts[variant][stage]=duplicates
        row=dict(query_id=qid,pool_size=len(pool[qid]),stages={})
        for stage in STAGES:
            a,b=positions['reference'][stage],positions['deduplicated'][stage]
            unknown={g for g in a[:10]+b[:10] if labels[g] is None}
            paired=(dict(available=True,**core.metrics.paired_delta_bounds(labels,a,b,max_unknown_union=max_unknown_union))
                if len(unknown)<=max_unknown_union else dict(available=False,unknown_union=len(unknown),
                    reason='Exact paired guard exceeded; no subset or approximation.'))
            row['stages'][stage]=dict(reference=core.metrics.metric_bounds(labels,a),
                deduplicated=core.metrics.metric_bounds(labels,b),paired_delta=paired,
                reference_duplicate_slots_at10=duplicate_counts['reference'][stage],
                deduplicated_duplicate_slots_at10=duplicate_counts['deduplicated'][stage])
        result.append(row)
    aggregate={}
    for stage in STAGES:
        items=[r['stages'][stage]for r in result];paired=[r['paired_delta']for r in items]
        aggregate[stage]=dict(reference=core.mean_bounds([r['reference']for r in items]),
            deduplicated=core.mean_bounds([r['deduplicated']for r in items]),
            paired_delta=(dict(available=True,**core.mean_bounds(paired))if all(r['available']for r in paired)
                else dict(available=False,unavailable_query_ids=[q['query_id']for q in result if not q['stages'][stage]['paired_delta']['available']])))
    return dict(query_ids=[r['query_id']for r in query_rows],query_count=len(query_rows),stages=aggregate,queries=result,
        estimand='Secondary actual-display ranking: later duplicate publication occurrences receive zero additional gain at their original positions; no shifting/backfilling.',
        synthetic_zero_slots_written_to_qrels=False,same_publication_pool_IDCG=True)


def quantile(values, probability):
    ordered = sorted(values)
    require(bool(ordered), 'Cannot summarize no measurements')
    pos = (len(ordered)-1)*probability
    low,high = math.floor(pos),math.ceil(pos)
    return ordered[low]+(ordered[high]-ordered[low])*(pos-low)


def measurements(rows):
    result = {}
    for variant in core.VARIANTS:
        summary = core.measurement_summary(rows, variant)
        values = [r[variant+'_measurements']['request_latency_seconds'] for r in rows]
        summary['request_latency_seconds'].update(p95=quantile(values,.95),minimum=min(values),
            p95_method='linear empirical quantile')
        for key in ('local_seconds','haiku_seconds','grouping_seconds'):
            vals = [r[variant+'_measurements'].get(key) for r in rows]
            vals = [v for v in vals if isinstance(v,Real) and not isinstance(v,bool)]
            if vals:
                summary[key].update(p95=quantile(vals,.95),p95_method='linear empirical quantile')
        summary['searches']=len(rows)
        summary['total_generations_recorded']=sum(r[variant+'_measurements'].get('api_generations',0) for r in rows)
        result[variant]=summary
    return result


def decisions(result):
    output = {}
    for stage in STAGES:
        output[stage] = {}
        for metric in ('ndcg','mrr'):
            counts=Counter();details=[]
            for query in result['queries']:
                delta=query['stages'][stage]['paired_delta']
                if not delta['available']:
                    kind='unavailable'
                elif delta[metric+'_min'] > TOL:
                    kind='definite_win'
                elif delta[metric+'_max'] < -TOL:
                    kind='definite_loss'
                elif abs(delta[metric+'_min']) <= TOL and abs(delta[metric+'_max']) <= TOL:
                    kind='definite_tie'
                else:
                    kind='uncertain'
                counts[kind]+=1;details.append(dict(query_id=query['query_id'],classification=kind,
                    **({metric+'_min':delta[metric+'_min'],metric+'_max':delta[metric+'_max']} if delta['available'] else {})))
            output[stage][metric]=dict(counts=dict(counts),queries=details,
                rule='Only shared-label paired bounds strictly above/below zero establish wins/losses; no midpoint decisions.')
    return output


def report_text(bundle):
    before,after=bundle['before_judging'],bundle['after_judging']
    lines=['# Full 50-question original versus unique-publication comparison','',
        'All 50 accepted new questions were run through both fixed versions. The original version, its records and earlier reports remain saved. '
        'This is an exploratory follow-up using AI judgments and the first valid result under the fixed one-retry/fallback policy; it is not a fresh independent or human-validated blind test.','',
        'Primary quality stable-collapses the original complete ranking into unique publications before taking its top 10, '
        'so the quality control represents a cheap display-only deduplication alternative. Actual duplicate-filled display counts are reported separately. '
        'Each publication receives relevance credit once. Both variants and judging phases share the same expanded pool.','',
        '## Quality after the evidence review','',
        '| Stage | Original publication nDCG@10 | Unique route nDCG@10 | Original MRR@10 | Unique MRR@10 | Duplicate slots among 500 raw top-10 positions: original / unique |',
        '|---|---:|---:|---:|---:|---:|']
    for stage in STAGES:
        item=after['stages'][stage];a,b=item['reference'],item['deduplicated']
        lines.append(f"| {stage} | {a['ndcg_min']:.4f}–{a['ndcg_max']:.4f} | {b['ndcg_min']:.4f}–{b['ndcg_max']:.4f} | {a['mrr_min']:.4f}–{a['mrr_max']:.4f} | {b['mrr_min']:.4f}–{b['mrr_max']:.4f} | {item['reference_duplicate_slots_in_raw_top10']} / {item['deduplicated_duplicate_slots_in_raw_top10']} |")
    lines += ['', 'These are exact missing-label completion bounds, not confidence intervals. Unknowns outside the top 10 can affect IDCG. '
        'The bounds omit AI-label errors and papers outside this pool. No corpus-wide Recall@100 is claimed.','',
        '## Shared-label paired differences (unique minus original)','',
        '| Stage | nDCG@10 difference bounds | MRR@10 difference bounds |','|---|---:|---:|']
    for stage in STAGES:
        d=after['stages'][stage]['paired_delta']
        lines.append(f"| {stage} | {d['ndcg_min']:.4f}–{d['ndcg_max']:.4f} | {d['mrr_min']:.4f}–{d['mrr_max']:.4f} |" if d['available'] else
                     f"| {stage} | Unavailable: exact unknown-union guard exceeded | Unavailable |")
    lines += ['', 'A paired interval crossing zero does not establish an accuracy improvement or deterioration. '
        'Per-query wins/losses use only interval-decidable signs; no midpoint or best-subset selection is used.','',
        '## Secondary actual-display quality','',
        'This secondary view retains the original screen positions and gives later occurrences of the same publication zero additional relevance gain. '
        'It does not backfill the original top 10. The publication-pool ideal ranking is identical to the primary metric; zero placeholders are used only inside the calculation, never saved as qrels.','',
        '| Stage | Original actual-display nDCG@10 | Unique actual-display nDCG@10 | Original MRR@10 | Unique MRR@10 |',
        '|---|---:|---:|---:|---:|']
    for stage in STAGES:
        item=bundle['actual_display_after_judging']['stages'][stage];a,b=item['reference'],item['deduplicated']
        lines.append(f"| {stage} | {a['ndcg_min']:.4f}–{a['ndcg_max']:.4f} | {b['ndcg_min']:.4f}–{b['ndcg_max']:.4f} | {a['mrr_min']:.4f}–{a['mrr_max']:.4f} | {b['mrr_min']:.4f}–{b['mrr_max']:.4f} |")
    lines += ['',
        '## Latency and cost','', '| Variant | Mean | Median | P95 | Maximum | Recorded generation cost | Retries / fallbacks |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for variant in core.VARIANTS:
        m=bundle['measurements'][variant];t=m['request_latency_seconds'];c=m['api_cost_usd']
        cost='$'+c['known_total']+(' (incomplete cost coverage)' if not c['all_queries_have_known_cost'] else '')
        lines.append(f"| {variant} | {t['mean']:.3f} s | {t['median']:.3f} s | {t['p95']:.3f} s | {t['max']:.3f} s | {cost} | {len(m['retried_query_ids'])} / {len(m['fallback_query_ids'])} |")
    lines += ['', 'Timing is the recorded warmed uncached backend latency with Compare disabled; initialization, browser rendering and checkpoint I/O are excluded as documented by the runner. '
        'Provider variability and local conditions can affect timing. Costs are estimates from returned usage, not invoice claims.','',
        '## Evidence amendment','', json.dumps(bundle['label_extension'],indent=2), '',
        'Before/after judging metrics were recomputed from identical saved rankings. Every previously non-null dictionary is unchanged; '
        'newly surfaced unjudged publications stay unknown if available evidence is insufficient. Known alias disagreements remain unknown, never resolved by taking the largest grade. '
        'No reranking or tuning occurred during judging/recomputation.','',
        'The before/after bound details, per-query duplicate audits, agreeing-alias propagation and conflict records, decision counts, '
        'secondary corpus-ID sensitivities, input hashes and protection verification are in comparison.json.','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--before-labels',type=Path,default=ROOT/'results/top10_fulltext_followup_v1/ai_relevance_judgments_v3.json')
    parser.add_argument('--after-labels',type=Path)
    parser.add_argument('--protected-manifest',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=HERE/'final')
    args=parser.parse_args()
    output=args.output_dir.resolve()
    require(output.is_relative_to(HERE.resolve()),'Outputs must stay inside full50_eval_v1')
    protected=check_protected(args.protected_manifest)
    data=read(args.input);rows=validate_run(data)
    groups_path=Path(data['groups']);groups=PublicationGroups.load(groups_path)
    before_labels=read(args.before_labels);after_path=args.after_labels or args.before_labels
    after_labels=read(after_path)
    extension=label_extension(before_labels,after_labels)
    old_pool,new_pool=check_refinement(rows,before_labels,after_labels,groups.group_for)
    inputs={str(p.resolve()):core.sha(p) for p in [args.input,args.before_labels,after_path,args.protected_manifest,
        groups_path,groups_path.with_name('manifest.json'),ROOT/'evaluate_publication_dedup.py',core.METRICS,Path(__file__)]}
    before=core.evaluate_queries(rows,before_labels,groups.group_for)
    after=core.evaluate_queries(rows,after_labels,groups.group_for)
    nesting_checks=verify_interval_refinement(before,after)
    display_before=actual_display_metrics(rows,old_pool,groups.group_for)
    display_after=actual_display_metrics(rows,new_pool,groups.group_for)
    nesting_checks+=verify_interval_refinement(display_before,display_after)
    bundle=dict(status='passed',query_count=50,expected_searches=100,query_ids=IDS,group_map_revision=groups.revision,
        before_judging=before,after_judging=after,label_extension=extension,
        actual_display_before_judging=display_before,actual_display_after_judging=display_after,
        measurements=measurements(rows),per_query_decisions=decisions(after),
        actual_display_per_query_decisions=decisions(display_after),
        protected_old_files_unchanged=protected,interval_nesting_checks=nesting_checks,
        input_sha256=inputs,assessor_type='AI',human_validated=False,
        inference_rerun=False,search_settings_changed=False,corpus_recall_claimed=False,
        accuracy_generalization_claimed=False)
    require(check_protected(args.protected_manifest)==protected,'Protection inventory changed')
    require(all(core.sha(p)==digest for p,digest in inputs.items()),'Evaluation input changed during calculation')
    write(output/'before_judging.json',before);write(output/'after_judging.json',after)
    write(output/'comparison.json',bundle)
    (output/'REPORT.md').write_text(report_text(bundle))
    verification=dict(status='passed',query_count=50,search_count=100,exact_full_query_inventory=True,
        all_original_known_judgment_dictionaries_preserved=True,all_original_pairs_retained=True,
        same_before_after_publication_pools=True,all_metric_intervals_nested=True,
        interval_nesting_checks=nesting_checks,protected_old_files_unchanged=protected,
        rankings_or_judgments_modified=False,network_calls=0,credential_access=False,
        input_sha256=inputs,output_sha256={p.name:core.sha(p)for p in output.iterdir()if p.name in
            ['before_judging.json','after_judging.json','comparison.json','REPORT.md']})
    write(output/'verification.json',verification)
    print(json.dumps(dict(status='passed',queries=50,labels_resolved=extension['previous_unknown_pairs_resolved'],
        new_graded_pairs=extension['newly_added_graded_pairs'],output=str(output),protected_old_files=protected)))


if __name__=='__main__':main()
