"""Offline publication-level comparison of preserved and deduplicated rankings.

The primary reference is a stable-collapse control: duplicate publications are
removed from BOTH complete ranking lists before selecting the top ten. This
isolates candidate/reranking changes from merely hiding duplicate display rows.
No labels, search results, credentials, models or network services are modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import importlib.util
import json
from numbers import Real
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results/publication_dedup_v1'
METRICS = ROOT/'results/new_questions_stage_eval_v1/unknown_metrics.py'
spec = importlib.util.spec_from_file_location('preserved_unknown_metric_bounds', METRICS)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
BOUND_KEYS = ('ndcg_min', 'ndcg_max', 'mrr_min', 'mrr_max')
VARIANTS = ('reference', 'deduplicated')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def collapse_ranking(ranking, group_for):
    """Stable first-publication occurrence; no duplicate gets repeated credit."""
    if not isinstance(ranking, list) or not all(isinstance(d, str) and d for d in ranking):
        raise ValueError('A ranking must be a list of nonempty corpus ID strings')
    if len(ranking) != len(set(ranking)):
        raise ValueError('A ranking contains repeated corpus IDs')
    first, unique, duplicates = {}, [], []
    for rank, doc in enumerate(ranking, 1):
        group = group_for(doc)
        if group in first:
            duplicates.append(dict(document_id=doc, publication_group=group, rank=rank,
                                   first_document_id=first[group][0], first_rank=first[group][1]))
        else:
            first[group] = doc, rank
            unique.append(group)
    first10 = ranking[:10]
    return dict(ranking=unique, raw_depth=len(ranking), unique_publications=len(unique),
                removed_duplicate_records=len(duplicates), duplicate_records=duplicates,
                unique_publications_in_raw_top10=len({group_for(d) for d in first10}),
                duplicate_slots_in_raw_top10=len(first10)-len({group_for(d) for d in first10}))


def publication_labels(rows, group_for):
    """Agreeing known aliases supply one grade; conflicting known grades stay unknown."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        doc, grade = row['paper_id'], row['grade']
        if doc in seen:
            raise ValueError('Duplicate judgment ID within one query')
        seen.add(doc)
        if grade is not None and (isinstance(grade, bool) or grade not in (0, 1, 2)):
            raise ValueError('Judgments must be 0, 1, 2 or unknown')
        groups[group_for(doc)].append((doc, grade))
    labels, conflicts, propagated = {}, [], []
    for group, aliases in groups.items():
        known = {grade for _, grade in aliases if grade is not None}
        if len(known) > 1:
            labels[group] = None
            conflicts.append(dict(publication_group=group, observed_alias_grades=[
                dict(paper_id=d, grade=g) for d, g in aliases]))
        else:
            labels[group] = next(iter(known), None)
            if known and any(g is None for _, g in aliases):
                propagated.append(dict(publication_group=group, grade=labels[group],
                                       known_ids=[d for d, g in aliases if g is not None],
                                       unknown_alias_ids=[d for d, g in aliases if g is None]))
    return labels, conflicts, propagated


def mean_bounds(rows):
    return {key: statistics.mean(r[key] for r in rows) for key in BOUND_KEYS}


def evaluate_queries(query_rows, judgments, group_for, max_unknown_union=12):
    """Pure comparison over a shared frozen-label/returned-publication pool."""
    if not query_rows:
        raise ValueError('At least one explicitly selected query is required')
    ids = [row['query_id'] for row in query_rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated query IDs')
    label_rows = defaultdict(list)
    for row in judgments:
        label_rows[row['query_id']].append(row)
    result = []
    stages = None
    for query in query_rows:
        qid = query['query_id']
        if qid not in label_rows:
            raise ValueError('No frozen judgments for query '+qid)
        reference, new = query['reference_rankings'], query['deduplicated_rankings']
        if not reference or set(reference) != set(new):
            raise ValueError('Reference and new stage inventories differ')
        if stages is None:
            stages = tuple(reference)
        if set(stages) != set(reference):
            raise ValueError('All selected queries must have the same stages')
        grouped, conflicts, propagated = publication_labels(label_rows[qid], group_for)
        raw_labels = {r['paper_id']:r['grade'] for r in label_rows[qid]}
        frozen_groups = set(grouped)
        collapsed = {variant:{} for variant in VARIANTS}
        for variant, rankings in (('reference',reference), ('deduplicated',new)):
            for stage in stages:
                collapsed[variant][stage] = collapse_ranking(rankings[stage], group_for)
                if variant == 'deduplicated' and collapsed[variant][stage]['removed_duplicate_records']:
                    raise ValueError(f'New route still repeats publications: {qid}/{stage}')
                for doc in rankings[stage]:
                    raw_labels.setdefault(doc, None)
                    grouped.setdefault(group_for(doc), None)
        row = dict(query_id=qid, query=query.get('query'), pool_size=len(grouped),
                   pool_unknown=sum(g is None for g in grouped.values()),
                   frozen_labeled_publications=len(frozen_groups),
                   returned_groups_added_as_unknown=sorted(set(grouped)-frozen_groups),
                   conflicting_alias_labels=conflicts, agreeing_known_alias_propagations=propagated,
                   stages={})
        for stage in stages:
            a, b = collapsed['reference'][stage], collapsed['deduplicated'][stage]
            top_unknown = {d for d in a['ranking'][:10]+b['ranking'][:10] if grouped[d] is None}
            paired = (dict(available=True, **metrics.paired_delta_bounds(
                grouped,a['ranking'],b['ranking'],max_unknown_union=max_unknown_union))
                if len(top_unknown) <= max_unknown_union else
                dict(available=False, unknown_union=len(top_unknown),
                     reason='Exact paired unknown-union guard exceeded; no approximation or subset substitution.'))
            row['stages'][stage] = dict(
                reference=metrics.metric_bounds(grouped,a['ranking']),
                deduplicated=metrics.metric_bounds(grouped,b['ranking']),
                paired_delta=paired,
                reference_duplicate_audit={k:v for k,v in a.items() if k!='ranking'},
                deduplicated_duplicate_audit={k:v for k,v in b.items() if k!='ranking'},
                identifier_sensitivity_reference=metrics.metric_bounds(raw_labels,reference[stage]),
                identifier_sensitivity_deduplicated=metrics.metric_bounds(raw_labels,new[stage]))
        result.append(row)
    aggregate = {}
    for stage in stages:
        items = [q['stages'][stage] for q in result]
        paired = [r['paired_delta'] for r in items]
        aggregate[stage] = dict(
            reference=mean_bounds([r['reference'] for r in items]),
            deduplicated=mean_bounds([r['deduplicated'] for r in items]),
            paired_delta=(dict(available=True, **mean_bounds(paired)) if all(r['available'] for r in paired)
                else dict(available=False, unavailable_query_ids=[
                    q['query_id'] for q in result if not q['stages'][stage]['paired_delta']['available']])),
            reference_duplicate_slots_in_raw_top10=sum(r['reference_duplicate_audit']['duplicate_slots_in_raw_top10'] for r in items),
            deduplicated_duplicate_slots_in_raw_top10=sum(r['deduplicated_duplicate_audit']['duplicate_slots_in_raw_top10'] for r in items),
            reference_unique_publications_in_raw_top10=sum(r['reference_duplicate_audit']['unique_publications_in_raw_top10'] for r in items),
            deduplicated_unique_publications_in_raw_top10=sum(r['deduplicated_duplicate_audit']['unique_publications_in_raw_top10'] for r in items),
            identifier_sensitivity_reference=mean_bounds([r['identifier_sensitivity_reference'] for r in items]),
            identifier_sensitivity_deduplicated=mean_bounds([r['identifier_sensitivity_deduplicated'] for r in items]))
    return dict(query_ids=ids,query_count=len(ids), stages=aggregate, queries=result,
        primary_estimand='Stable-collapse publication ranking; reference is a post-hoc deduplicated display control.',
        label_policy='Agreeing known grades supply group relevance; conflicting known grades and entirely unjudged groups remain unknown.',
        pool_policy='One shared per-query pool: all frozen labeled groups plus union of all returned reference/new groups.',
        missing_label_bounds='Exact 0/1/2 completion bounds conditional on this pool, not confidence intervals.',
        unknowns_outside_top10_affect_IDCG=True, recall_at100_claimed=False,
        identifier_metrics='Secondary corpus-ID sensitivity only; not the primary publication-quality comparison.',
        experimental_followup=True, fresh_blind_test_claimed=False, assessor_type='AI',human_validated=False)


def measurement_summary(query_rows, variant):
    rows = [r.get(variant+'_measurements',{}) for r in query_rows]
    keys = sorted({k for r in rows for k,v in r.items() if isinstance(v,Real) and not isinstance(v,bool)})
    output = {}
    for key in keys:
        values = [r[key] for r in rows if isinstance(r.get(key),Real) and not isinstance(r[key],bool)]
        output[key] = dict(n=len(values), all_queries_measured=len(values)==len(rows),
                           mean=statistics.mean(values),median=statistics.median(values),max=max(values))
    costs = [r.get('api_cost_usd') for r in rows]
    known = [Decimal(str(v)) for v in costs if v is not None]
    output['api_cost_usd'] = dict(known_total=str(sum(known,Decimal(0))),
        all_queries_have_known_cost=len(known)==len(rows), unknown_query_ids=[
            q['query_id'] for q,v in zip(query_rows,costs) if v is None])
    output['fallback_query_ids'] = [q['query_id'] for q,r in zip(query_rows,rows) if r.get('fallback') is True]
    output['retried_query_ids'] = [q['query_id'] for q,r in zip(query_rows,rows) if r.get('retried') is True]
    return output


def markdown(result):
    lines=['# Publication deduplication pilot','',
        f"Compared {result['query_count']} explicitly selected queries: {', '.join(result['query_ids'])}.",'',
        'Primary quality compares unique publications in both methods. The reference is a stable-collapse '
        'control produced from its complete saved ranking, rather than the original duplicate-filled display. '
        'Original-display duplicate slots are reported separately. No paper receives repeated relevance credit.','',
        'Known alias-label disagreements become unknown; they are not resolved by selecting the largest grade. '
        'Newly returned unjudged publications remain unknown. Both methods use the same expanded pool, so these '
        'bounds must not be compared directly with earlier reports that used a different pool or paper-ID unit.','',
        '| Stage | Reference nDCG@10 | Unique route nDCG@10 | Reference MRR@10 | Unique route MRR@10 | Original duplicate slots / new |',
        '|---|---:|---:|---:|---:|---:|']
    for name,row in result['stages'].items():
        a,b=row['reference'],row['deduplicated']
        lines.append(f"| {name} | {a['ndcg_min']:.4f}–{a['ndcg_max']:.4f} | {b['ndcg_min']:.4f}–{b['ndcg_max']:.4f} | "
            f"{a['mrr_min']:.4f}–{a['mrr_max']:.4f} | {b['mrr_min']:.4f}–{b['mrr_max']:.4f} | "
            f"{row['reference_duplicate_slots_in_raw_top10']} / {row['deduplicated_duplicate_slots_in_raw_top10']} |")
    lines += ['', 'These are missing-label completion bounds, not confidence intervals. This is an exploratory '
        'follow-up using the existing AI judgments, with no new human validation or independent blind-test claim. '
        'No corpus-wide Recall@100 is claimed for this incomplete AI judgment pool.','',
        '## Timing and cost','', 'Measurement inputs are preserved verbatim in evaluation.json. Timing summaries '
        'record coverage; historical and newly measured timings should be interpreted according to their recorded source.','']
    for variant in VARIANTS:
        m=result['measurements'][variant]
        t=m.get('request_latency_seconds')
        if t:lines.append(f"- {variant}: mean total {t['mean']:.3f}s; median {t['median']:.3f}s; n={t['n']}.")
        c=m['api_cost_usd']
        lines.append(f"- {variant} recorded API cost: ${c['known_total']}; complete known-cost coverage={c['all_queries_have_known_cost']}.")
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(OUT.resolve()):raise ValueError('Outputs must stay under results/publication_dedup_v1')
    data=read(args.input)
    labels_path=Path(data.get('label_source',ROOT/'results/top10_fulltext_followup_v1/ai_relevance_judgments_v3.json'))
    groups_path=Path(data.get('groups',OUT/'grouping/groups.json'))
    from publication_identity import PublicationGroups
    groups=PublicationGroups.load(groups_path)
    input_paths=(args.input,labels_path,groups_path,METRICS)
    before={str(p.resolve()):sha(p) for p in input_paths}
    result=evaluate_queries(data['queries'],read(labels_path),groups.group_for)
    result['measurements']={v:measurement_summary(data['queries'],v) for v in VARIANTS}
    result['measurement_inputs']=[{k:r.get(k) for k in ('query_id','reference_measurements','deduplicated_measurements')} for r in data['queries']]
    result['group_map_revision']=groups.revision
    result['group_map_manifest']=groups.manifest
    result['input_sha256']=before
    result['evaluator_sha256']=sha(Path(__file__))
    if any(sha(p)!=before[str(p.resolve())] for p in input_paths):raise ValueError('Evaluation input changed')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    output.with_suffix('.md').write_text(markdown(result))
    print(json.dumps(dict(status='passed',query_count=result['query_count'],output=str(output),
        conflicts=sum(len(q['conflicting_alias_labels'])for q in result['queries']),
        new_route_top10_duplicate_slots={s:r['deduplicated_duplicate_slots_in_raw_top10']for s,r in result['stages'].items()})))


if __name__=='__main__':main()
