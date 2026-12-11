"""Offline five-pair evidence amendment; all previous search results stay fixed."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
OLD = HERE.parent / 'fulltext_judging_v1'
EVAL = HERE.parent / 'new_questions_stage_eval_v1'
spec = importlib.util.spec_from_file_location('preserved_fulltext_helpers', OLD/'recompute_ranges.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.HERE = HERE  # Existing validators now permit sources only inside this run.

EXPECTED = {('DRAFT-22', '02890iye'), ('DRAFT-22', '1ldgkkkb'),
            ('DRAFT-22', 'rxr07ivt'), ('DRAFT-25', '72fu0keb'), ('DRAFT-25', 'p0f5lrpb')}
STAGE_NAMES = {'bm25':'BM25', 'minilm':'BM25 + MiniLM', 'haiku':'BM25 + MiniLM + Haiku'}


def check_protected(manifest):
    h.require(isinstance(manifest, dict) and len(manifest)==2702, 'Expected the frozen 2,702-file manifest')
    for name, expected in manifest.items():
        path = (BASE/name).resolve()
        h.require(path.is_relative_to(BASE.resolve()) and path.is_file(), 'Missing/invalid protected file: '+name)
        h.require(h.sha(path)==expected, 'Protected file changed: '+name)


def merge_targeted(baseline, patch, bindings):
    indexed = {(r['query_id'],r['paper_id']):r for r in baseline}
    h.require(len(indexed)==len(baseline)==2479, 'Baseline must contain exactly 2,479 unique pairs')
    h.require(all(key in indexed and indexed[key]['grade'] is None for key in EXPECTED), 'Target baseline grade changed')
    selected = [r for r in baseline if (r['query_id'],r['paper_id']) in EXPECTED]
    updated, sources, counts = h.merge_patch(selected, patch, expected_eligible=5, bindings=bindings)
    replacements = {(r['query_id'],r['paper_id']):r for r in updated}
    h.require(set(replacements)==EXPECTED, 'Target pair set changed')
    for value in sources.values():
        source = value['document']
        h.require(source.get('completeness',{}).get('substantive_body') is True,
                  'A new grade requires a substantive verified full-text body')
        h.require(not source.get('version_risks'), 'A source has known version risks')
    merged = [copy.deepcopy(replacements.get((r['query_id'],r['paper_id']),r)) for r in baseline]
    unchanged = [r for r in baseline if (r['query_id'],r['paper_id']) not in EXPECTED]
    h.require([r for r in merged if (r['query_id'],r['paper_id']) not in EXPECTED]==unchanged,
              'A non-target judgment dictionary changed')
    known = [r for r in baseline if r['grade'] is not None]
    h.require(len(known)==2101, 'Expected 2,101 preserved non-null baseline judgments')
    counts.update(baseline_pairs=len(baseline), eligible_pairs=5, baseline_non_null_preserved=len(known),
        all_non_target_dictionaries_preserved=len(unchanged),
        preserved_non_null_dictionaries_sha256=h.object_sha(known),
        targeted_remaining_unknown=sum(r['grade'] is None for r in updated),
        baseline_unknown=sum(r['grade'] is None for r in baseline),
        remaining_unknown=sum(r['grade'] is None for r in merged),
        distinct_papers_with_unknown_before=len({r['paper_id']for r in baseline if r['grade'] is None}),
        distinct_papers_with_unknown_after=len({r['paper_id']for r in merged if r['grade'] is None}))
    return merged, sources, counts


def report_text(result, patch):
    counts = result['judgment_extension']
    latency = result['latency']['checkpoint_corrected']
    lines = ['# Targeted full-text follow-up of the five unknown top-10 results', '',
        f"Resolved **{counts['resolved']} of the five** targeted question–paper pairs; "
        f"**{counts['remaining_unknown']} of 2,479 total pairs remain unknown** "
        f"across {counts['distinct_papers_with_unknown_after']} distinct corpus paper IDs.", '',
        'All 2,101 previously non-null judgments and all other non-target judgment dictionaries are preserved exactly. '
        'Duplicate corpus IDs remain separate. The five records represent three publications. '
        'The guides and all saved rankings remain frozen; this is an AI-only evidence amendment with no human validation.', '',
        '## Average results over all 50 questions', '',
        '| Stage | Previous nDCG@10 bounds | Updated bounds | MRR@10 bounds | Saved mean latency |',
        '|---|---:|---:|---:|---:|']
    for stage in h.STAGES:
        old, new = result['primary_before']['stages'][stage], result['primary']['stages'][stage]
        lines.append(f"| {STAGE_NAMES[stage]} | {old['ndcg_min']:.4f}–{old['ndcg_max']:.4f} | "
                     f"{new['ndcg_min']:.4f}–{new['ndcg_max']:.4f} | {new['mrr_min']:.4f}–{new['mrr_max']:.4f} | "
                     f"{latency[stage]['mean']:.3f} s |")
    lines += ['', 'The ranges are exact missing-label completion bounds conditional on the pooled judgments, '
        '**not confidence intervals**. Unknowns outside the top 10 can still change the ideal ranking and nDCG denominator. '
        'These bounds do not account for AI-label errors or papers outside the judged pool.', '',
        'Latency and cost are copied unchanged from the original evaluation. No search, model inference, paid API call, '
        'prompt change, application edit or secondary subset reselection occurred during recomputation.', '',
        '## Targeted decisions', '', '| Question | Corpus paper ID | New grade | Reason |', '|---|---|---:|---|']
    for row in patch:
        reason = row['rationale'].replace('|','\\|').replace('\n',' ')
        lines.append(f"| {row['query_id']} | {row['paper_id']} | {'Unknown' if row['grade'] is None else row['grade']} | {reason} |")
    lines += ['', 'Every new non-null grade has an exact source excerpt of at most 25 words and a unique located block. '
        'Identity/version-verified corpus/source bindings, immutable retrieval-record hashes and source bytes were checked. '
        'All 2,702 protected old files were checked unchanged before and after recomputation.', '',
        'Artifacts: ai_relevance_judgments_v3.json/csv, ai_qrels_v3.tsv (graded pairs only), ungraded_v3.csv, '
        'comparison_v3.json, per_query_metrics_v3.json/csv, evidence_sources.json, targeted_patch.json and verification.json.', '']
    return '\n'.join(lines)


def self_check():
    inherited = h.self_check()
    fixture = [dict(query_id='KNOWN',paper_id=f'k{i}',grade=i%3,assessor_type='AI',human_validated=False)
               for i in range(2101)]
    fixture += [dict(query_id='UNKNOWN',paper_id=f'u{i}',grade=None,assessor_type='AI',human_validated=False)
                for i in range(373)]
    fixture += [dict(query_id=q,paper_id=p,grade=None,assessor_type='AI',human_validated=False) for q,p in sorted(EXPECTED)]
    patch = [dict(query_id=q,paper_id=p,grade=None,status='needs_review',evidence_excerpt='',rationale='Unavailable fixture.',
                  uncertainty='Unresolved.',evidence_scope='unavailable')for q,p in sorted(EXPECTED)]
    merged,_,counts = merge_targeted(fixture,patch,{})
    h.require(counts['resolved']==0 and counts['remaining_unknown']==378, 'Five-pair unresolved count fixture failed')
    h.require(merged[:2474]==fixture[:2474], 'Targeted merge changed non-target fixture dictionaries')
    invalid = copy.deepcopy(patch)
    invalid[0] = copy.deepcopy(invalid[1])
    try:
        merge_targeted(fixture,invalid,{})
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate target accepted')
    invalid = copy.deepcopy(patch)
    invalid[0].update(query_id='UNKNOWN',paper_id='u0')
    try:
        merge_targeted(fixture,invalid,{})
    except ValueError:
        pass
    else:
        raise AssertionError('Non-target unknown pair accepted')
    invalid = copy.deepcopy(patch)
    invalid[0].update(grade=2,status='graded')
    try:
        merge_targeted(fixture,invalid,{})
    except ValueError:
        pass
    else:
        raise AssertionError('A new grade without verified source binding was accepted')
    return dict(status='passed',checks=inherited['checks']+['five-pair merge scope/counts',
        'all 2,474 non-target dictionaries preserved','duplicate target rejection',
        'non-target unknown rejection','unbound grade rejection'],files_written=0,API_calls=0)


def main():
    protocol_path, patch_path = HERE/'protocol.json', HERE/'targeted_patch.json'
    bindings_path, manifest_path = HERE/'evidence_sources.json', HERE/'protected_before.json'
    protocol, manifest = h.read(protocol_path), h.read(manifest_path)
    check_protected(manifest)
    h.require({(r['query_id'],r['paper_id'])for r in protocol['eligible_pairs']}==EXPECTED
              and len(protocol['eligible_pairs'])==5, 'Prospective target inventory changed')
    h.require(protocol['paid_API_calls']==0 and protocol['search_settings_changed'] is False
              and protocol['human_validated'] is False, 'Frozen follow-up policy changed')
    baseline_path, comparison_path = BASE/protocol['baseline_labels'], BASE/protocol['baseline_comparison']
    h.require(baseline_path.resolve()==(OLD/'ai_relevance_judgments_v2.json').resolve(), 'Wrong baseline label version')
    h.require(comparison_path.resolve()==(OLD/'comparison_v2.json').resolve(), 'Wrong baseline comparison')
    h.require(h.sha(baseline_path)==protocol['baseline_labels_sha256'], 'Baseline label hash changed')
    baseline, patch, saved_comparison = h.read(baseline_path), h.read(patch_path), h.read(comparison_path)
    bindings, binding_hashes = h.load_bindings(bindings_path, {p for q,p in EXPECTED})
    merged, source_cache, counts = merge_targeted(baseline, patch, bindings)
    initial = {str(path.relative_to(BASE)):h.sha(path) for path in
               (protocol_path, patch_path, bindings_path, manifest_path, baseline_path, comparison_path,
                BASE/protocol['guides'], EVAL/'protocol.json', EVAL/'rankings.tsv', EVAL/'unknown_metrics.py')}
    query_ids = [f'DRAFT-{n:02}' for n in range(1,51)]
    h.require(saved_comparison['query_ids']==query_ids, 'Exactly the frozen 50 query IDs are required')
    old_labels, new_labels = h.labels_by_query(baseline,query_ids), h.labels_by_query(merged,query_ids)
    frozen_questions = {r['query_id']:r['text'] for r in h.read(EVAL/'protocol.json')['questions']}
    per_query, ranking_hashes, nesting_checks = [], {}, 0
    for qid in query_ids:
        ranking_path = EVAL/'queries'/f'{qid}.json'
        ranking_hashes[str(ranking_path.relative_to(BASE))] = h.sha(ranking_path)
        saved = h.read(ranking_path)
        h.require(saved['query_id']==qid and saved['query']==frozen_questions[qid], 'Frozen question text changed')
        rankings = saved['rankings']
        h.require(set(rankings)==set(h.STAGES), 'Stage inventory changed')
        h.require(all(len(rankings[s])==len(set(rankings[s]))==100 for s in h.STAGES), 'Invalid saved top 100')
        h.require(set(rankings['bm25'])==set(rankings['minilm'])==set(rankings['haiku']), 'Candidate membership changed')
        h.require(set(rankings['haiku'][:20])==set(rankings['minilm'][:20]) and
                  rankings['haiku'][20:]==rankings['minilm'][20:], 'Haiku candidate/tail membership changed')
        row = dict(query_id=qid,query=frozen_questions[qid],stages={},paired_deltas={})
        for stage in h.STAGES:
            before, after = h.metric_bounds(old_labels[qid],rankings[stage]), h.metric_bounds(new_labels[qid],rankings[stage])
            h.nested(before,after,f'{qid}/{stage}')
            nesting_checks += 2
            row['stages'][stage] = dict(before=before,after=after)
        for a,b in h.PAIRS:
            name = f'{b}_minus_{a}'
            before = h.paired_delta_bounds(old_labels[qid],rankings[a],rankings[b])
            after = h.paired_delta_bounds(new_labels[qid],rankings[a],rankings[b])
            h.nested(before,after,f'{qid}/{name}')
            nesting_checks += 2
            row['paired_deltas'][name] = dict(before=before,after=after)
        per_query.append(row)
    before, after = h.summarize(per_query,'before'), h.summarize(per_query,'after')
    h.compare_saved(before,saved_comparison['primary'])
    for group in ('stages','paired_deltas'):
        for name in before[group]:
            h.nested(before[group][name],after[group][name],f'macro/{group}/{name}')
            nesting_checks += 2
    result = dict(title='Targeted null-only full-text follow-up of five top-10 records',query_ids=query_ids,
        judgment_extension=counts,primary_before=before,primary=after,
        latency=copy.deepcopy(saved_comparison['latency']),cost=copy.deepcopy(saved_comparison['cost']),
        latency_and_cost_reused_unchanged=True,assessor_type='AI',human_validated=False,
        inference_rerun=False,application_changes=False,secondary_subset_reselected=False,
        new_secondary_point_scores_claimed=False,corpus_recall_claimed=False,
        baseline_comparison_sha256=initial[str(comparison_path.relative_to(BASE))])
    source_hashes = {str(path.relative_to(BASE)):v['sha256'] for path,v in source_cache.items()}
    input_hashes = {**initial,**binding_hashes,**source_hashes,**ranking_hashes}
    check_protected(manifest)
    for path,digest in input_hashes.items():
        h.require(h.sha(BASE/path)==digest,'Input/source changed during recomputation: '+path)
    fields = list(dict.fromkeys(k for row in merged for k in row))
    h.write_json(HERE/'ai_relevance_judgments_v3.json',merged)
    h.write_csv(HERE/'ai_relevance_judgments_v3.csv',merged,fields)
    h.write_csv(HERE/'ungraded_v3.csv',[r for r in merged if r['grade'] is None],fields)
    with (HERE/'ai_qrels_v3.tsv').open('w',newline='') as stream:
        csv.writer(stream,delimiter='\t',lineterminator='\n').writerows(
            (r['query_id'],0,r['paper_id'],r['grade']) for r in merged if r['grade'] is not None)
    h.write_json(HERE/'comparison_v3.json',result)
    h.write_json(HERE/'per_query_metrics_v3.json',dict(query_count=50,interval_type=after['interval_type'],queries=per_query))
    flat=[]
    for row in per_query:
        for group,kind in (('stages','stage'),('paired_deltas','paired_delta')):
            for name,versions in row[group].items():
                flat.append(dict(query_id=row['query_id'],kind=kind,name=name,
                    **{f'{version}_{key}':values[key] for version,values in versions.items() for key in h.BOUND_KEYS},
                    before_unknown_at10=versions['before'].get('unknown_at10',''),
                    after_unknown_at10=versions['after'].get('unknown_at10','')))
    h.write_csv(HERE/'per_query_metrics_v3.csv',flat,list(flat[0]))
    (HERE/'REPORT.md').write_text(report_text(result,patch))
    h.require(h.read(HERE/'ai_relevance_judgments_v3.json')==merged,'Written judgment version differs')
    check_protected(manifest)
    for path,digest in input_hashes.items():
        h.require(h.sha(BASE/path)==digest,'Input/source changed before final verification: '+path)
    outputs=('ai_relevance_judgments_v3.json','ai_relevance_judgments_v3.csv','ungraded_v3.csv','ai_qrels_v3.tsv',
             'comparison_v3.json','per_query_metrics_v3.json','per_query_metrics_v3.csv','REPORT.md')
    verification=dict(status='passed',**counts,protected_old_files_unchanged=len(manifest),
        exact_target_pair_set=True,all_non_target_dictionaries_preserved_exactly=True,all_original_non_null_dictionaries_preserved=True,
        all_intervals_nested=True,individual_and_paired_interval_nesting_checks=nesting_checks,
        quotes_exact_in_unique_located_blocks=True,maximum_quote_words=25,sources_inside_new_run=True,
        source_identity_version_verification='Parent-verified immutable paper/source bindings checked, not inferred from article text by this script',
        no_pairs_added_or_removed=True,latency_and_cost_reused_unchanged=True,
        API_calls=0,credential_access=False,inference_rerun=False,application_changes=False,human_validated=False,
        input_sha256=input_hashes,recompute_script_sha256=h.sha(Path(__file__)),
        output_sha256={name:h.sha(HERE/name)for name in outputs})
    h.write_json(HERE/'verification.json',verification)
    print(json.dumps(dict(status='passed',resolved=counts['resolved'],remaining_unknown=counts['remaining_unknown'],
                         all_intervals_nested=True,report=str(HERE/'REPORT.md')),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true',help='Run only pure in-memory fixtures')
    args=parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check(),indent=2))
    else:
        main()
