"""Offline evaluation of all ten frozen prompt-pilot trials; no inference."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fixed_context_pilot', HERE / 'pilot.py')
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
ROOT, BASE = pilot.ROOT, pilot.BASE
read, sha, write = pilot.read, pilot.sha, pilot.write
from llm_consensus import validate
from haiku_pilot_support import as_permutation_response, usage_cost

spec = importlib.util.spec_from_file_location('preserved_unknown_metrics', ROOT / 'results/new_questions_stage_eval_v1/unknown_metrics.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
spec = importlib.util.spec_from_file_location('preserved_publication_analysis', HERE.parent / 'official50_publication_v1/evaluate.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)
KEYS = ('ndcg_min', 'ndcg_max', 'mrr_min', 'mrr_max')


def mean_bounds(rows):
    return {key: statistics.mean(row[key] for row in rows) for key in KEYS}


def stats(values):
    values = sorted(values)
    pos = (len(values) - 1) * .95
    lo, hi = math.floor(pos), math.ceil(pos)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                p95=values[lo] + (values[hi] - values[lo]) * (pos - lo), maximum=max(values),
                p95_method='linear empirical quantile')


def formatted(bound, metric='ndcg'):
    a, b = bound[metric + '_min'], bound[metric + '_max']
    return f'{a:.4f}' if abs(a - b) < 1e-12 else f'{a:.4f}–{b:.4f}'


def main():
    protected = pilot.protect()
    protocol = read(HERE / 'protocol.json')
    pilot.verify_sources(protocol)
    data = pilot.cases()
    entries = read(HERE / 'attempts.json')
    pilot.audit_resume(entries)
    status = read(HERE / 'status.json')
    assert status['status'] == 'passed' and status['completed_trials'] == 10
    expected = {f'{q}_{m}.json' for q, m in pilot.plan()}
    assert {p.name for p in (HERE / 'queries').glob('*.json')} == expected
    group_data = read(HERE.parent / 'grouping_v2/groups.json')
    alias = {doc: g for g, values in group_data['groups'].items() for doc in values['aliases']}
    def group(doc):
        return alias.get(doc, 'id:' + doc)
    labels = {r['query_id']: r['labels'] for r in read(HERE.parent / 'official50_publication_v1/final/publication_judgments.json')}
    sources = dict(protocol['source_sha256'])
    for path in (HERE / 'protocol.json', HERE / 'attempts.json', Path(__file__),
                 ROOT / 'results/new_questions_stage_eval_v1/unknown_metrics.py',
                 HERE.parent / 'official50_publication_v1/evaluate.py'):
        sources[str(path.relative_to(BASE))] = sha(path)
    records, results = {}, []
    for qid in pilot.IDS:
        for mode in pilot.PROMPTS:
            path = HERE / f'queries/{qid}_{mode}.json'
            record = read(path)
            assert record['query_id'] == qid and record['mode'] == mode and record['query'] == data[qid]['query']
            assert record['actual_prompt_sha256'] == pilot.digest(pilot.PROMPTS[mode])
            original = [p['document_id'] for p in data[qid]['papers']]
            assert record['minilm_ids'] == original
            ids = record['ranking_ids']
            assert len(ids) == len(set(ids)) == len({group(d) for d in ids}) == 100
            assert set(ids) == set(original) and ids[20:] == original[20:]
            trial_entries = [r for r in entries if r['query_id'] == qid and r['mode'] == mode]
            assert len(trial_entries) == record['paid_generations'] == record['native_trace']['api_calls']
            expected_ids, valid_seen, cost = original, False, Decimal(0)
            for entry in trial_entries:
                payload_path = HERE / f"payloads/{entry['token']}.json"
                response_path = HERE / f"responses/{entry['token']}.json"
                body, response = read(payload_path), read(response_path)
                assert sha(payload_path) == entry['payload_sha256']
                assert sha(response_path) == entry['response_sha256']
                assert body['system'] == pilot.PROMPTS[mode] and response['model'] == pilot.MODEL
                old = data[qid]['expected_body']
                assert {k: v for k, v in body.items() if k not in ('system', 'messages')} == {
                    k: v for k, v in old.items() if k not in ('system', 'messages')}
                assert body['messages'][0] == old['messages'][0]
                assert not valid_seen
                user = json.loads(body['messages'][0]['content'])
                opaque = dict(zip([p['id'] for p in user['papers']], original[:20]))
                try:
                    order = validate(as_permutation_response(response), opaque)
                except ValueError:
                    pass
                else:
                    expected_ids = [opaque[d] for d in order] + original[20:]
                    valid_seen = True
                amount = usage_cost(response['usage'])
                assert amount == Decimal(entry['verified_cost_USD'])
                cost += amount
                for p in (payload_path, response_path):
                    sources[str(p.relative_to(BASE))] = sha(p)
            assert record['ranking_ids'] == expected_ids
            assert record['native_trace']['fallback'] == (not valid_seen)
            assert record['native_trace']['retried'] == (len(trial_entries) == 2)
            assert Decimal(record['native_trace']['estimated_cost_usd']) == cost
            assert record['measured_haiku_seconds'] >= 0
            assert math.isclose(record['estimated_complete_search_seconds'],
                                record['saved_local_seconds'] + record['measured_haiku_seconds'], abs_tol=1e-12)
            records[qid, mode] = record
            sources[str(path.relative_to(BASE))] = sha(path)
        historic = data[qid]['historical']['rankings']['haiku']
        rankings = dict(historical=historic,
                        baseline=records[qid, 'baseline']['ranking_ids'],
                        context=records[qid, 'context']['ranking_ids'])
        quality = {name: metrics.metric_bounds(labels[qid], [group(d) for d in ids]) for name, ids in rankings.items()}
        paired = metrics.paired_delta_bounds(labels[qid], [group(d) for d in rankings['baseline']],
                                              [group(d) for d in rankings['context']])
        control_drift = metrics.paired_delta_bounds(labels[qid], [group(d) for d in historic],
                                                    [group(d) for d in rankings['baseline']])
        recalls = {name: publication.recall_bounds(labels[qid], [group(d) for d in ids]) for name, ids in rankings.items()}
        assert len({(r['recall_min'], r['recall_max']) for r in recalls.values()}) == 1
        lookup = {p['document_id']: p for p in data[qid]['papers']}
        probe_ids = {'21': ['cysj93kv', '464cqc16'], '50': ['q77da2y3', 'f5s0ntps'],
                     '11': ['v9zrivd3', '0j3qaxg0', 'j1b1hk8t'],
                     '31': ['gc3iq0wp', 'l11puhp4', 'wtqwghon'],
                     '1': ['zdv0ilti', '1c47w4q5', '8arwlhf0']}[qid]
        examples = [dict(document_id=d, title=lookup[d]['title'], publication_grade=labels[qid][group(d)],
                         minilm_rank=data[qid]['historical']['rankings']['minilm'].index(d) + 1,
                         ranks={name: ids.index(d) + 1 for name, ids in rankings.items()}) for d in probe_ids]
        results.append(dict(query_id=qid, query=data[qid]['query'], quality=quality,
                            context_minus_fresh_baseline=paired, fresh_baseline_minus_historical=control_drift,
                            publication_recall_unchanged=True, publication_recall_bounds=recalls['context'],
                            examples=examples, rankings=rankings))
    aggregate = {name: mean_bounds([r['quality'][name] for r in results]) for name in ('historical', 'baseline', 'context')}
    delta = mean_bounds([r['context_minus_fresh_baseline'] for r in results])
    measurements = {}
    for mode in pilot.PROMPTS:
        rs = [records[q, mode] for q in pilot.IDS]
        costs = [Decimal(r['native_trace']['estimated_cost_usd']) for r in rs]
        measurements[mode] = dict(fresh_haiku_stage_seconds=stats([r['measured_haiku_seconds'] for r in rs]),
            estimated_complete_search_seconds=stats([r['estimated_complete_search_seconds'] for r in rs]),
            estimated_cost_USD=str(sum(costs, Decimal(0))), generations=sum(r['paid_generations'] for r in rs),
            retries=sum(r['native_trace']['retried'] for r in rs), fallbacks=sum(r['native_trace']['fallback'] for r in rs),
            per_query=[dict(query_id=r['query_id'], haiku_seconds=r['measured_haiku_seconds'],
                            native_token_count_seconds=r['native_trace']['token_count_seconds'],
                            native_generation_seconds=r['native_trace']['generation_seconds'],
                            estimated_complete_seconds=r['estimated_complete_search_seconds'],
                            estimated_cost_USD=r['native_trace']['estimated_cost_usd']) for r in rs])
    total = sum((Decimal(m['estimated_cost_USD']) for m in measurements.values()), Decimal(0))
    assert total == Decimal(status['known_cost_USD'])
    assert len(entries) <= 20 and len(entries) * pilot.RESERVE <= pilot.CAP
    classes = Counter()
    for result in results:
        d = result['context_minus_fresh_baseline']
        classes['context_win' if d['ndcg_min'] > 1e-12 else 'baseline_win' if d['ndcg_max'] < -1e-12
                else 'tie' if max(abs(d['ndcg_min']), abs(d['ndcg_max'])) <= 1e-12 else 'unresolved'] += 1
    bundle = dict(status='passed', query_count=5, aggregate=aggregate,
        context_minus_fresh_baseline=delta, ndcg_query_classifications=dict(classes), measurements=measurements,
        total_estimated_cost_USD=str(total), total_paid_generations=len(entries), queries=results,
        publication_recall_unchanged=True, input_sha256=sources,
        uncertainty='Exact unresolved-grade completion bounds in one unchanged shared pool, not confidence intervals.',
        search_default_or_settings_changed=False, pilot_is_development_not_independent_test=True,
        fresh_full_pipeline_latency_measured=False)
    lines = ['# Haiku context/scope pilot: five reviewed queries', '',
        'Only the system prompt changes. Saved MiniLM100 candidates, top20 input order/text, original query, opaque IDs, model/API parameters, validation, one retry and full-MiniLM fallback remain unchanged. A fresh production-prompt control is paired with the context variant; earlier saved rankings remain historical context. No BM25 or MiniLM scoring was repeated.', '',
        '| Fresh arm | nDCG@10 | MRR@10 | Haiku mean | Haiku median | Haiku P95 | Estimated complete mean | API cost,5 queries |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode in pilot.PROMPTS:
        m = measurements[mode]
        t = m['fresh_haiku_stage_seconds']
        lines.append(f"| {mode} | {formatted(aggregate[mode])} | {formatted(aggregate[mode], 'mrr')} | {t['mean']:.3f}s | {t['median']:.3f}s | {t['p95']:.3f}s | {m['estimated_complete_search_seconds']['mean']:.3f}s | ${m['estimated_cost_USD']} |")
    lines += ['', f"Shared-label context-minus-control nDCG bounds: {delta['ndcg_min']:+.4f} to {delta['ndcg_max']:+.4f}; MRR bounds: {delta['mrr_min']:+.4f} to {delta['mrr_max']:+.4f}.",
        f"Query classifications: {dict(classes)}. Total usage-priced cost ${total}; {len(entries)} paid generations. Native request/session caps and the pilot's unreleased reservation cap remain enforced.", '',
        'Conflict and wholly unjudged publication grades remain unknown0/1/2. Each publication earns credit once, and both arms use identical labels/IDCG pools. Score ranges are missing-grade completion bounds, not statistical confidence intervals. Recall@100 is unchanged because all100 candidate IDs/publications are identical.', '',
        'The measured latency is the fresh Haiku stage, including free counting, validation, retry and fallback. Model-access preparation and separately measured checkpoint I/O are excluded. Complete-search times are estimates adding the same saved BM25/MiniLM local time; they are not fresh end-to-end measurements. Report both mean and median because five requests are sensitive to single network outliers.', '',
        f"Historical saved default nDCG@10: {formatted(aggregate['historical'])}. The fresh control can differ despite identical requests; this pilot has one generation per arm/query and does not isolate generative/service variability.", '',
        '## Per-query outcomes', '', '| ID | Question | Historical nDCG | Fresh control | Context | Shared-label nDCG difference |', '|---|---|---:|---:|---:|---:|']
    for r in results:
        d = r['context_minus_fresh_baseline']
        lines.append(f"| {r['query_id']} | {r['query']} | {formatted(r['quality']['historical'])} | {formatted(r['quality']['baseline'])} | {formatted(r['quality']['context'])} | {d['ndcg_min']:+.4f} to {d['ndcg_max']:+.4f} |")
    slower = [q for q in pilot.IDS if records[q, 'context']['measured_haiku_seconds'] > records[q, 'baseline']['measured_haiku_seconds']]
    lines += ['', '## Interpretation of this pilot', '',
        'The strongest gain is the underspecified mortality question: COVID-19 dataset context changes its top10 from nDCG0.4194 to1.0000. The previously high-ranked historical childhood-mortality paper moves from4 to19; the COVID death-rate study moves from12 to6. Both grades are unchanged.', '',
        'The mRNA-vaccine, triage and origin questions also have positive shared-label nDCG differences in this run. For flu comparison, the difference remains unresolved. The related flu-incidence trend paper (supplied grade0) becomes rank1 under context, while the direct comparative review (grade2) moves to rank2. Its reciprocal rank falls from1 to1/2, accounting for the five-query MRR decrease from1.0 to0.9.', '',
        f"The context arm is slower on {len(slower)}/5 individual queries. Its median stage latency is higher even though its mean is lower. The baseline mortality call takes {records['21', 'baseline']['measured_haiku_seconds']:.3f}s, including {records['21', 'baseline']['native_trace']['generation_seconds']:.3f}s in the raw generation stage; the remaining control calls are approximately1.4–1.6s. This sample does not establish a speed improvement.", '',
        'These observations support further controlled testing, not automatic promotion. The first-result regression and the selected development-query scope remain material limitations. The default prompt stays unchanged.', '']
    for r in results:
        lines += ['', f"## Query {r['query_id']}: saved rank probes", '', '| Paper / supplied publication grade | MiniLM | Historical Haiku | Fresh control | Context |', '|---|---:|---:|---:|---:|']
        for p in r['examples']:
            lines.append(f"| {p['title']} ({p['document_id']}), grade {p['publication_grade']} | {p['minilm_rank']} | {p['ranks']['historical']} | {p['ranks']['baseline']} | {p['ranks']['context']} |")
    lines += ['', 'The context addition is generic: dataset disease context for underspecified questions, explicit requested subtype/method/population/outcome, actual comparison, and requested procedure/purpose. It contains no query examples, benchmark IDs, supplied narratives or judgment labels.', '',
        'These are five previously selected weak development queries. Results are a pilot, not independent generalization evidence. A prompt-only change cannot recover a paper missing from BM25 candidates or excluded from MiniLM top20. The current Streamlit default and prompt were not promoted or changed.', '']
    assert pilot.protect() == protected
    pilot.verify_sources(protocol)
    assert all(sha(BASE / name) == value for name, value in sources.items())
    output = HERE / 'final'
    write(output / 'comparison.json', bundle)
    (output / 'REPORT.md').write_text('\n'.join(lines))
    write(output / 'verification.json', dict(status='passed', complete_trials=10,
        identical_initial_user_messages_and_non_system_parameters=True,
        response_permutations_and_preserved_tail_verified=True, usage_and_reservations_verified=True,
        each_publication_counted_once=True, conflicting_grades_unresolved=True,
        source_files_unchanged=protected, production_default_and_settings_unchanged=True,
        new_inference_calls_by_evaluator=0, input_sha256=sources,
        output_sha256={p.name: sha(p) for p in output.iterdir() if p.name in ('comparison.json', 'REPORT.md')}))
    print(json.dumps(dict(status='passed', aggregate=aggregate, paired=delta,
                          measurements=measurements, total_cost_USD=str(total)), indent=2))


if __name__ == '__main__':
    main()
