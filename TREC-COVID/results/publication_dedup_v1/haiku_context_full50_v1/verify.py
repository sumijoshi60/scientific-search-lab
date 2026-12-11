"""Independent raw-qrel/response arithmetic; no inference or metric imports."""
from collections import defaultdict, Counter
from decimal import Decimal
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
read = lambda path: json.loads(path.read_text())
checks = 0


def check(condition):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(f'Independent check {checks} failed')


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def close(a, b):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-12))


def direct_bounds(labels, ranking):
    check(len(ranking) == len(set(ranking)) == 100)
    check(sum(g == 2 for g in labels.values()) >= 10)
    weights = [1 / math.log2(i + 2) for i in range(10)]
    ideal = 2 * math.fsum(weights)
    top = ranking[:10]
    known = math.fsum(labels[d] * w for d, w in zip(top, weights) if labels[d] is not None)
    unknown = math.fsum(w for d, w in zip(top, weights) if labels[d] is None)
    rr = lambda possible: next((1 / i for i, d in enumerate(top, 1)
        if (labels[d] is None and possible) or (labels[d] is not None and labels[d] > 0)), 0.)
    return dict(ndcg_min=known / ideal, ndcg_max=(known + 2 * unknown) / ideal,
                mrr_min=rr(False), mrr_max=rr(True))


def direct_pair(labels, a, b):
    check(sum(g == 2 for g in labels.values()) >= 10)
    coefficients = defaultdict(float)
    for sign, ranking in ((-1, a), (1, b)):
        for i, d in enumerate(ranking[:10]):
            coefficients[d] += sign / math.log2(i + 2)
    ideal = 2 * math.fsum(1 / math.log2(i + 2) for i in range(10))
    fixed = math.fsum(g * coefficients[d] for d, g in labels.items() if g is not None)
    low = fixed + math.fsum(2 * min(0, coefficients[d]) for d, g in labels.items() if g is None)
    high = fixed + math.fsum(2 * max(0, coefficients[d]) for d, g in labels.items() if g is None)
    unknown = list(dict.fromkeys(d for d in a[:10] + b[:10] if labels[d] is None))
    rr_deltas = []
    for values in itertools.product((False, True), repeat=len(unknown)):
        relevant = dict(zip(unknown, values))
        rr = lambda ranking: next((1 / i for i, d in enumerate(ranking[:10], 1)
            if (labels[d] is None and relevant[d]) or (labels[d] is not None and labels[d] > 0)), 0.)
        rr_deltas.append(rr(b) - rr(a))
    return dict(ndcg_min=low / ideal, ndcg_max=high / ideal,
                mrr_min=min(rr_deltas), mrr_max=max(rr_deltas))


def main():
    result = read(HERE / 'final/comparison.json')
    protocol = read(HERE / 'protocol.json')
    review = read(HERE / 'root_review.json')
    check(review['approved'] and review['protocol_sha256'] == sha(HERE / 'protocol.json'))
    check(result['query_count'] == 50 and len(result['queries']) == 50)
    check(protocol['prompt_sha256']['context'] == 'e1d0a81c9a083f37d0385b8384c26d53b64dc4b1cd8e8c36cedd84604c601039')
    group_data = read(HERE.parent / 'grouping_v2/groups.json')
    alias = {doc: g for g, row in group_data['groups'].items() for doc in row['aliases']}
    group = lambda doc: alias.get(doc, 'id:' + doc)
    pool = {r['query_id']: r['labels'] for r in read(HERE.parent / 'official50_publication_v1/final/publication_judgments.json')}
    supplied = defaultdict(lambda: defaultdict(set))
    skipped = []
    raw_count = 0
    with (ROOT / 'data/raw/qrels/test.tsv').open(newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            qid, doc, grade = row['query-id'], row['corpus-id'], int(row['score'])
            raw_count += 1
            if grade == -1:
                skipped.append((qid, doc))
            else:
                check(grade in (0, 1, 2))
                supplied[qid][group(doc)].add(grade)
    check(raw_count == 66336 and sorted(skipped) == [('38', '9hbib8b3'), ('50', 'svo94kuo')])
    conflicts, unjudged = 0, 0
    costs = defaultdict(lambda: Decimal(0))
    direct_rows = []
    generations = 0
    entries = read(HERE / 'attempts.json')
    for row in result['queries']:
        qid = row['query_id']; labels = pool[qid]
        for g, grades in supplied[qid].items():
            expected = next(iter(grades)) if len(grades) == 1 else None
            check(g in labels and labels[g] == expected)
            conflicts += len(grades) > 1
        for g in set(labels) - set(supplied[qid]):
            check(labels[g] is None)
            unjudged += 1
        direct = {}
        for mode, ids in row['rankings'].items():
            ranked = [group(doc) for doc in ids]
            direct[mode] = direct_bounds(labels, ranked)
            for key, value in direct[mode].items():
                close(value, row['quality'][mode][key])
        paired = direct_pair(labels, [group(d) for d in row['rankings']['baseline']],
                             [group(d) for d in row['rankings']['context']])
        drift = direct_pair(labels, [group(d) for d in row['rankings']['historical']],
                            [group(d) for d in row['rankings']['baseline']])
        for key in paired:
            close(paired[key], row['context_minus_fresh_baseline'][key])
            close(drift[key], row['fresh_baseline_minus_historical'][key])
        direct_rows.append((direct, paired))
        source = HERE.parent / f'official50_v1/payloads/{qid}_deduplicated_1.json'
        original_body = read(source)
        original = read(HERE.parent / f'official50_v1/payloads/{qid}_deduplicated_candidates.json')['minilm_order']
        for mode in ('baseline', 'context'):
            trial = read(HERE / f'queries/{qid}_{mode}.json')
            trial_entries = [e for e in entries if e['query_id'] == qid and e['mode'] == mode]
            check(1 <= len(trial_entries) <= 2)
            check(trial['minilm_ids'] == original and trial['ranking_ids'][20:] == original[20:])
            check(set(trial['ranking_ids'][:20]) == set(original[:20]))
            expected_ids, valid = original, False
            trial_cost = Decimal(0)
            for entry in trial_entries:
                payload = read(HERE / f"payloads/{entry['token']}.json")
                response = read(HERE / f"responses/{entry['token']}.json")
                check(entry['usage_verified'] and entry['batch'] == min((int(qid) - 1) // 20, 2))
                check(payload['system'] == protocol['prompts'][mode])
                check({k:v for k,v in payload.items() if k not in ('system','messages')} ==
                      {k:v for k,v in original_body.items() if k not in ('system','messages')})
                check(payload['messages'][0] == original_body['messages'][0])
                check(response['model'] == protocol['model'])
                check(review['reviewed_utc'] < entry['started_utc'])
                user = json.loads(payload['messages'][0]['content'])
                opaque = dict(zip([p['id'] for p in user['papers']], original[:20]))
                try:
                    text = ''.join(block.get('text','') for block in response['content'] if block.get('type') == 'text')
                    parsed = json.loads(text)
                    ordered = parsed['ranking']
                    okay = (response['stop_reason'] == 'end_turn' and set(parsed) == {'ranking'} and
                            type(ordered) is list and len(ordered) == len(set(ordered)) == 20 and set(ordered) == set(opaque))
                except (ValueError, TypeError, KeyError):
                    okay = False
                check(not valid)
                if okay:
                    valid = True
                    expected_ids = [opaque[d] for d in ordered] + original[20:]
                usage = response['usage']
                check(usage.get('cache_creation_input_tokens',0) == usage.get('cache_read_input_tokens',0) == 0)
                check(0 <= usage['input_tokens'] <= 50000 and 0 <= usage['output_tokens'] <= 1024)
                amount = (Decimal(usage['input_tokens']) * Decimal('0.10') + Decimal(usage['output_tokens']) * Decimal('0.50')) / 1000000
                check(amount == Decimal(entry['verified_cost_USD']))
                trial_cost += amount
                costs[mode] += amount
                generations += 1
            check(trial['ranking_ids'] == expected_ids)
            check(trial['native_trace']['fallback'] == (not valid))
            check(trial['native_trace']['retried'] == (len(trial_entries) == 2))
            check(Decimal(trial['native_trace']['estimated_cost_usd']) == trial_cost)
            close(trial['measured_haiku_seconds'], trial['raw_haiku_seconds'] - trial['measured_checkpoint_overhead_seconds'])
            close(trial['estimated_complete_search_seconds'], trial['saved_local_seconds'] + trial['measured_haiku_seconds'])
    for key in ('ndcg_min','ndcg_max','mrr_min','mrr_max'):
        for mode in ('historical','baseline','context'):
            close(statistics.mean(d[mode][key] for d,p in direct_rows), result['aggregate'][mode][key])
        close(statistics.mean(p[key] for d,p in direct_rows), result['context_minus_fresh_baseline'][key])
    check(conflicts == 1101 and unjudged == 1152)
    check(generations == len(entries) == result['total_paid_generations'])
    for mode in costs:
        check(costs[mode] == Decimal(result['measurements'][mode]['estimated_cost_USD']))
    check(sum(costs.values()) == Decimal(result['total_estimated_cost_USD']) <= Decimal('0.50'))
    for batch in range(3):
        check(sum(e['batch'] == batch for e in entries) * Decimal('0.005512') <= Decimal('0.50'))
    protected = read(HERE / 'protected_before.json')
    for name, value in protected.items():
        check((BASE / name).is_file() and sha(BASE / name) == value)
    for name, value in result['input_sha256'].items():
        check(sha(BASE / name) == value)
    check('DEFAULT_SEARCH_LABEL=UNIQUE_LABEL' in (ROOT / 'app.py').read_text())
    output = dict(status='passed', checks=checks, all50_queries=True,
        direct_raw_qrel_math=True, fixed_idcg_proved_for_all_queries=True,
        shared_unknown_coefficient_ndcg_and_binary_rr_enumeration=True,
        raw_qrel_rows=raw_count, negative_sentinels_excluded=len(skipped),
        conflicts_unresolved=conflicts, wholly_unjudged_groups_unresolved=unjudged,
        source_files_unchanged=len(protected), paid_generations=generations,
        usage_cost_USD={m:str(v) for m,v in costs.items()},
        production_default_changed=False, new_calls_by_verifier=0,
        report_sha256=sha(HERE / 'final/REPORT.md'), comparison_sha256=sha(HERE / 'final/comparison.json'))
    (HERE / 'final/direct_math_verification.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
