"""Small offline guards for official-ID scoring and reporting semantics."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('official50_offline_helper', HERE / 'evaluate.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class Groups:
    known_ids = set(['A', 'A2', 'C', 'B'] + [f'U{i}' for i in range(100)])
    def group_for(self, doc):
        return 'same-publication' if doc in ('A', 'A2', 'C') else doc


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('A malformed input was accepted')


def fixture_rows(ids=('1', '2')):
    original = ['A', 'B', 'A2'] + [f'U{i}' for i in range(97)]
    unique = ['C', 'B'] + [f'U{i}' for i in range(98)]
    rows = []
    for qid in ids:
        row = dict(query_id=qid, query='Question ' + qid)
        for variant, docs in [('reference', original), ('deduplicated', unique)]:
            row[variant + '_rankings'] = {s: list(docs) for s in helper.STAGES}
            row[variant + '_measurements'] = dict(request_latency_seconds=1.0, retried=False,
                fallback=False, api_generations=1, api_cost_usd='0.001')
        rows.append(row)
    return rows


def main():
    checks = []
    rows = fixture_rows()
    qrels = {qid: {'A': 2, 'A2': 0, 'B': 1} for qid in ('1', '2')}
    saved = deepcopy(qrels)
    quality = helper.evaluate_quality(rows, qrels)
    for stage in helper.STAGES:
        assert quality[stage]['reference']['metrics']['MRR@10'] == 1
        assert quality[stage]['deduplicated']['metrics']['MRR@10'] == .5
        assert quality[stage]['deduplicated']['metrics']['Recall@100'] == .5
        assert quality[stage]['deduplicated']['metrics']['nDCG@10'] < quality[stage]['reference']['metrics']['nDCG@10']
    assert qrels == saved
    checks.append('Unjudged positive alias receives zero primary credit; supplied qrels untouched; library/direct checks agree')

    diagnostic = helper.publication_diagnostics(rows, qrels, Groups())
    assert diagnostic['qrel_alias_grade_conflict_groups'] == 2
    assert diagnostic['totals']['deduplicated/haiku']['unjudged_top10_records_with_positive_alias'] == 2
    assert diagnostic['positive_reference_ids_excluded_while_alias_retained'] == 2
    assert qrels == saved
    checks.append('Alias positives and existing conflicts are diagnostics only')

    repeated = helper.duplicate_audit(['A', 'B', 'A2', 'U1'], Groups().group_for)
    assert repeated['duplicate_top10_slots'] == 1 and repeated['duplicate_top100_slots'] == 1
    assert repeated['unique_publications_top100'] == 3
    checks.append('Verified publication duplicates count repeated slots without changing primary ranking')

    measured = deepcopy(rows)
    measured[0]['reference_measurements']['api_cost_usd'] = None
    coverage = helper.measurements(measured)
    assert coverage['reference']['api_cost_usd']['known_total'] == '0.001'
    assert coverage['reference']['api_cost_usd']['all_queries_have_known_cost'] is False
    assert coverage['reference']['api_cost_usd']['unknown_query_ids'] == ['1']
    checks.append('Missing cost coverage stays unknown rather than becoming zero')

    assert abs(helper.quantile([1, 2, 3, 4], .95) - 3.85) < 1e-12
    checks.append('P95 is a linear empirical quantile')

    full = fixture_rows(helper.IDS)
    queries = [{'_id': r['query_id'], 'text': r['query']} for r in full]
    assert len(helper.validate_run({'queries': full}, queries, Groups())) == 50
    bad = deepcopy(full); bad[0]['query'] = 'Changed topic'
    rejects(lambda: helper.validate_run({'queries': bad}, queries, Groups()))
    bad = deepcopy(full); bad[0]['deduplicated_rankings']['haiku'][0] = 'A'
    rejects(lambda: helper.validate_run({'queries': bad}, queries, Groups()))
    bad = deepcopy(full); bad[0]['reference_rankings']['haiku'][99], bad[0]['reference_rankings']['haiku'][98] = \
        bad[0]['reference_rankings']['haiku'][98], bad[0]['reference_rankings']['haiku'][99]
    rejects(lambda: helper.validate_run({'queries': bad}, queries, Groups()))
    bad = deepcopy(full); bad[0]['reference_measurements']['fallback'] = True
    bad[0]['reference_rankings']['haiku'][0], bad[0]['reference_rankings']['haiku'][1] = \
        bad[0]['reference_rankings']['haiku'][1], bad[0]['reference_rankings']['haiku'][0]
    rejects(lambda: helper.validate_run({'queries': bad}, queries, Groups()))
    checks.append('Exactly50 fixed topics, candidate identity, Haiku tail and fallback order are enforced')

    with tempfile.TemporaryDirectory(dir=HERE) as directory:
        path = Path(directory) / 'protected.txt'; path.write_text('Original')
        manifest = Path(directory) / 'manifest.json'
        manifest.write_text(json.dumps({str(path.relative_to(helper.BASE)): helper.sha(path)}))
        assert helper.check_manifest(manifest) == 1
        path.write_text('Changed')
        rejects(lambda: helper.check_manifest(manifest))
    checks.append('Before/after protection checks reject changed files')
    print(json.dumps(dict(status='passed', checks=len(checks), scope=checks), indent=2))


if __name__ == '__main__':
    main()
