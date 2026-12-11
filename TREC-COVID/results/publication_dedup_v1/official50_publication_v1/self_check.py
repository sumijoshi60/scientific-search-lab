"""Small exhaustive checks for publication-level unknown-label comparison."""
from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('publication_comparison_under_test', Path(__file__).with_name('evaluate.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def near(a, b):
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)


def direct_recall(labels, ranking):
    positives = {d for d, g in labels.items() if g >= 1}
    return len(positives & set(ranking[:100])) / len(positives)


def direct_quality(labels, ranking):
    ideal = math.fsum(g / math.log2(i + 1) for i, g in enumerate(sorted(labels.values(), reverse=True)[:10], 1))
    dcg = math.fsum(labels[d] / math.log2(i + 1) for i, d in enumerate(ranking[:10], 1))
    first = next((i for i, d in enumerate(ranking[:10], 1) if labels[d] >= 1), None)
    return dcg / ideal, 1 / first if first else 0.0


def main():
    group = {'a1': 'A', 'a2': 'A', 'b': 'B', 'c': 'C', 'n': 'N'}.__getitem__
    kept, removed = e.stable_rows(['a2', 'a1', 'b'], group)
    assert [r['document_id'] for r in kept] == ['a2', 'b']
    assert [r['source_rank'] for r in kept] == [1, 3]
    assert removed[0]['retained_document_id'] == 'a2'

    labels, audit = e.publication_pool({'a1': 1, 'a2': 2, 'b': 2}, (['a2', 'n'], ['b']), group)
    assert labels == {'A': None, 'B': 2, 'N': None}
    assert len(audit['conflicting_publication_grades']) == 1
    agreed, _ = e.publication_pool({'a1': 0}, (['a2'],), group)
    assert agreed == {'A': 0}

    known = {'a': 2, 'b': 1, 'n': 0}
    point = e.recall_bounds(known, ['a', 'n'])
    near(point['recall_min'], .5)
    near(point['recall_max'], .5)

    rng = random.Random(20261202)
    fixtures = 0
    for nunknown in range(6):
        for _ in range(20):
            current = {'a': 2, 'b': 1, 'n': 0, **{f'u{i}': None for i in range(nunknown)}}
            docs = list(current)
            a = rng.sample(docs, rng.randrange(len(docs) + 1))
            b = rng.sample(docs, rng.randrange(len(docs) + 1))
            aa, bb = e.recall_bounds(current, a), e.recall_bounds(current, b)
            paired = e.paired_recall_bounds(current, a, b)
            values_a, values_b = [], []
            for assignment in itertools.product((0, 1), repeat=nunknown):
                completed = dict(current)
                completed.update(zip([f'u{i}' for i in range(nunknown)], assignment))
                values_a.append(direct_recall(completed, a))
                values_b.append(direct_recall(completed, b))
            differences = [y - x for x, y in zip(values_a, values_b)]
            for actual, target in [(aa['recall_min'], min(values_a)), (aa['recall_max'], max(values_a)),
                                   (bb['recall_min'], min(values_b)), (bb['recall_max'], max(values_b)),
                                   (paired['recall_min'], min(differences)), (paired['recall_max'], max(differences))]:
                near(actual, target)
            fixtures += 1

    partial = {'a': 2, 'b': 0, 'c': 1, 'x': None, 'y': None, 'z': None}
    a, b = ['x', 'a', 'b', 'z'], ['c', 'y', 'a', 'x']
    calculated = e.evaluate_one(partial, a, b)
    observed = {view: {'ndcg': [], 'mrr': []} for view in (*e.VIEWS, 'early_minus_late')}
    for assignment in itertools.product((0, 1, 2), repeat=3):
        completed = dict(partial, **dict(zip(('x', 'y', 'z'), assignment)))
        qa, qb = direct_quality(completed, a), direct_quality(completed, b)
        for name, values in [('late_filter', qa), ('early_unique', qb), ('early_minus_late', (qb[0] - qa[0], qb[1] - qa[1]))]:
            for metric, value in zip(('ndcg', 'mrr'), values):
                observed[name][metric].append(value)
    for view, by_metric in observed.items():
        for metric, values in by_metric.items():
            near(calculated[view][metric + '_min'], min(values))
            near(calculated[view][metric + '_max'], max(values))

    subset = {'p': 2, 'a': None, 'b': None, 'n': 0}
    bound = e.paired_recall_bounds(subset, ['p', 'a'], ['p', 'a', 'b'])
    assert bound['recall_min'] >= 0
    try:
        e.recall_bounds({'x': None}, ['x'])
    except ValueError:
        pass
    else:
        raise AssertionError('A query without known positives was silently accepted')

    query_rows = [dict(query_id=str(i), metrics={'early_minus_late': {'ndcg_min': lo, 'ndcg_max': hi}})
                  for i, (lo, hi) in enumerate([(0.01, .02), (-.02, -.01), (-.01, .01), (0, 0)])]
    counts = e.classifications(query_rows, 'ndcg')['counts']
    assert counts == {'definite_early_win': 1, 'definite_late_win': 1, 'unresolved': 1, 'definite_tie': 1}
    print({'status': 'passed', 'check_groups': 7, 'recall_exhaustive_fixtures': fixtures,
           'network_calls': 0, 'model_calls': 0, 'credentials_accessed': False, 'files_written': 0})


if __name__ == '__main__':
    main()
