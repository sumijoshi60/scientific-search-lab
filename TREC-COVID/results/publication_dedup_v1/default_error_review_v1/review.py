"""Read-only stage diagnosis from saved rankings, corpus and official judgments.

No retrieval, neural scoring, credential access, external calls or regrading.
Only this new review folder receives outputs.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
RESULTS = HERE.parent


def read(path):
    return json.loads(path.read_text())


def write(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def protected_check():
    manifest = read(HERE / 'protected_before.json')
    changed = [name for name, digest in manifest.items()
               if not (BASE / name).is_file() or sha(BASE / name) != digest]
    if changed:
        raise ValueError('Protected source changed: ' + repr(changed))
    return len(manifest)


def main():
    if (HERE / 'evidence.json').exists():
        raise ValueError('Review already computed; do not overwrite evidence')
    protected = protected_check()
    metric_file = ROOT / 'results/new_questions_stage_eval_v1/unknown_metrics.py'
    spec = importlib.util.spec_from_file_location('preserved_metric_math', metric_file)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    paths = [Path(__file__), metric_file, ROOT / 'data/raw/queries.jsonl',
             ROOT / 'data/raw/qrels/test.tsv', RESULTS / 'grouping_v2/groups.json',
             RESULTS / 'grouping_v2/manifest.json',
             RESULTS / 'official50_publication_v1/final/per_query.json',
             RESULTS / 'official50_publication_v1/final/publication_judgments.json',
             RESULTS / 'official50_v1/input.json', ROOT / 'app.py']
    rows = read(RESULTS / 'official50_publication_v1/final/per_query.json')
    clear = [r for r in rows if r['metrics']['early_unique']['unknown_at10'] == 0]
    clear.sort(key=lambda r: (r['metrics']['early_unique']['ndcg_min'], int(r['query_id'])))
    selected = [r['query_id'] for r in clear[:5]]
    assert selected == ['21', '50', '11', '31', '1']
    queries = {r['_id']: r for r in map(json.loads, (ROOT / 'data/raw/queries.jsonl').read_text().splitlines())}
    prior = {r['query_id']: r for r in read(RESULTS / 'official50_publication_v1/final/publication_judgments.json')}
    mapping = read(RESULTS / 'grouping_v2/groups.json')
    group_manifest = read(RESULTS / 'grouping_v2/manifest.json')
    assert sha(RESULTS / 'grouping_v2/groups.json') == group_manifest['groups_sha256']
    groups = mapping['groups']
    group_for = {doc: key for key, value in groups.items() for doc in value['aliases']}
    def group(doc):
        return group_for.get(doc, 'id:' + doc)
    def aliases(key):
        return groups[key]['aliases'] if key in groups else [key[3:]]
    observed = {qid: defaultdict(list) for qid in selected}
    with (ROOT / 'data/raw/qrels/test.tsv').open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['query-id'] in observed and int(row['score']) >= 0:
                observed[row['query-id']][group(row['corpus-id'])].append(
                    dict(document_id=row['corpus-id'], grade=int(row['score'])))
    cases, wanted = {}, set()
    for qid in selected:
        path = RESULTS / f'official50_v1/queries/{qid}_deduplicated.json'
        snapshot_path = RESULTS / f'official50_v1/payloads/{qid}_deduplicated_candidates.json'
        payload_path = RESULTS / f'official50_v1/payloads/{qid}_deduplicated_1.json'
        paths += [path, snapshot_path, payload_path]
        saved, snap, payload = map(read, (path, snapshot_path, payload_path))
        assert saved['query'] == queries[qid]['text'] == snap['query']
        assert saved['rankings']['minilm'] == snap['minilm_order']
        assert set(saved['rankings']['bm25']) == set(saved['rankings']['minilm']) == set(saved['rankings']['haiku'])
        assert saved['rankings']['haiku'][20:] == saved['rankings']['minilm'][20:]
        assert set(saved['rankings']['haiku'][:20]) == set(saved['rankings']['minilm'][:20])
        assert len({group(d) for d in saved['rankings']['bm25']}) == 100
        papers = {p['document_id']: p for p in snap['papers']}
        user = json.loads(payload['messages'][0]['content'])
        assert user['query'] == queries[qid]['text']
        for body, doc in zip(user['papers'], snap['minilm_order'][:20]):
            assert body['title'] == papers[doc]['title'] and body['abstract'] == papers[doc]['text']
        assert len(user['papers']) == 20
        labels = prior[qid]['labels']
        for key, judgments in observed[qid].items():
            grades = {r['grade'] for r in judgments}
            assert labels[key] == (next(iter(grades)) if len(grades) == 1 else None)
        for key, grade in labels.items():
            if grade in (1, 2):
                wanted.update(aliases(key))
        wanted.update(doc for key in (group(d) for d in papers) for doc in aliases(key))
        cases[qid] = dict(saved=saved, snapshot=snap, labels=labels, papers=papers)
    source_hashes = {str(p.relative_to(BASE)): sha(p) for p in paths}
    write('protocol.json', dict(
        selection='Five lowest early-route publication nDCG@10 among queries with no unresolved top10 publication grade; numeric-ID tie break.',
        queries_with_clear_top10=len(clear), selected_query_ids=selected,
        scope='Saved original official50 early-unique ranking, all100 candidates and Haiku top20 payload. Text inspection uses frozen corpus only.',
        labels='Agreeing official alias grades only; every conflict and entirely unjudged publication remains unknown. No new relevance labels.',
        limitations=['No saved complete BM25 top1000 IDs/scores: absence from candidate100 cannot isolate scoring versus pool/cutoff.',
                     'One saved generative ranking per query; trace shows what happened, not repeatability or causal intervention proof.',
                     'Alternative abstract length is a diagnostic only, not evidence that changing representatives improves ranking.',
                     'Official narrative is consulted for diagnosis but was not supplied to the search models.'],
        new_model_calls=0, new_paid_API_calls=0, settings_changed=False, source_sha256=source_hashes))
    corpus, digest, count = {}, hashlib.sha256(), 0
    with (ROOT / 'data/raw/corpus.jsonl').open('rb') as stream:
        for line in stream:
            digest.update(line)
            doc = json.loads(line)
            count += 1
            if doc['_id'] in wanted:
                corpus[doc['_id']] = doc
    assert count == 171332 and digest.hexdigest() == group_manifest['corpus_sha256']
    assert set(corpus) == wanted
    write('corpus_evidence.json', corpus)
    evidence = []
    for qid, case in cases.items():
        saved, labels, papers = case['saved'], case['labels'], case['papers']
        ranks = {stage: {doc: i for i, doc in enumerate(ids, 1)} for stage, ids in saved['rankings'].items()}
        detailed, representatives = [], []
        for doc, paper in papers.items():
            raw = corpus[doc]
            assert (raw.get('title') or '') == (paper.get('title') or '')
            assert (raw.get('text') or '') == (paper.get('text') or '')
            key = group(doc)
            copy_rows = [dict(document_id=a, title=corpus[a].get('title'),
                              abstract_words=len((corpus[a].get('text') or '').split())) for a in aliases(key)]
            words = len((paper.get('text') or '').split())
            representatives.append(dict(publication_group=key, retained_id=doc, retained_abstract_words=words,
                                        aliases=copy_rows, longer_alias_exists=any(a['abstract_words'] > words for a in copy_rows),
                                        empty_retained_with_nonempty_alias=words == 0 and any(a['abstract_words'] for a in copy_rows)))
            detailed.append(dict(document_id=doc, publication_group=key, title=paper['title'], abstract=paper['text'],
                                 grade=labels[key], bm25_rank=ranks['bm25'][doc], minilm_rank=ranks['minilm'][doc],
                                 haiku_rank=ranks['haiku'][doc], retained_abstract_words=words,
                                 official_alias_judgments=observed[qid].get(key, [])))
        detailed.sort(key=lambda p: p['haiku_rank'])
        count_at = lambda key, limit: dict(Counter('unknown' if p['grade'] is None else str(p['grade'])
                                                   for p in detailed if p[key] <= limit))
        by_stage = {stage: metrics.metric_bounds(labels, [group(d) for d in saved['rankings'][stage]])
                    for stage in ('bm25', 'minilm', 'haiku')}
        assert by_stage['haiku']['unknown_at10'] == 0
        expected = next(r for r in rows if r['query_id'] == qid)['metrics']['early_unique']['ndcg_min']
        assert math.isclose(by_stage['haiku']['ndcg_min'], expected, abs_tol=1e-12)
        selected_groups = {group(d) for d in papers}
        omitted = [dict(publication_group=key, grade=grade,
                        aliases=[dict(document_id=d, title=corpus[d].get('title'), abstract_words=len((corpus[d].get('text') or '').split()))
                                 for d in aliases(key)])
                   for key, grade in labels.items() if grade in (1, 2) and key not in selected_groups]
        evidence.append(dict(query_id=qid, query=queries[qid], stage_metric_bounds=by_stage,
                             stage_grade_counts=dict(candidate100=count_at('bm25_rank', 100),
                                                     minilm10=count_at('minilm_rank', 10), minilm20=count_at('minilm_rank', 20),
                                                     haiku10=count_at('haiku_rank', 10)),
                             candidates=detailed, representative_audit=representatives,
                             known_grade2_below_minilm20=[p['document_id'] for p in detailed if p['grade'] == 2 and p['minilm_rank'] > 20],
                             known_grade2_in_haiku20_below10=[p['document_id'] for p in detailed if p['grade'] == 2 and p['minilm_rank'] <= 20 and p['haiku_rank'] > 10],
                             known_relevant_groups_absent_from_candidate100=omitted,
                             source_payload_text_verified=True, source_corpus_text_verified=True))
    write('evidence.json', evidence)
    assert protected_check() == protected
    assert all(sha(BASE / name) == value for name, value in source_hashes.items())
    write('verification.json', dict(status='passed', selected_query_ids=selected, corpus_records=count,
                                    corpus_sha256=digest.hexdigest(), evidence_corpus_records=len(corpus),
                                    protected_files_unchanged=protected, source_sha256=source_hashes,
                                    current_default_and_settings_unchanged=True, conflicting_grades_unresolved=True,
                                    new_model_calls=0, new_paid_API_calls=0, source_rankings_modified=False))
    print(json.dumps(dict(status='passed', query_ids=selected, evidence_corpus_records=len(corpus), protected_files=protected)))


if __name__ == '__main__':
    main()
