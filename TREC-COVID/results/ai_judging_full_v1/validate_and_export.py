"""Validate the complete source-masked AI answer sheet; no retrieval scoring."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
PILOT = ROOT / 'results/ai_judging_pilot_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def validate(rows, packet):
    papers = {p['packet_id']: p for p in packet['papers']}
    q = packet['query_id']
    ids = [r['packet_id'] for r in rows]
    assert len(ids) == len(set(ids)) == len(papers) and set(ids) == set(papers), ('Coverage', q)
    for row in rows:
        key = q, row['packet_id']
        assert row['query_id'] == q, ('Question mismatch', key)
        for field in ['status', 'evidence_excerpt', 'rationale', 'uncertainty']:
            assert isinstance(row[field], str), ('String field', key, field)
        g = row['grade']
        assert g is None or type(g) is int and g in [0, 1, 2], ('Grade', key)
        assert row['status'] == ('needs_review' if g is None else 'graded'), ('Status', key)
        p = papers[row['packet_id']]
        quote = row['evidence_excerpt']
        assert len(quote.split()) <= 25, ('Long evidence excerpt', key)
        assert quote in p['title'] or quote in p['abstract'], ('Nonverbatim evidence', key)
        assert row['rationale'].strip(), ('Missing reason', key)
        assert g is None or quote.strip(), ('No evidence for grade', key)
        assert p['abstract'].strip() or g is None, ('Missing abstract must stay ungraded', key)
    return rows


def duplicate_conflicts(rows, packet):
    """Flag inconsistent grades for indistinguishable supplied evidence."""
    lookup = {p['packet_id']: p for p in packet['papers']}
    groups = {}
    for row in rows:
        p = lookup[row['packet_id']]
        groups.setdefault((p['title'], p['abstract']), []).append(row)
    return [dict(query_id=packet['query_id'], packet_ids=[r['packet_id'] for r in group],
                 grades=[r['grade'] for r in group])
            for group in groups.values() if len({r['grade'] for r in group}) > 1]


def progress():
    protocol = read(HERE / 'protocol.json')
    valid, failures, missing, conflicts = [], {}, [], []
    for q in protocol['new_query_ids']:
        path = HERE / 'judgments' / f'{q}.json'
        if not path.exists():
            missing.append(q)
            continue
        try:
            rows = validate(read(path), read(HERE / 'judge_packets' / f'{q}.json'))
            conflicts.extend(duplicate_conflicts(rows, read(HERE / 'judge_packets' / f'{q}.json')))
            valid.append(dict(query_id=q, papers=len(rows), graded=sum(r['grade'] is not None for r in rows)))
        except Exception as error:
            failures[q] = repr(error)
    status = dict(complete_queries=len(valid), expected_new_queries=45,
                  reviewed_pairs=sum(r['papers'] for r in valid),
                  graded=sum(r['graded'] for r in valid),
                  ungraded=sum(r['papers'] - r['graded'] for r in valid),
                  completed=valid, invalid_or_in_progress=failures, duplicate_evidence_conflicts=conflicts, pending=missing)
    print(json.dumps(status, indent=2))
    return status


def main():
    if '--progress' in sys.argv:
        progress()
        return
    protocol = read(HERE / 'protocol.json')
    collection = read(HERE / 'collection_complete.json')
    original = read(PILOT / 'ai_relevance_judgments.json')
    original_by_q = {q: [r for r in original if r['query_id'] == q] for q in protocol['pilot_query_ids']}
    expected = set(protocol['all_query_ids'])
    assert len(expected) == 50
    packet_paths = {p.stem: p for p in (HERE / 'judge_packets').glob('*.json')}
    assert set(packet_paths) == expected
    questions = {r['query_id']: r['text'] for r in csv.DictReader((ROOT / 'results/blind_question_drafts_v1/questions.csv').open())}
    mapping = read(HERE / 'private_packet_mapping.json')
    paper_ids = {(r['query_id'], r['packet_id']): r['paper_id'] for r in mapping}
    assert len(paper_ids) == len(mapping)
    rows = []
    conflicts = []
    source_papers = {}
    for q in protocol['all_query_ids']:
        packet = read(packet_paths[q])
        assert packet['question'] == questions[q]
        source_papers.update({(q, p['packet_id']): p for p in packet['papers']})
        if q in original_by_q:
            selected = original_by_q[q]
        else:
            source = HERE / 'judgments' / f'{q}.json'
            selected = [dict(r, assessor_type='AI', human_validated=False,
                             evidence_scope='title_and_abstract',
                             assessment_source=f'judgments/{source.name}') for r in read(source)]
        validate(selected, packet)
        conflicts.extend(duplicate_conflicts(selected, packet))
        for row in selected:
            row = dict(row)
            key = q, row['packet_id']
            if q in original_by_q:
                assert row['paper_id'] == paper_ids[key]
            else:
                row['paper_id'] = paper_ids[key]
            rows.append(row)
    assert len(rows) == len(mapping) == collection['query_paper_pairs']
    assert len({(r['query_id'], r['paper_id']) for r in rows}) == len(rows)
    new_conflicts = [r for r in conflicts if r['query_id'] in protocol['new_query_ids']]
    assert not new_conflicts, ('Review inconsistent duplicate evidence', new_conflicts)
    for q in protocol['pilot_query_ids']:
        assert [r for r in rows if r['query_id'] == q] == original_by_q[q], ('Pilot labels changed', q)
    recheck_packet = read(HERE / 'targeted_recheck_packet.json')
    recheck = read(HERE / 'targeted_recheck_judgments.json')
    resolution = read(HERE / 'targeted_recheck_resolution.json')
    recheck_lookup = {(r['query_id'], r['paper']['packet_id']): r['paper'] for r in recheck_packet}
    assert len(recheck) == len(recheck_lookup) == 6
    assert {(r['query_id'], r['packet_id']) for r in recheck} == set(recheck_lookup)
    for row in recheck:
        p = recheck_lookup[(row['query_id'], row['packet_id'])]
        assert len(row['evidence_excerpt'].split()) <= 25
        assert row['evidence_excerpt'] in p['title'] or row['evidence_excerpt'] in p['abstract']
    final_lookup = {(r['query_id'], r['packet_id']): r for r in rows}
    for entry in resolution['resolutions']:
        assert final_lookup[(entry['query_id'], entry['packet_id'])]['grade'] == entry['final_grade']
    duplicate = resolution['related_duplicate_also_ungraded']
    assert final_lookup[(duplicate['query_id'], duplicate['packet_id'])]['grade'] is None
    before = read(HERE / 'protected_before.json')
    changed = [p for p, h in before.items() if not (BASE / p).is_file() or sha(BASE / p) != h]
    assert not changed, ('Protected input/search files changed', changed)
    rows.sort(key=lambda r: (r['query_id'], r['packet_id']))
    (HERE / 'ai_relevance_judgments.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    fields = ['query_id', 'paper_id', 'packet_id', 'grade', 'status', 'evidence_excerpt', 'rationale',
              'uncertainty', 'assessor_type', 'human_validated', 'evidence_scope', 'assessment_source']
    with (HERE / 'ai_relevance_judgments.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    with (HERE / 'ungraded_records.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row['grade'] is None:
                writer.writerow({k: row[k] for k in fields})
    with (HERE / 'ai_qrels.tsv').open('w') as stream:
        for row in rows:
            if row['grade'] is not None:
                stream.write(f"{row['query_id']}\t0\t{row['paper_id']}\t{row['grade']}\n")
    new = [r for r in rows if r['query_id'] in protocol['new_query_ids']]
    by_query = []
    for q in protocol['all_query_ids']:
        selected = [r for r in rows if r['query_id'] == q]
        counts = Counter('ungraded' if r['grade'] is None else str(r['grade']) for r in selected)
        by_query.append(dict(query_id=q, question=questions[q], papers=len(selected),
                             grade_2=counts['2'], grade_1=counts['1'], grade_0=counts['0'], ungraded=counts['ungraded'],
                             source='preserved_pilot' if q in protocol['pilot_query_ids'] else 'new_AI_judgments'))
    with (HERE / 'per_question_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_query[0]))
        writer.writeheader(); writer.writerows(by_query)
    overall = Counter('ungraded' if r['grade'] is None else str(r['grade']) for r in rows)
    report = dict(status='complete_AI_judged_pool_not_human_validated', questions=50,
                  newly_judged_questions=45, pilot_questions_preserved=5,
                  query_paper_pairs=len(rows), unique_papers=len({r['paper_id'] for r in rows}),
                  graded=sum(r['grade'] is not None for r in rows), ungraded=overall['ungraded'],
                  grade_counts={g: overall[g] for g in ['2', '1', '0', 'ungraded']},
                  missing_abstracts=sum(not source_papers[(r['query_id'], r['packet_id'])]['abstract'].strip() for r in rows),
                  unclear_despite_supplied_abstract=sum(r['grade'] is None and bool(source_papers[(r['query_id'], r['packet_id'])]['abstract'].strip()) for r in rows),
                  new_query_paper_pairs=len(new), new_graded=sum(r['grade'] is not None for r in new),
                  new_ungraded=sum(r['grade'] is None for r in new),
                  protected_files_verified=len(before), protected_files_changed=changed,
                  original_question_texts_and_guides_unchanged=True, pilot_labels_reused_exactly=True,
                  exact_evidence_excerpts_verified=True, missing_abstracts_remain_ungraded=True,
                  duplicate_evidence_conflicts=conflicts,
                  targeted_AI_recheck=dict(records=6, initial_agreements=resolution['initial_agreements'],
                                            initial_disagreements=resolution['initial_disagreements'],
                                            unresolved_records_left_ungraded=3,
                                            detail='targeted_recheck_resolution.json'),
                  paid_API_calls=0, runtime_search_settings_changed=False, official_qrels_modified=False,
                  search_evaluation_run=False,
                  limitations=['AI-authored questions and AI relevance labels are not human-validated ground truth.',
                               'Source masking reduces source/rank cues, but AI judges can share systematic errors.',
                               'Title/abstract-only judgments; unclear or missing evidence remains ungraded.',
                               'Top20 contributor pool is incomplete; no corpus-wide Recall@100 claim.',
                               'No Haiku ranking quality or live latency evaluated in this collection/judging task.'])
    outputs = ['ai_relevance_judgments.json', 'ai_relevance_judgments.csv', 'ai_qrels.tsv', 'per_question_summary.csv', 'ungraded_records.csv']
    report['artifacts_sha256'] = {n: sha(HERE / n) for n in outputs}
    report['new_judgment_files_sha256'] = {q: sha(HERE / 'judgments' / f'{q}.json') for q in protocol['new_query_ids']}
    (HERE / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    text = ['AI-JUDGED ANSWER SHEET — ALL50 QUESTIONS', '',
            f"New work:45 questions, {len(new)} query/paper pairs, {report['new_graded']} graded, {report['new_ungraded']} ungraded.",
            f"Combined with preserved pilot:50 questions, {len(rows)} query/paper pairs, {report['graded']} graded, {report['ungraded']} ungraded.",
            '2 = directly relevant;1 = partly relevant;0 = not relevant; blank/null = unclear or insufficient evidence.',
            'Unclear records are not negative judgments. ai_qrels.tsv contains graded rows only.',
            f"Protected source/search/pilot files verified unchanged:{len(before)}. No paid API calls or app changes.",
            'This task collected and labeled the pool; no search-quality scores were calculated.', '',
            'Limits:'] + [f'- {v}' for v in report['limitations']]
    text += ['', 'Per-question counts (full/partial/not-relevant/ungraded):']
    for q in by_query:
        text += [f"{q['query_id']}: {q['question']}",
                 f"  {q['grade_2']} / {q['grade_1']} / {q['grade_0']} / {q['ungraded']} ({q['papers']} papers)"]
    (HERE / 'summary.txt').write_text('\n'.join(text) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
