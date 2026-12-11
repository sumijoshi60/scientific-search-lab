"""Validate and export the exploratory AI labels; never calculate search scores."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    mapping = json.loads((HERE / 'private_packet_mapping.json').read_text())
    papers = {}
    for path in (HERE / 'judge_packets').glob('*.json'):
        packet = json.loads(path.read_text())
        for paper in packet['papers']:
            papers[(packet['query_id'], paper['packet_id'])] = paper
    rows = []
    for name in ['judgments_a.json', 'judgments_b.json', 'judgments_c.json']:
        for row in json.loads((HERE / name).read_text()):
            row = dict(row, assessor_type='AI', assessment_source=name,
                       evidence_scope='title_and_abstract', human_validated=False)
            key = row['query_id'], row['packet_id']
            assert key in papers, ('Unknown packet', key)
            assert row['grade'] is None or type(row['grade']) is int and row['grade'] in [0, 1, 2], key
            assert row['status'] == ('needs_review' if row['grade'] is None else 'graded'), key
            excerpt = row['evidence_excerpt']
            assert len(excerpt.split()) <= 25, ('Excerpt too long', key)
            assert excerpt in papers[key]['title'] or excerpt in papers[key]['abstract'], ('Ungrounded excerpt', key)
            assert row['rationale'].strip(), key
            if row['grade'] is not None:
                assert excerpt.strip(), ('Graded without evidence', key)
            rows.append(row)
    keys = [(r['query_id'], r['packet_id']) for r in rows]
    assert len(keys) == len(set(keys)) == len(papers) == len(mapping)
    assert set(keys) == set(papers)
    lookup = {(m['query_id'], m['packet_id']): m['paper_id'] for m in mapping}
    for row in rows:
        row['paper_id'] = lookup[row['query_id'], row['packet_id']]
    rows.sort(key=lambda r: (r['query_id'], r['packet_id']))
    output = HERE / 'ai_relevance_judgments.json'
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    fields = ['query_id', 'paper_id', 'packet_id', 'grade', 'status', 'evidence_excerpt',
              'rationale', 'uncertainty', 'assessor_type', 'human_validated', 'evidence_scope', 'assessment_source']
    with (HERE / 'ai_relevance_judgments.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / 'ai_qrels_pilot.tsv').open('w') as stream:
        for row in rows:
            if row['grade'] is not None:
                stream.write(f"{row['query_id']}\t0\t{row['paper_id']}\t{row['grade']}\n")
    by_query = {}
    for query_id in protocol['pilot_query_ids']:
        selected = [r for r in rows if r['query_id'] == query_id]
        counts = Counter('ungraded' if r['grade'] is None else str(r['grade']) for r in selected)
        by_query[query_id] = dict(papers=len(selected), grades={g: counts[g] for g in ['0', '1', '2', 'ungraded']})
    question_path = ROOT / 'results/blind_question_drafts_v1/questions.csv'
    guide_path = ROOT / 'results/blind_judging_guides_v1/judging_guides.json'
    assert sha(question_path) == protocol['source_question_sha256']
    assert sha(guide_path) == protocol['source_guide_sha256']
    report = dict(status='AI_pilot_labeled_not_human_validated', questions=len(by_query),
                  query_paper_pairs=len(rows), graded=sum(r['grade'] is not None for r in rows),
                  ungraded=sum(r['grade'] is None for r in rows), by_query=by_query,
                  exact_evidence_excerpts_verified=True, original_questions_and_guides_unchanged=True,
                  paid_API_calls=0, final_search_evaluation_run=False, official_qrels_modified=False,
                  runtime_search_settings_changed=False,
                  limitations=['AI judges can be wrong and share systematic biases.',
                               'Questions and labels are AI-authored; not an independently human-validated blind test.',
                               'Only title and abstract reviewed; insufficient evidence remains ungraded.',
                               'Contributing-system pool is incomplete and may favor contributors.',
                               'No corpus-wide recall or final system-quality conclusions from this pilot.'],
                  artifacts_sha256={p.name: sha(p) for p in [output, HERE / 'ai_relevance_judgments.csv', HERE / 'ai_qrels_pilot.tsv']})
    (HERE / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    summary = [
        'AI-JUDGED TREC-COVID PILOT — NOT HUMAN-VALIDATED',
        '',
        f"Five accepted questions; {len(rows)} query/paper pairs; {report['graded']} graded; {report['ungraded']} ungraded.",
        'Grades: 2 directly relevant; 1 partly relevant; 0 not relevant. Missing/unclear evidence remains ungraded.',
        'Judges saw shuffled title/abstract packets without method, rank, score or official judgments.',
        'Short exact evidence excerpts were checked mechanically against the supplied text.',
        'This check establishes traceability, not correctness of the AI interpretation.',
        'No paid API calls, final search evaluation, app changes or official-qrel changes.',
        '',
        'Question and grading summaries:',
    ]
    for query_id in protocol['pilot_query_ids']:
        packet = json.loads((HERE / 'judge_packets' / f'{query_id}.json').read_text())
        counts = by_query[query_id]['grades']
        summary.extend([f"{query_id}: {packet['question']}",
                        f"  Fully relevant: {counts['2']}; partly: {counts['1']}; not relevant: {counts['0']}; ungraded: {counts['ungraded']}."])
    summary.extend(['', 'Interpretation limits:'] + [f'- {item}' for item in report['limitations']])
    summary.extend(['', 'Files:',
                    'ai_relevance_judgments.csv / .json: labels, paper IDs, evidence and reasons.',
                    'ai_qrels_pilot.tsv: graded records only; ungraded records are absent, never converted to zero.',
                    'protocol.json: prospective AI-only process and limitations.',
                    'report.json: validation results and counts.',
                    '', 'The other 45 questions have not yet been collected or judged in this pilot.'])
    (HERE / 'pilot_summary.txt').write_text('\n'.join(summary) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
