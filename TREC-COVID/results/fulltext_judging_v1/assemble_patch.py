"""Validate masked full-text decisions and assemble a strict baseline-null patch."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(p):
    return json.loads(p.read_text())


def check_packet(packet, rows):
    expected = {q['query_id'] for q in packet['questions']}
    assert isinstance(rows, list) and len(rows) == len(expected)
    assert {r['query_id'] for r in rows} == expected
    assert len({r['query_id'] for r in rows}) == len(rows)
    blocks = {b['locator']: b for b in packet['blocks']}
    assert len(blocks) == len(packet['blocks'])
    for row in rows:
        assert row['packet_id'] == packet['packet_id']
        g = row['grade']
        assert g is None or type(g) is int and g in [0, 1, 2]
        assert row['status'] == ('needs_review' if g is None else 'graded')
        for field in ['evidence_excerpt', 'source_locator', 'rationale', 'uncertainty']:
            assert isinstance(row[field], str)
        assert row['rationale'].strip()
        quote, locator = row['evidence_excerpt'], row['source_locator']
        assert len(quote.split()) <= 25
        if g is not None or quote:
            assert quote.strip() and locator in blocks
            assert quote in blocks[locator]['text']
            assert blocks[locator]['kind'] not in ['title', 'abstract', 'reference', 'references']
    return {r['query_id']: r for r in rows}


def load_records():
    from build_packets import selected_records
    return {paper_id: pair[0] for paper_id, pair in selected_records().items()}


def main():
    mapping = read(HERE / 'private_packet_mapping.json')
    valid, pending, errors = {}, [], {}
    for item in mapping:
        packet_id = item['packet_id']
        packet_path = HERE / 'judge_packets' / f'{packet_id}.json'
        judgment_path = HERE / 'judgments' / f'{packet_id}.json'
        if not judgment_path.exists():
            pending.append(packet_id)
            continue
        try:
            valid[packet_id] = check_packet(read(packet_path), read(judgment_path))
        except Exception as exc:
            errors[packet_id] = repr(exc)
    status = dict(ready_packets=len(mapping), validated_packets=len(valid), pending_packets=pending,
                  invalid_or_in_progress=errors,
                  supported_pairs=sum(len(m['pairs']) for m in mapping),
                  reviewed_supported_pairs=sum(len(m['pairs']) for m in mapping if m['packet_id'] in valid))
    print(json.dumps(status), flush=True)
    if '--progress' in sys.argv:
        return
    assert (HERE / 'packets_complete.json').exists(), 'Source/packet collection not finalized'
    assert not pending and not errors, 'Full-text grading incomplete'
    records = load_records()
    assert len(records) == 424, 'Every eligible corpus paper needs a retrieval record'
    baseline = read(ROOT / 'results/ai_judging_full_v1/ai_relevance_judgments.json')
    eligible = {(r['query_id'], r['paper_id']): r for r in baseline if r['grade'] is None}
    assert len(eligible) == 578
    by_pair = {}
    for item in mapping:
        for pair in item['pairs']:
            key = pair['query_id'], pair['paper_id']
            assert key in eligible and key not in by_pair
            judged = valid[item['packet_id']][pair['query_id']]
            by_pair[key] = dict(query_id=pair['query_id'], paper_id=pair['paper_id'],
                grade=judged['grade'], status=judged['status'], evidence_excerpt=judged['evidence_excerpt'],
                rationale=judged['rationale'], uncertainty=judged['uncertainty'],
                evidence_scope='verified_full_text', source_path=item['source_path'],
                source_url=item['source_url'], source_sha256=item['source_sha256'], source_locator=judged['source_locator'])
    patch = []
    for key, old in eligible.items():
        if key in by_pair:
            patch.append(by_pair[key])
        else:
            record = records[key[1]]
            assert record['status'] != 'accessible', ('Accessible evidence missing a decision', key)
            reason = record.get('null_reason') or 'No verified complete full text obtained'
            patch.append(dict(query_id=key[0], paper_id=key[1], grade=None, status='needs_review',
                              evidence_excerpt='', rationale='No verified full text obtained through checked routes; prior unknown retained.',
                              uncertainty=reason, evidence_scope='full_text_not_retrieved_or_unverified'))
    patch.sort(key=lambda r: (r['query_id'], r['paper_id']))
    (HERE / 'fulltext_patch.json').write_text(json.dumps(patch, indent=2, ensure_ascii=False) + '\n')
    report = dict(eligible_pairs=578, retrieval_attempted_papers=len(records),
                  retrieval_status_counts=dict(Counter(r['status'] for r in records.values())),
                  supported_pairs=len(by_pair), newly_graded=sum(r['grade'] is not None for r in patch),
                  still_unknown=sum(r['grade'] is None for r in patch),
                  fulltext_review_unclear=sum(r['grade'] is None for r in by_pair.values()),
                  known_baseline_grades_modified=0, paid_API_calls=0)
    (HERE / 'grading_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
