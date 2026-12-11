"""Prepare source-masked full-text packets as verified sources arrive."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    raw = json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    if p.exists() and p.read_text() == raw:
        return
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(raw)
    tmp.replace(p)


def norm(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', value).casefold() if c.isalnum())


def selected_records():
    selected = {p.stem: (read(p), p) for p in (HERE / 'retrieval_records').glob('*.json')}
    for folder in ['secondary', 'identified', 'archive', 'manual_identity', 'manual_identity_corrected', 'source_aliases']:
        source_dir = HERE / 'retrieval_records' / folder
        if not source_dir.exists():
            continue
        for p in source_dir.glob('*.json'):
            r = read(p)
            previous = selected.get(p.stem, ({}, None))[0]
            # A supplemental identifier check is a more informative failure
            # checkpoint too; it must never replace an already usable source.
            if folder == 'identified' and previous.get('status') != 'accessible':
                selected[p.stem] = r, p
            elif r['status'] == 'accessible' and (previous.get('status') != 'accessible' or folder in ['archive', 'manual_identity_corrected']):
                selected[p.stem] = r, p
    return selected


def main():
    inventory = {r['paper_id']: r for r in read(HERE / 'inventory.json')}
    guides = read(ROOT / 'results/ai_judging_full_v1/effective_guides.json')
    groups = defaultdict(list)
    records = {}
    chosen = selected_records()
    for paper_id, (r, path) in sorted(chosen.items()):
        records[r['paper_id']] = r
        if r['status'] == 'accessible' and r.get('usable_for_judging'):
            groups[r['parsed_source_path']].append(r)
    mapping = []
    bindings = []
    for source_name, sources in groups.items():
        source_path = (HERE / source_name).resolve()
        assert source_path.is_relative_to((HERE / 'sources').resolve())
        checksum = sha(source_path)
        source = read(source_path)
        assert source['parse_status'] == 'article' and source['completeness']['substantive_body']
        assert not source['version_risks']
        packet_id = 'FT-' + checksum[:16]
        pairs = []
        for record in sources:
            assert record['provenance']['parsed_sha256'] == checksum
            identity = record['identity_corroboration']
            assert (identity.get('original_title_matches_JATS') is True or
                    identity.get('original_title_verified_by_manual_snapshot_review') is True or
                    identity.get('original_title_verified_by_snapshot_source_alias_binding') is True)
            assert not record['identity_corroboration']['conflicting_identifier_types']
            record_path = chosen[record['paper_id']][1]
            bindings.append(dict(paper_id=record['paper_id'], source_path=str(source_path.relative_to(BASE)),
                                 source_sha256=checksum, source_url=record['provenance']['final_url'],
                                 identity_verified=True, version_verified=True,
                                 retrieval_record_path=str(record_path.relative_to(BASE)), retrieval_record_sha256=sha(record_path)))
            for pair in inventory[record['paper_id']]['eligible_pairs']:
                pairs.append(dict(query_id=pair['query_id'], paper_id=record['paper_id'],
                                  baseline_packet_id=pair['baseline_packet_id']))
        # Predeclare all potentially eligible questions from the frozen inventory
        # for this exact title. A late-arriving verified alias only extends the
        # private pair mapping, never the packet a judge is already reading.
        # Extra source/question decisions are not exported unless a real corpus
        # paper ID is independently verified against this source.
        question_ids = sorted({p['query_id'] for r in inventory.values()
                               if norm(r['title']) == norm(source['title']) for p in r['eligible_pairs']})
        packet = dict(packet_id=packet_id, title=source['title'],
                      publication_history=source['publication_history'], versions=source['versions'],
                      completeness=source['completeness'], blocks=source['blocks'],
                      questions=[dict(query_id=q, question=guides[q]['question'], guide=guides[q]) for q in question_ids])
        packet_path = HERE / 'judge_packets' / f'{packet_id}.json'
        if packet_path.exists():
            assert read(packet_path) == packet, ('Published packet changed', packet_id)
        else:
            write(packet_path, packet)
        mapping.append(dict(packet_id=packet_id, source_path=str(source_path.relative_to(BASE)),
                            source_sha256=checksum, source_url=sources[0]['provenance']['final_url'], pairs=pairs))
    write(HERE / 'private_packet_mapping.json', mapping)
    write(HERE / 'evidence_sources.json', bindings)
    stats = dict(attempted_papers=len(records), accessible_papers=sum(r['status']=='accessible' for r in records.values()),
                 packets=len(mapping), supported_pairs=sum(len(m['pairs']) for m in mapping),
                 supported_unique_questions=sum(len(read(HERE / 'judge_packets' / f"{m['packet_id']}.json")['questions']) for m in mapping))
    write(HERE / 'packet_progress.json', stats)
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
