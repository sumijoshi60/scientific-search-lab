#!/usr/bin/env python3
"""Build conservative identifier supplements from cached original metadata.

Reads no grades, rankings, metrics, or network services. Original inventory IDs
remain explicit. Cross-UID aliases are limited to inventory candidates and need
a specific exact title, corroborated snapshot authors, and consistent IDs.
Only the two new supplement/audit JSON files are written, immutably.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata


HERE = Path(__file__).resolve().parent
RELEASE = '2020-07-16'
ID_TYPES = ('pmcids', 'pmids', 'dois')
CORPORATE_VARIANTS = {
    'The Lancet HIV': ['The Lancet HIV', 'Hiv, The Lancet', 'HIV, The Lancet'],
}


def norm(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', value or '').casefold() if c.isalnum())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def immutable_json(path, value):
    data = json_bytes(value)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.snapshot-supplements-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise RuntimeError('Existing immutable supplement differs: ' + str(path))
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def empty_ids():
    return {kind: [] for kind in ID_TYPES}


def clean_ids(value):
    output = {kind: set() for kind in ID_TYPES}
    for kind in ID_TYPES:
        for raw in value.get(kind, []):
            item = str(raw).strip()
            if kind == 'pmcids':
                item = item.upper()
                if item.isdigit():
                    item = 'PMC' + item
                if not re.fullmatch(r'PMC\d+', item):
                    continue
            elif kind == 'pmids':
                if not item.isdigit():
                    continue
            else:
                item = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', item, flags=re.I).casefold()
                if not re.fullmatch(r'10\.\d{4,9}/\S+', item):
                    continue
            output[kind].add(item)
    return {kind: sorted(output[kind]) for kind in ID_TYPES}


def split(value):
    return [part.strip() for part in (value or '').split(';') if part.strip()]


def row_ids(row):
    return clean_ids({'pmcids': split(row.get('pmcid')), 'pmids': split(row.get('pubmed_id')),
                      'dois': split(row.get('doi'))})


def union_ids(*values):
    return {kind: sorted({identifier for value in values for identifier in value.get(kind, [])})
            for kind in ID_TYPES}


def differences(value, original):
    return {kind: sorted(set(value[kind]) - set(original[kind])) for kind in ID_TYPES}


def conflicts(a, b):
    return [kind for kind in ID_TYPES if a[kind] and b[kind] and not set(a[kind]) & set(b[kind])]


def multiple_ids(value):
    return [kind for kind in ID_TYPES if len(value[kind]) > 1]


def any_ids(value):
    return any(value[kind] for kind in ID_TYPES)


def specific_title(value):
    return len(value.strip()) >= 25 and len(re.findall(r'\w+', value)) >= 4


def author_identities(authors):
    people, exact_names, corporations = set(), set(), set()
    for raw in split(authors):
        exact_names.add(norm(raw))
        corporate = next((canonical for canonical, variants in CORPORATE_VARIANTS.items()
                          if norm(raw) in {norm(v) for v in variants}), None)
        if corporate:
            corporations.add(corporate)
            continue
        parts = raw.split(',', 1)
        if len(parts) == 2 and norm(parts[0]) and norm(parts[1]):
            people.add((norm(parts[0]), norm(parts[1])[0]))
    return people, exact_names, corporations


def corroborate_authors(target_rows, alias_rows):
    def gather(rows):
        people, names, corporations = set(), set(), set()
        for item in rows:
            p, n, c = author_identities(item['row'].get('authors', ''))
            people |= p
            names |= n
            corporations |= c
        return people, names, corporations
    a, b = gather(target_rows), gather(alias_rows)
    person_matches = sorted(a[0] & b[0])
    exact_matches = sorted(a[1] & b[1])
    corporate_matches = sorted(a[2] & b[2])
    return dict(corroborated=bool(person_matches or exact_matches or corporate_matches),
                shared_person_surname_first_initial=[dict(surname=p[0], first_initial=p[1]) for p in person_matches],
                normalized_exact_author_strings=exact_matches, explicit_corporate_variant_matches=corporate_matches,
                target_snapshot_authors=sorted({item['row'].get('authors', '') for item in target_rows}),
                alias_snapshot_authors=sorted({item['row'].get('authors', '') for item in alias_rows}))


def row_proof(item):
    row = item['row']
    return dict(cord_uid=row['cord_uid'], title=row['title'], authors=row.get('authors', ''),
                identifiers=row_ids(row), csv_row_number=item['csv_row_number'],
                row_sha256=hashlib.sha256(json_bytes(row)).hexdigest(),
                publish_time=row.get('publish_time', ''), source_x=row.get('source_x', ''),
                pdf_json_files=row.get('pdf_json_files', ''), pmc_json_files=row.get('pmc_json_files', ''))


def make_record(original, target, cached_rows):
    paper_id, title = original['paper_id'], original['title']
    original_ids = clean_ids(original['identifiers'])
    record = dict(paper_id=paper_id, title=title, original_identifiers=original['identifiers'],
                  original_identifiers_normalized=original_ids,
                  own_snapshot_identifiers=empty_ids(), accepted_alias_identifiers=empty_ids(),
                  supplemental_identifiers=empty_ids(), resolved_identifiers=original_ids,
                  direct_pmcids=[], methods=[], own_uid_evidence=[], accepted_aliases=[],
                  rejected_aliases=[], conflicts=[], status='unresolved')
    if any_ids(original_ids):
        record['methods'].append('original_inventory_identifiers')
    exact_own = [item for item in cached_rows.get(paper_id, []) if norm(item['row']['title']) == norm(title)]
    if not target.get('title_verified') or not exact_own or target['paper_id'] != paper_id:
        record['conflicts'].append('own_UID_or_snapshot_title_not_verified')
        record['status'] = 'ambiguous'
        return record
    # Confirm the cached CSV rows are the same rows used for the target index.
    target_fingerprints = {hashlib.sha256(json_bytes(row)).hexdigest() for row in target['snapshot_rows']}
    if any(hashlib.sha256(json_bytes(item['row'])).hexdigest() not in target_fingerprints for item in exact_own):
        raise RuntimeError('Target metadata index differs from its verified cached CSV row: ' + paper_id)
    own_ids = union_ids(*(row_ids(item['row']) for item in exact_own))
    record['own_uid_evidence'] = [row_proof(item) for item in exact_own]
    record['own_snapshot_identifiers'] = own_ids
    own_conflicts = conflicts(original_ids, own_ids)
    if multiple_ids(original_ids) or multiple_ids(own_ids) or own_conflicts:
        record['conflicts'].append(dict(kind='original_or_own_UID_identifier_conflict',
                                       types=sorted(set(multiple_ids(original_ids) + multiple_ids(own_ids) + own_conflicts))))
        record['status'] = 'ambiguous'
        return record
    resolved = union_ids(original_ids, own_ids)
    if any_ids(differences(resolved, original_ids)):
        record['methods'].append('original_snapshot_exact_UID_and_title')
    accepted = []
    seen_aliases = set()
    for candidate in original.get('local_title_candidates', []):
        alias_id = candidate['paper_id']
        if alias_id == paper_id or alias_id in seen_aliases:
            continue
        seen_aliases.add(alias_id)
        alias = dict(alias_paper_id=alias_id, title=candidate['title'],
                     original_alias_identifiers=candidate['identifiers'])
        reason = None
        if not specific_title(title):
            reason = 'generic_or_short_title_alias_not_accepted'
        elif norm(candidate['title']) != norm(title):
            reason = 'inventory_alias_title_not_normalized_exact'
        matching = [item for item in cached_rows.get(alias_id, [])
                    if item['row']['cord_uid'] == alias_id and norm(item['row']['title']) == norm(title)]
        if reason is None and not matching:
            reason = 'alias_UID_or_title_not_found_in_original_snapshot'
        if reason:
            record['rejected_aliases'].append(dict(alias, reason=reason))
            continue
        alias_ids = union_ids(*(row_ids(item['row']) for item in matching))
        original_alias_ids = clean_ids(candidate['identifiers'])
        author_proof = corroborate_authors(exact_own, matching)
        alias.update(snapshot_evidence=[row_proof(item) for item in matching],
                     snapshot_identifiers=alias_ids, author_corroboration=author_proof)
        if multiple_ids(alias_ids) or multiple_ids(original_alias_ids):
            reason = 'ambiguous_multiple_identifiers_within_alias_UID'
        elif conflicts(alias_ids, original_alias_ids):
            reason = 'alias_snapshot_identifiers_conflict_with_original_alias'
        elif conflicts(resolved, union_ids(alias_ids, original_alias_ids)):
            reason = 'alias_identifiers_conflict_with_target'
        elif not author_proof['corroborated']:
            reason = 'snapshot_authors_not_corroborated'
        if reason:
            record['rejected_aliases'].append(dict(alias, reason=reason))
        else:
            alias['identifiers'] = union_ids(alias_ids, original_alias_ids)
            alias['method'] = 'specific_exact_local_title_alias_with_snapshot_author_corroboration'
            accepted.append(alias)
    combined_alias_ids = union_ids(*(alias['identifiers'] for alias in accepted))
    if multiple_ids(combined_alias_ids):
        record['conflicts'].append(dict(kind='accepted_alias_group_identifier_conflict',
                                       types=multiple_ids(combined_alias_ids)))
        record['rejected_aliases'].extend(dict(alias, reason='identifiers_conflict_across_alias_UIDs')
                                          for alias in accepted)
        accepted, combined_alias_ids = [], empty_ids()
    record['accepted_aliases'] = accepted
    record['accepted_alias_identifiers'] = combined_alias_ids
    resolved = union_ids(resolved, combined_alias_ids)
    record['resolved_identifiers'] = resolved
    record['supplemental_identifiers'] = differences(resolved, original_ids)
    if accepted:
        record['methods'].append('specific_exact_local_title_alias_with_snapshot_author_corroboration')
    record['status'] = 'supported' if any_ids(resolved) else 'unresolved'
    if len(resolved['pmcids']) == 1:
        record['direct_pmcids'] = resolved['pmcids']
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    inventory_path, targets_path = HERE / 'inventory.json', HERE / 'cord_metadata_targets.json'
    summary_path = HERE / 'cord_metadata_summary.json'
    csv_path = HERE / 'metadata' / 'cord19_2020-07-16_metadata.csv'
    inventory = json.loads(inventory_path.read_text())
    targets = {target['paper_id']: target for target in json.loads(targets_path.read_text())}
    metadata_summary = json.loads(summary_path.read_text())
    source_hash = sha(csv_path)
    if metadata_summary['release'] != RELEASE or source_hash != metadata_summary['source_sha256']:
        raise RuntimeError('Original metadata CSV release/hash verification failed')
    if len(targets) != len(inventory) or set(targets) != {item['paper_id'] for item in inventory}:
        raise RuntimeError('Target metadata does not exactly cover the frozen inventory')
    wanted = set(targets) | {candidate['paper_id'] for item in inventory
                            for candidate in item.get('local_title_candidates', [])}
    cached_rows = defaultdict(list)
    csv.field_size_limit(sys.maxsize)
    with csv_path.open(newline='') as stream:
        for csv_row_number, row in enumerate(csv.DictReader(stream), start=2):
            if row['cord_uid'] in wanted:
                cached_rows[row['cord_uid']].append(dict(row=row, csv_row_number=csv_row_number))
    records = {item['paper_id']: make_record(item, targets[item['paper_id']], cached_rows) for item in inventory}
    hashes = dict(inventory_sha256=sha(inventory_path), cord_metadata_targets_sha256=sha(targets_path),
                  cord_metadata_summary_sha256=sha(summary_path))
    output = dict(schema_version=1, release=RELEASE, source_metadata_url=metadata_summary['source_url'],
                  source_metadata_sha256=source_hash, input_sha256=hashes,
                  policy=dict(alias_scope='inventory.local_title_candidates only',
                      alias_title_minimum_words=4, alias_title_minimum_characters=25,
                      normalized_title_matching='NFKD casefold alphanumeric exact',
                      author_matching='exact author string or surname+first initial intersection; explicit corporate variants only',
                      explicit_corporate_variants=CORPORATE_VARIANTS,
                      source_retrieval_still_requires_final_primary_article_ID_title_version_checks=True),
                  papers=records)
    counts = dict(total_targets=len(records),
        original_with_any_identifiers=sum(any_ids(r['original_identifiers_normalized']) for r in records.values()),
        original_with_PMCID=sum(bool(r['original_identifiers_normalized']['pmcids']) for r in records.values()),
        supported_targets=sum(r['status'] == 'supported' for r in records.values()),
        status_counts=dict(Counter(r['status'] for r in records.values())),
        targets_with_new_identifiers=sum(any_ids(r['supplemental_identifiers']) for r in records.values()),
        direct_PMC_targets=sum(bool(r['direct_pmcids']) for r in records.values()),
        unique_direct_PMCIDs=len({pmcid for r in records.values() for pmcid in r['direct_pmcids']}),
        new_direct_PMC_targets=sum(bool(r['direct_pmcids']) and not r['original_identifiers_normalized']['pmcids']
                                   for r in records.values()),
        targets_with_accepted_cross_UID_aliases=sum(bool(r['accepted_aliases']) for r in records.values()),
        accepted_cross_UID_aliases=sum(len(r['accepted_aliases']) for r in records.values()),
        rejected_alias_reasons=dict(Counter(a['reason'] for r in records.values() for a in r['rejected_aliases'])),
        requested_metadata_UIDs=len(wanted), matched_metadata_UIDs=len(cached_rows),
        metadata_rows_retained=sum(len(v) for v in cached_rows.values()))
    audit = dict(schema_version=1, release=RELEASE, source_metadata_sha256=source_hash,
                 input_sha256=hashes, counts=counts,
                 conflicted_papers=[dict(paper_id=r['paper_id'], title=r['title'], conflicts=r['conflicts'])
                                    for r in records.values() if r['conflicts']],
                 no_identifiers_paper_ids=[r['paper_id'] for r in records.values() if not any_ids(r['resolved_identifiers'])],
                 writes_only_new_supplement_and_audit=True, network_requests=0,
                 grading_or_metric_data_read=False, inventory_and_primary_checkpoints_modified=False)
    immutable_json(HERE / 'snapshot_identifier_supplements.json', output)
    immutable_json(HERE / 'snapshot_identifier_supplements_audit.json', audit)
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == '__main__':
    main()
