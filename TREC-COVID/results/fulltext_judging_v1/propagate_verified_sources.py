#!/usr/bin/env python3
"""Bind already verified bodies through audited snapshot PMC identities.

Offline only. Keeps corpus IDs distinct, preserves all old records and source
bytes, and writes immutable retrieval_records/source_aliases/<target>.json.
Rerun after the collector finishes to discover additional eligible bindings.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import retrieve_sources as base

HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / 'retrieval_records' / 'source_aliases'
FOLDERS = ['secondary', 'identified', 'archive', 'manual_identity', 'manual_identity_corrected']
IDENTITY_FLAGS = ['original_title_matches_JATS', 'original_title_verified_by_manual_snapshot_review']


def read_record(path):
    raw = path.read_bytes()
    return dict(record=json.loads(raw), path=path, sha256=base.digest(raw))


def selected_records():
    selected = {p.stem: read_record(p) for p in (HERE / 'retrieval_records').glob('*.json')}
    for folder in FOLDERS:
        for path in (HERE / 'retrieval_records' / folder).glob('*.json'):
            candidate = read_record(path)
            current = selected.get(path.stem, {}).get('record', {})
            record = candidate['record']
            if folder == 'identified' and current.get('status') != 'accessible':
                selected[path.stem] = candidate
            elif record['status'] == 'accessible' and (
                    current.get('status') != 'accessible' or folder in {'archive', 'manual_identity_corrected'}):
                selected[path.stem] = candidate
    return selected


def binding_proof(original, supplement):
    """The title is corroboration; the unique frozen PMC binding establishes ID."""
    if supplement.get('status') != 'supported' or supplement.get('conflicts'):
        return None
    direct = supplement.get('direct_pmcids') or []
    if len(direct) != 1:
        return None
    resolved = base.clean_ids(supplement['resolved_identifiers'])
    own_original = base.clean_ids(original['identifiers'])
    if resolved['pmcids'] != direct or any(len(resolved[k]) > 1 for k in base.ID_TYPES):
        return None
    if base.conflicts(own_original, resolved) or any(
            not set(own_original[k]) <= set(resolved[k]) for k in base.ID_TYPES):
        return None
    pmcid = direct[0]
    evidence = []
    for own in supplement.get('own_uid_evidence', []):
        if (own.get('cord_uid') == original['paper_id'] and
                base.norm(own.get('title', '')) == base.norm(original['title']) and
                own.get('identifiers', {}).get('pmcids') == direct and
                not base.conflicts(base.clean_ids(own.get('identifiers')), resolved)):
            evidence.append(dict(method='original_snapshot_exact_target_UID_title_and_PMCID',
                                 snapshot_row=deepcopy(own)))
    for alias in supplement.get('accepted_aliases', []):
        if (not base.specific_title(original['title']) or
                base.norm(alias.get('title', '')) != base.norm(original['title']) or
                not alias.get('author_corroboration', {}).get('corroborated') or
                pmcid not in alias.get('identifiers', {}).get('pmcids', []) or
                base.conflicts(base.clean_ids(alias['identifiers']), resolved)):
            continue
        exact_rows = [row for row in alias.get('snapshot_evidence', [])
                      if row.get('cord_uid') == alias['alias_paper_id']
                      and base.norm(row.get('title', '')) == base.norm(original['title'])
                      and pmcid in row.get('identifiers', {}).get('pmcids', [])]
        if exact_rows:
            evidence.append(dict(method='accepted_specific_exact_local_title_snapshot_author_alias',
                                 alias_paper_id=alias['alias_paper_id'],
                                 author_corroboration=deepcopy(alias['author_corroboration']),
                                 snapshot_rows=deepcopy(exact_rows)))
    if not evidence:
        return None
    return dict(pmcid=pmcid, resolved_identifiers=resolved, snapshot_binding_evidence=evidence)


def verified_source(selected, inventory_sha, protocol_sha):
    record, path = selected['record'], selected['path']
    if record.get('status') != 'accessible' or not record.get('usable_for_judging'):
        return None
    if record.get('inventory_sha256') != inventory_sha or record.get('protocol_sha256') != protocol_sha:
        raise RuntimeError('Selected source has different frozen input hashes: ' + str(path))
    identity = record.get('identity_corroboration', {})
    if not any(identity.get(flag) is True for flag in IDENTITY_FLAGS) or identity.get('conflicting_identifier_types'):
        return None
    parsed_path = (HERE / record['parsed_source_path']).resolve()
    if not parsed_path.is_relative_to((HERE / 'sources').resolve()):
        raise RuntimeError('Selected source path outside sources directory')
    parsed_bytes = parsed_path.read_bytes()
    parsed_sha = base.digest(parsed_bytes)
    provenance = record['provenance']
    if provenance['parsed_sha256'] != parsed_sha:
        raise RuntimeError('Selected source parsed hash mismatch: ' + str(path))
    raw_path = (HERE / provenance['raw_path']).resolve()
    if not raw_path.is_relative_to((HERE / 'sources').resolve()):
        raise RuntimeError('Selected raw source path outside sources directory')
    if base.digest(raw_path.read_bytes()) != provenance['raw_sha256']:
        raise RuntimeError('Selected source raw hash mismatch: ' + str(path))
    parsed = json.loads(parsed_bytes)
    if (parsed.get('parse_status') != 'article' or not parsed.get('completeness', {}).get('substantive_body')
            or parsed.get('version_risks')):
        return None
    ids = base.clean_ids(parsed.get('identifiers'))
    if len(ids['pmcids']) != 1 or any(len(ids[k]) > 1 for k in base.ID_TYPES):
        return None
    if base.conflicts(ids, base.clean_ids(record.get('source_identifiers'))):
        return None
    if base.conflicts(ids, base.clean_ids(record.get('original_identifiers'))):
        return None
    if base.norm(parsed.get('title', '')) != base.norm(record['original_title']):
        return None
    archived = provenance.get('release') == '2020-07-16' and any(
        v.get('value') == '2020-07-16' for v in parsed.get('versions', []))
    return dict(selected=selected, parsed=parsed, identifiers=ids, parsed_sha256=parsed_sha,
                original_snapshot=archived)


def validate_existing(path, hashes):
    record = json.loads(path.read_text())
    if any(record.get(key) != value for key, value in hashes.items()):
        raise RuntimeError('Source-alias checkpoint frozen binding mismatch: ' + str(path))
    provenance = record['provenance']
    for name in ['parsed', 'raw']:
        body_path = HERE / provenance['parsed_source_path' if name == 'parsed' else 'raw_path']
        if base.digest(body_path.read_bytes()) != provenance[name + '_sha256']:
            raise RuntimeError('Source-alias checkpoint content hash mismatch: ' + str(path))
    source_path = HERE / record['selected_source_record_path']
    if base.digest(source_path.read_bytes()) != record['selected_source_record_sha256']:
        raise RuntimeError('Source-alias selected record hash mismatch: ' + str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Maximum new alias checkpoints; default all supported recoveries.')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    inventory_path, protocol_path = HERE / 'inventory.json', HERE / 'protocol.json'
    supplements_path = HERE / 'snapshot_identifier_supplements.json'
    inventory = json.loads(inventory_path.read_text())
    supplements = json.loads(supplements_path.read_text())
    hashes = dict(inventory_sha256=base.digest(inventory_path.read_bytes()),
                  protocol_sha256=base.digest(protocol_path.read_bytes()),
                  snapshot_supplement_sha256=base.digest(supplements_path.read_bytes()))
    if supplements['input_sha256']['inventory_sha256'] != hashes['inventory_sha256']:
        raise RuntimeError('Supplements do not bind to this frozen inventory')
    chosen = selected_records()
    donors = defaultdict(list)
    for selected in chosen.values():
        source = verified_source(selected, hashes['inventory_sha256'], hashes['protocol_sha256'])
        if source:
            donors[source['identifiers']['pmcids'][0]].append(source)
    for sources in donors.values():
        sources.sort(key=lambda source: (not source['original_snapshot'],
                                        source['selected']['record']['paper_id'], source['parsed_sha256']))
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    recovered, existing, reasons = [], [], Counter()
    for original in inventory:
        paper_id = original['paper_id']
        checkpoint = CHECKPOINTS / f'{paper_id}.json'
        if checkpoint.exists():
            validate_existing(checkpoint, hashes)
            existing.append(paper_id)
            continue
        previous = chosen.get(paper_id)
        if previous is None:
            reasons['no_existing_target_checkpoint_yet'] += 1
            continue
        if previous['record'].get('status') == 'accessible':
            reasons['target_already_accessible'] += 1
            continue
        binding = binding_proof(original, supplements['papers'][paper_id])
        if binding is None:
            reasons['no_supported_unique_snapshot_PMC_binding'] += 1
            continue
        candidates = []
        for source in donors.get(binding['pmcid'], []):
            source_record = source['selected']['record']
            if source_record['paper_id'] == paper_id:
                continue
            if base.norm(source['parsed']['title']) != base.norm(original['title']):
                continue
            if base.conflicts(binding['resolved_identifiers'], source['identifiers']):
                continue
            if base.conflicts(base.clean_ids(original['identifiers']), source['identifiers']):
                continue
            candidates.append(source)
        if not candidates:
            reasons['no_verified_selected_exact_title_PMC_body'] += 1
            continue
        if args.limit is not None and len(recovered) >= args.limit:
            reasons['run_limit'] += 1
            continue
        source = candidates[0]
        selected, parsed = source['selected'], source['parsed']
        source_record = selected['record']
        if base.digest(selected['path'].read_bytes()) != selected['sha256']:
            raise RuntimeError('Selected source record changed during offline propagation')
        proof = dict(target_paper_id=paper_id, source_paper_id=source_record['paper_id'],
                     target_and_source_titles_normalized_exact=True,
                     actual_parsed_source_PMCID=binding['pmcid'],
                     unique_snapshot_binding=deepcopy(binding),
                     source_is_original_2020_snapshot=source['original_snapshot'],
                     selected_source_identity_corroboration=deepcopy(source_record['identity_corroboration']),
                     source_body_bytes_reused_unchanged=True, transitive_source_aliases_used=False)
        provenance = deepcopy(source_record['provenance'])
        provenance.update(selected_source_record_path=base.relative(selected['path']),
                          selected_source_record_sha256=selected['sha256'],
                          source_reuse_method='offline_verified_snapshot_PMCID_title_binding')
        record = dict(schema_version=1, paper_id=paper_id, original_title=original['title'],
            original_identifiers=deepcopy(original['identifiers']), status='accessible',
            usable_for_judging=True, null_reason=None, started_utc=base.utc(), completed_utc=base.utc(),
            source_title=parsed['title'], source_identifiers=deepcopy(parsed['identifiers']),
            source_body_path=source_record['parsed_source_path'], parsed_source_path=source_record['parsed_source_path'],
            provenance=provenance, completeness=deepcopy(parsed['completeness']),
            publication_history=deepcopy(parsed['publication_history']), versions=deepcopy(parsed['versions']),
            licenses=deepcopy(parsed.get('licenses', [])),
            identity_resolution=dict(method='offline_verified_snapshot_PMCID_title_source_alias',
                                     identifiers=deepcopy(binding['resolved_identifiers'])),
            identity_corroboration=dict(original_title_verified_by_snapshot_source_alias_binding=True,
                conflicting_identifier_types=[],
                identifier_overlap=[['pmcids', binding['pmcid']]],
                target_source_normalized_titles_match=True, actual_parsed_source_PMCID_matches=True),
            source_alias_binding=proof, selected_source_record_path=base.relative(selected['path']),
            selected_source_record_sha256=selected['sha256'],
            snapshot_supplement_path=base.relative(supplements_path),
            prior_target_selected_record_path=base.relative(previous['path']),
            prior_target_selected_record_sha256=previous['sha256'], request_log=[], network_requests=0, **hashes)
        base.immutable_json(checkpoint, record)
        validate_existing(checkpoint, hashes)
        recovered.append(paper_id)
        print(json.dumps(dict(paper_id=paper_id, source_paper_id=source_record['paper_id'],
                              pmcid=binding['pmcid'], original_snapshot=source['original_snapshot'],
                              checkpoint=base.relative(checkpoint))), flush=True)
    print(json.dumps(dict(new_recoveries=len(recovered), new_paper_ids=recovered,
                          existing_alias_checkpoints_verified=len(existing),
                          selected_verified_PMC_sources=sum(len(v) for v in donors.values()),
                          nonrecovery_reasons=dict(reasons), network_requests=0,
                          grading_or_metrics_read=False), indent=2), flush=True)


if __name__ == '__main__':
    main()
