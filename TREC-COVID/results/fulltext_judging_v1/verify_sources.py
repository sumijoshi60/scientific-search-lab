"""Final offline provenance and packet audit; no ranking or metric reads."""
from collections import Counter
import json
from pathlib import Path

import build_packets as packets
import retrieve_sources as base

HERE = Path(__file__).resolve().parent


def main():
    inventory = {r['paper_id']: r for r in packets.read(HERE/'inventory.json')}
    selected = packets.selected_records()
    assert set(selected) == set(inventory) and len(selected) == 424
    inventory_sha = packets.sha(HERE/'inventory.json')
    protocol_sha = packets.sha(HERE/'protocol.json')
    bindings = {r['paper_id']:r for r in packets.read(HERE/'evidence_sources.json')}
    accessible = {pid for pid,(r,_) in selected.items() if r['status']=='accessible'}
    assert set(bindings) == accessible
    sources, raw_files, retrieval_files = {}, {}, {}
    status_counts, route_counts, reason_counts = Counter(), Counter(), Counter()
    for pid, (record, record_path) in selected.items():
        assert record['paper_id'] == pid and record['original_title'] == inventory[pid]['title']
        assert record['inventory_sha256'] == inventory_sha and record['protocol_sha256'] == protocol_sha
        assert record['original_identifiers'] == base.clean_ids(inventory[pid]['identifiers'])
        status_counts[record['status']] += 1
        reason_counts[record.get('null_reason')] += 1
        retrieval_files[str(record_path.relative_to(HERE))] = packets.sha(record_path)
        if pid not in accessible:
            assert not record['usable_for_judging']
            continue
        assert record['usable_for_judging'] is True
        source_path = (HERE/record['parsed_source_path']).resolve()
        assert source_path.is_relative_to((HERE/'sources').resolve())
        source_sha = packets.sha(source_path)
        source = packets.read(source_path)
        provenance = record['provenance']
        assert source_sha == provenance['parsed_sha256']
        assert source['parse_status']=='article' and source['completeness']['substantive_body']
        assert not source['version_risks']
        assert base.norm(source['title']) == base.norm(inventory[pid]['title'])
        identity = record['identity_corroboration']
        assert not identity['conflicting_identifier_types']
        assert (identity.get('original_title_matches_JATS') is True or
                identity.get('original_title_verified_by_manual_snapshot_review') is True or
                identity.get('original_title_verified_by_snapshot_source_alias_binding') is True)
        if identity.get('original_title_verified_by_manual_snapshot_review'):
            assert record_path.parent.name == 'manual_identity_corrected'
            assert record.get('manual_identity_review') and 'original_title_matches_JATS' not in identity
            assert source.get('extracted_metadata_title') is not None
        if identity.get('original_title_verified_by_snapshot_source_alias_binding'):
            assert record_path.parent.name == 'source_aliases'
            assert 'original_title_matches_JATS' not in identity
            donor_path = HERE/record['selected_source_record_path']
            assert packets.sha(donor_path) == record['selected_source_record_sha256']
            donor = packets.read(donor_path)
            assert donor['status']=='accessible' and donor['usable_for_judging'] is True
            assert donor['parsed_source_path'] == record['parsed_source_path']
            assert donor['provenance']['parsed_sha256'] == source_sha
            proof = record['source_alias_binding']
            assert proof['target_paper_id']==pid and proof['source_paper_id']==donor['paper_id']
            assert not proof['transitive_source_aliases_used'] and proof['source_body_bytes_reused_unchanged']
            assert source['identifiers']['pmcids'] == [proof['actual_parsed_source_PMCID']]
            supplement_path = HERE/record['snapshot_supplement_path']
            assert packets.sha(supplement_path) == record['snapshot_supplement_sha256']
            supplement = packets.read(supplement_path)['papers'][pid]
            assert supplement['status']=='supported' and not supplement['conflicts']
            assert supplement['direct_pmcids'] == source['identifiers']['pmcids']
        assert base.tokens(source['identifiers']) & base.tokens(record['identity_resolution']['identifiers'])
        assert source['blocks'] and len({b['locator']for b in source['blocks']})==len(source['blocks'])
        assert all(b['text'].strip() for b in source['blocks'])
        raw_path = (HERE/provenance['raw_path']).resolve()
        assert raw_path.is_relative_to((HERE/'sources').resolve())
        assert packets.sha(raw_path) == provenance['raw_sha256']
        raw_files[str(raw_path.relative_to(HERE))] = provenance['raw_sha256']
        sources[str(source_path.relative_to(HERE))] = source_sha
        binding = bindings[pid]
        assert binding['identity_verified'] and binding['version_verified']
        assert (packets.BASE/binding['source_path']).resolve() == source_path
        assert binding['source_sha256'] == source_sha
        assert (packets.BASE/binding['retrieval_record_path']).resolve() == record_path.resolve()
        assert binding['retrieval_record_sha256'] == packets.sha(record_path)
        assert binding['source_url'] == provenance['final_url']
        route_counts[provenance['route']] += 1
    assert sum(status_counts.values()) == 424
    assert sum(r['pair_count'] for r in inventory.values()) == 578
    mapped = packets.read(HERE/'private_packet_mapping.json')
    mapped_pairs = [(pair['query_id'],pair['paper_id'])for m in mapped for pair in m['pairs']]
    expected_pairs = [(pair['query_id'],pid)for pid in accessible for pair in inventory[pid]['eligible_pairs']]
    assert len(mapped_pairs)==len(set(mapped_pairs)) and set(mapped_pairs)==set(expected_pairs)
    independent = packets.read(HERE/'independent_identity_audit.json')
    result = dict(status='passed', inventory_papers=424, eligible_pairs=578,
        selected_status_counts=dict(status_counts), accessible_paper_ids=len(accessible),
        selected_accessible_routes=dict(route_counts), supported_pairs=len(mapped_pairs),
        masked_source_packets=len(mapped), unique_verified_parsed_sources=len(sources),
        unique_verified_raw_sources=len(raw_files),
        all_selected_original_titles_and_identifiers_preserved=True,
        all_accessible_raw_and_parsed_hashes_verified=True,
        all_source_identities_versions_and_bindings_checked=True,
        manual_identity_audit_path='independent_identity_audit.json',
        manual_identity_audit_sha256=packets.sha(HERE/'independent_identity_audit.json'),
        selected_unresolved_reason_counts={k:v for k,v in reason_counts.items() if k},
        retrieval_records_sha256=retrieval_files, raw_sources_sha256=raw_files,
        parsed_sources_sha256=sources, network_calls=0, ranking_or_metric_data_read=False)
    packets.write(HERE/'final_source_verification.json', result)
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},indent=2))


if __name__=='__main__':
    main()
