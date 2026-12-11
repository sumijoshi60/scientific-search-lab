"""Record a manual AI identity audit of 15 malformed original PDF parses.

No network, relevance decisions, ranking reads, or previous checkpoint changes.
The exact 2020 UID, recorded PDF SHA/path and internal parse ID remain required.
Every title exception below was inspected together with author/section evidence.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

import recover_archived_texts as archive
import retrieve_sources as base

HERE = Path(__file__).resolve().parent
REVIEWS = {
    '2p9h20cw': ('Journal Pre-proof is a cover-page prefix; the complete original title follows exactly. Both extracted family names match the snapshot authors.', None),
    '9cg90zbo': ('The extracted title retains the distinctive subtitle What are the Important Questions?; all six original author family names match, with one extra RA token from malformed citation/initial extraction. Exact original UID and recorded PDF SHA bind the article.', None),
    'crva4iai': ('PDF title extraction is empty. The single full author Catherine M Will matches the original snapshot and the paired PMC parse with an exact title. The exact UID row binds both PMCID and PDF SHA.', None),
    'ecsa83kf': ('Removing only the literal Title: prefix yields the exact full title. All five authors match; extra abbreviated citation tokens are extraction artifacts. The available body is short and may be insufficient for judging.', None),
    'fa7fa10r': ('Journal Pre-proofs is a cover prefix and the complete original title is duplicated. All extracted family names match the original author list.', None),
    'fbljy3vw': ('The complete original title is repeated after Journal Pre-proof, followed by a declaration field. Four family names match; the Marie Eve Isner and Paul Michel Mertes names were split across first/last fields, explaining the extra Eve and Paul tokens.', None),
    'lz913pl9': ('The PDF title field holds the journal cover line rather than the article title. All five family names match and the exact original UID maps the PDF SHA and exact-title PMC companion to the same PMCID.', None),
    'pfklwion': ('The title field is empty, but the complete original title occurs in body_text/0. The Lo Priore surname and MDProf degree tokens explain malformed author entries; seven other family names match. The parsed body is visibly incomplete and must be judged conservatively.', None),
    'pmj0e38d': ('Removing only Journal Pre-proof yields the exact original title; all seven family names match the original snapshot.', None),
    's842i0og': ('The title field contains journal masthead text. The exact full original article title occurs in the body section heading, and all nine family names match.', None),
    's93gnfx7': ('The full original title precedes Keywords and corresponding-author fields in the contaminated title field. All six family names match the original snapshot.', None),
    'tf67rbnz': ('Title and authors are missing from the PDF metadata. The exact original title occurs as the body section heading, and the exact original UID row binds the PDF SHA to PMCID PMC7300712.', None),
    'un11s2mr': ('The title field holds journal/contact text. All ten family names match and the exact original UID/PMCID/PDF SHA binding identifies the article.', None),
    'v6nnnzhm': ('This is a multi-letter PDF page. Only original body paragraphs 6 through 10 belong to the exact Test, test, test! heading; paragraph 11 identifies J A Woodcock and the exact snapshot DOI. Other letters, all captions and unassigned references are excluded.', [6, 7, 8, 9, 10]),
    'y709xiff': ('The title field holds the journal cover line. The exact full original title appears in body_text/0 under Title of the Study, and Shakil Ahmed matches an original author.', None),
}


def main():
    inventory = {r['paper_id']: r for r in json.loads((HERE/'inventory.json').read_text())}
    targets = {r['paper_id']: r for r in json.loads((HERE/'cord_metadata_targets.json').read_text())}
    reviews = []
    for paper_id, (explanation, body_indices) in REVIEWS.items():
        checkpoint = HERE/'retrieval_records/archive'/f'{paper_id}.json'
        original = json.loads(checkpoint.read_text())
        assert original['status'] == 'ambiguous'
        candidates = [(l, p) for l, p in zip(original['request_log'], original['source_attempts'])
                      if p.get('parse_type') == 'PDF_parse']
        assert len(candidates) == 1
        log, proof = candidates[0]
        assert log['http_status'] == 200 and not log['error']
        raw_path = HERE/log['raw_path']
        assert base.digest(raw_path.read_bytes()) == log['raw_sha256']
        document = json.loads(raw_path.read_bytes())
        assert proof['identifier_path_binding'] and proof['original_title_matches_snapshot']
        assert proof['snapshot_title_verified'] and not proof['conflicting_original_identifier_types']
        assert set(proof['failure_reasons']) <= {'parse_metadata_title_not_normalized_exact', 'author_metadata_conflicts_or_is_malformed'}
        row_index = log['snapshot_row_index']
        row = targets[paper_id]['snapshot_rows'][row_index]
        assert row['cord_uid'] == paper_id
        assert base.norm(row['title']) == base.norm(inventory[paper_id]['title'])
        if paper_id == 'v6nnnzhm':
            assert all(base.norm(document['body_text'][i]['section']) == base.norm(row['title']) for i in body_indices)
            assert 'Woodcock' in document['body_text'][11]['section']
            assert row['doi'] in document['body_text'][11]['text']
        audit = dict(paper_id=paper_id, reviewer='AI source-identity audit, not relevance grading',
                     decision='identity_verified_with_documented_parse_metadata_exception',
                     explanation=explanation, original_checkpoint_sha256=base.digest(checkpoint.read_bytes()),
                     original_parse_metadata_title=document['metadata'].get('title', ''),
                     original_parse_authors=document['metadata'].get('authors', []),
                     expected_snapshot_authors=row.get('authors'), original_identity_proof=proof,
                     retained_body_indices=body_indices, raw_sha256=log['raw_sha256'])
        reviewed_proof = deepcopy(proof)
        reviewed_proof.update(identity_verified=True, manual_AI_identity_review=audit)
        parsed = archive.parse_document(document, row, reviewed_proof)
        parsed['extracted_metadata_title'] = parsed['title']
        parsed['title'] = inventory[paper_id]['title']
        parsed['title_canonicalization'] = 'Original snapshot metadata title, after explicit AI identity review'
        if body_indices is not None:
            retained = {'/body_text/'+str(i) for i in body_indices}
            parsed['blocks'] = [b for b in parsed['blocks'] if b['locator'] in retained]
            prose = '\n\n'.join(b['text'] for b in parsed['blocks'])
            count = len(re.findall(r'\w+', prose))
            parsed['completeness'].update(body_word_count=count, body_character_count=len(prose),
                substantive_body=count>=40 and len(prose)>=200,
                article_scope='Only explicitly bounded target letter; neighboring letters excluded',
                retained_original_body_indices=body_indices, table_count=0, missing_table_ids=[],
                table_caption_only_ids=[], figures=[])
        assert not parsed['version_risks'] and parsed['completeness']['substantive_body']
        content_sha = base.digest(base.json_bytes(parsed))
        parsed_path = HERE/'sources'/f'manual_archive_parsed_{content_sha}.json'
        base.immutable_json(parsed_path, parsed)
        record = deepcopy(original)
        record.update(status='accessible', null_reason=None, usable_for_judging=True,
            parsed_source_path=base.relative(parsed_path), source_body_path=base.relative(parsed_path),
            source_title=parsed['title'], source_identifiers=parsed['identifiers'],
            completeness=parsed['completeness'], versions=parsed['versions'],
            publication_history=parsed['publication_history'], licenses=parsed['licenses'],
            archive_identity_proof=reviewed_proof, manual_identity_review=audit,
            identity_resolution=dict(method='exact_original_UID_PDF_SHA_and_manually_corroborated_identity', identifiers=parsed['identifiers']),
            identity_corroboration=dict(original_title_verified_by_manual_snapshot_review=True,
                original_title_matches_canonical_snapshot_title=True, conflicting_identifier_types=[],
                identifier_overlap=[list(v) for v in sorted(base.tokens(parsed['identifiers']))],
                archive_UID_and_path_and_internal_ID_verified=True),
            provenance=dict(log, route='original_CORD19_snapshot_JSON_manual_identity_review',
                parsed_source_path=base.relative(parsed_path), parsed_sha256=content_sha,
                release=archive.RELEASE, original_archive_record_path=base.relative(checkpoint)))
        legacy = HERE/'retrieval_records/manual_identity'/f'{paper_id}.json'
        if legacy.exists():
            record['provenance_correction'] = dict(
                supersedes_record=base.relative(legacy),
                superseded_record_sha256=base.digest(legacy.read_bytes()),
                reason='PDF metadata identity was manually corroborated against the original snapshot; this is not a literal JATS title match. No body, evidence, or identity decision changed.')
        corrected = HERE/'retrieval_records/manual_identity_corrected'/f'{paper_id}.json'
        if corrected.exists():
            assert json.loads(corrected.read_text()) == record
        else:
            base.immutable_json(corrected, record)
        reviews.append(audit)
    base.immutable_json(HERE/'manual_archive_identity_review.json', reviews)
    print(json.dumps(dict(reviewed=len(reviews), network_requests=0, relevance_grades_written=0)))


if __name__ == '__main__':
    main()
