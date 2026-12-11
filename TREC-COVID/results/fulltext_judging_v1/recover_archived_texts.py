#!/usr/bin/env python3
"""Recover exact individual parse objects from the original CORD-19 release.

Uses only paths recorded in cord_metadata_targets.json for release 2020-07-16.
No archive/corpus download, grading, identifier guessing, or primary-record edits.
Current accessible primary records remain preferred. Every recovery has a
separate immutable retrieval_records/archive/<paper_id>.json checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler

import retrieve_sources as base

HERE = Path(__file__).resolve().parent
RELEASE = '2020-07-16'
S3_BASE = 'https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/' + RELEASE + '/'
META = HERE / 'metadata' / 'archive'
CHECKPOINTS = HERE / 'retrieval_records' / 'archive'
PMC_PATH = re.compile(r'^document_parses/pmc_json/(PMC\d+)\.xml\.json$')
PDF_PATH = re.compile(r'^document_parses/pdf_json/([a-f0-9]{40})\.json$')
BACK_SECTIONS = re.compile(r'^(?:references?|bibliography|acknowledg(?:e)?ments?|'
                           r'funding|author contributions?|conflicts? of interest|'
                           r'declarations? of interest|supplementary (?:material|data))\b', re.I)


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise URLError('Snapshot objects must resolve at their exact recorded HTTPS URL')


class Fetcher:
    def __init__(self, allowed_paths):
        self.allowed_paths = set(allowed_paths)
        self.last_request = 0
        self.not_before = 0
        self.opener = build_opener(NoRedirects())

    @staticmethod
    def retry_delay(headers):
        value = headers.get('Retry-After', '')
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(0, parsedate_to_datetime(value).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                return 2.0

    def get(self, path):
        if path not in self.allowed_paths or not (PMC_PATH.fullmatch(path) or PDF_PATH.fullmatch(path)):
            raise RuntimeError('Attempted a path not explicitly present in the verified snapshot metadata')
        url = S3_BASE + path
        cache = META / ('request_' + base.digest(url.encode()) + '.json')
        if cache.exists():
            log = json.loads(cache.read_text())
            if log.get('raw_path'):
                raw_path = HERE / log['raw_path']
                if not raw_path.exists() or base.digest(raw_path.read_bytes()) != log['raw_sha256']:
                    raise RuntimeError('Archive raw cache integrity failure: ' + str(raw_path))
            return log
        log = dict(requested_url=url, final_url=url, snapshot_path=path,
                   fetched_utc=base.utc(), http_status=None, raw_path=None,
                   raw_sha256=None, error=None, request_cache_path=base.relative(cache), attempts=[])
        raw = None
        for attempt in range(2):
            cooldown = self.not_before - time.time()
            if cooldown > 10:
                log['error'] = 'archive_Retry-After_cooldown; request_not_sent'
                break
            wait = max(cooldown, 0.25 - (time.monotonic() - self.last_request))
            if wait > 0:
                time.sleep(wait)
            self.last_request = time.monotonic()
            started, headers = base.utc(), {}
            log['http_status'] = None
            try:
                req = Request(url, headers={'User-Agent': 'TREC-COVID-original-snapshot-evidence/1.0',
                                           'Accept-Encoding': 'identity', 'Accept': 'application/json'})
                try:
                    response = self.opener.open(req, timeout=10)
                except HTTPError as error:
                    response = error
                with response:
                    log.update(http_status=response.code, final_url=response.geturl(),
                               content_type=response.headers.get('Content-Type'))
                    headers = dict(response.headers.items())
                    length = response.headers.get('Content-Length')
                    if length and int(length) > base.MAX_BYTES:
                        raise ValueError('response_exceeds_5MB_limit')
                    raw = response.read(base.MAX_BYTES + 1)
                    if len(raw) > base.MAX_BYTES:
                        raise ValueError('response_exceeds_5MB_limit')
                log['error'] = None if log['http_status'] == 200 else 'HTTP_' + str(log['http_status'])
            except Exception as exc:
                log['error'], raw = type(exc).__name__ + ': ' + str(exc), None
            detail = dict(started_utc=started, completed_utc=base.utc(),
                          http_status=log['http_status'], error=log['error'])
            log['attempts'].append(detail)
            if log['http_status'] not in {429, 500, 502, 503, 504}:
                break
            delay = self.retry_delay(headers)
            self.not_before = time.time() + delay
            detail['retry_after_seconds'] = delay
            if attempt == 1 or delay > 10:
                break
            if delay:
                time.sleep(delay)
        if raw is not None:
            sha = base.digest(raw)
            raw_path = HERE / 'sources' / ('archive_raw_' + sha + '.json')
            base.immutable_bytes(raw_path, raw)
            log.update(raw_path=base.relative(raw_path), raw_sha256=sha, response_bytes=len(raw))
        log['completed_utc'] = base.utc()
        base.immutable_json(cache, log)
        return log


def split_values(value):
    return [v.strip() for v in (value or '').split(';') if v.strip()]


def row_ids(row):
    return base.clean_ids({'pmcids': split_values(row.get('pmcid')),
                           'pmids': split_values(row.get('pubmed_id')),
                           'dois': split_values(row.get('doi'))})


def author_check(snapshot_authors, parsed_authors):
    expected = {base.norm(name.split(',')[0]) for name in split_values(snapshot_authors)}
    actual = {base.norm(a.get('last', '')) for a in parsed_authors if a.get('last')}
    expected.discard('')
    actual.discard('')
    overlap = expected & actual
    if not expected or not actual:
        status, verified = 'not_available_in_both_records', None
    else:
        verified = actual <= expected
        status = 'consistent' if verified else 'conflicting_or_malformed_author_metadata'
    return dict(status=status, verified=verified, snapshot_family_names=sorted(expected),
                parse_family_names=sorted(actual), matching_family_names=sorted(overlap))


def identity(target, inventory_row, row, path, document):
    pmc_match, pdf_match = PMC_PATH.fullmatch(path), PDF_PATH.fullmatch(path)
    internal = str(document.get('paper_id', '')).strip()
    metadata = document.get('metadata') or {}
    source_title = str(metadata.get('title', '')).strip()
    title_match = base.norm(source_title) == base.norm(inventory_row['title'])
    expected_ids = row_ids(row)
    originals = base.clean_ids(inventory_row['identifiers'])
    author = author_check(row.get('authors', ''), metadata.get('authors') or [])
    proof = dict(release=RELEASE, exact_cord_uid=target['paper_id'],
                 snapshot_row_cord_uid=row.get('cord_uid'), snapshot_row_title=row.get('title'),
                 snapshot_title_verified=target.get('title_verified') is True,
                 original_title_matches_snapshot=base.norm(row.get('title', '')) == base.norm(inventory_row['title']),
                 original_title_matches_parse_metadata=title_match, parse_metadata_title=source_title,
                 exact_recorded_snapshot_path=path, internal_paper_id=internal,
                 snapshot_identifiers=expected_ids, conflicting_original_identifier_types=base.conflicts(originals, expected_ids),
                 author_check=author, identifier_path_binding=False)
    if pmc_match:
        pmcid = pmc_match.group(1)
        proof['identifier_path_binding'] = (internal.upper() == pmcid and pmcid in expected_ids['pmcids'])
        proof['path_identifier'] = pmcid
        proof['parse_type'] = 'PMC_XML_parse'
    elif pdf_match:
        sha = pdf_match.group(1)
        proof['identifier_path_binding'] = internal.casefold() == sha and sha in split_values(row.get('sha'))
        proof['path_identifier'] = sha
        proof['parse_type'] = 'PDF_parse'
    failures = []
    if row.get('cord_uid') != target['paper_id'] or target['paper_id'] != inventory_row['paper_id']:
        failures.append('snapshot_UID_mismatch')
    if not proof['snapshot_title_verified'] or not proof['original_title_matches_snapshot']:
        failures.append('original_snapshot_title_not_exact')
    if not title_match:
        failures.append('parse_metadata_title_not_normalized_exact')
    if proof['conflicting_original_identifier_types']:
        failures.append('snapshot_identifiers_conflict_with_original')
    if not proof['identifier_path_binding']:
        failures.append('internal_paper_id_not_bound_to_snapshot_path_and_row')
    if author['verified'] is False:
        failures.append('author_metadata_conflicts_or_is_malformed')
    proof['identity_verified'] = not failures
    proof['failure_reasons'] = failures
    return proof


def parse_document(document, row, proof):
    blocks, excluded = [], []
    body = document.get('body_text') or []
    for index, paragraph in enumerate(body):
        value = str(paragraph.get('text') or '').strip()
        section = str(paragraph.get('section') or '').strip()
        if not value:
            continue
        if BACK_SECTIONS.match(section):
            excluded.append(dict(locator=f'/body_text/{index}', section=section))
            continue
        blocks.append(dict(locator=f'/body_text/{index}', kind='paragraph',
                           section_path=[section] if section else [], text=value,
                           cite_spans=paragraph.get('cite_spans') or [],
                           ref_spans=paragraph.get('ref_spans') or []))
    tables, figures, missing_tables = [], [], []
    ref_entries = document.get('ref_entries') or {}
    for key in sorted(ref_entries):
        entry = ref_entries[key]
        kind = str(entry.get('type') or '').casefold()
        value = str(entry.get('text') or '').strip()
        locator = '/ref_entries/' + key.replace('~', '~0').replace('/', '~1')
        if kind == 'table':
            tables.append(key)
            # The CORD parse schema generally preserves captions, not cell data.
            # Keep exact text but explicitly mark missing table cells for graders.
            missing_tables.append(key)
            if value:
                blocks.append(dict(locator=locator, kind='table_caption', source_id=key,
                                   section_path=['Table captions'], text=value,
                                   rows=[], table_content_available=False,
                                   raw_latex_present=bool(entry.get('latex'))))
        elif kind == 'figure':
            figures.append(dict(source_id=key, locator=locator, graphics_downloaded=False))
            if value:
                blocks.append(dict(locator=locator, kind='figure_caption', source_id=key,
                                   section_path=['Figure captions'], text=value))
    referenced = {span.get('ref_id') for paragraph in body for span in paragraph.get('ref_spans', [])
                  if span.get('ref_id')}
    missing_refs = sorted(referenced - set(ref_entries))
    prose = '\n\n'.join(b['text'] for b in blocks if b['kind'] == 'paragraph')
    abstract = '\n\n'.join(str(p.get('text') or '') for p in document.get('abstract', []))
    abstract_only = bool(prose and abstract and base.norm(prose) == base.norm(abstract))
    word_count = len(re.findall(r'\w+', prose))
    placeholder = bool(re.search(r'^(?:the )?(?:full text|article) (?:is )?available (?:only )?(?:as|in) (?:a )?pdf',
                                 prose, flags=re.I)) and word_count < 80
    sufficient = word_count >= 40 and len(prose) >= 200 and not abstract_only and not placeholder
    publication = str(row.get('publish_time') or '')
    year = re.search(r'\b(?:19|20)\d{2}\b', publication)
    version_risks = []
    if year and int(year.group()) > 2020:
        version_risks.append('snapshot_metadata_publication_after_2020')
    # Provenance is the exact original snapshot object, rather than a current
    # archive record's revision/dateModified. No new findings/version is inserted.
    return dict(schema_version=1, parse_status='article', route='original_CORD19_snapshot_JSON',
                title=proof['parse_metadata_title'], identifiers=row_ids(row),
                publication_history=[dict(context='publication', attributes={'source': 'original_CORD19_metadata'},
                                          year=year.group() if year else '', month='', day='', text=publication)],
                versions=[dict(attributes={'source': 'original_CORD19_release'}, value=RELEASE)],
                version_risks=version_risks, licenses=[dict(source='original_CORD19_metadata', value=row.get('license', ''))],
                permitted_open_access=row.get('license', '').casefold().startswith('cc-'),
                public_free_access=True, public_free_access_marker='public_individual_object_in_original_official_snapshot',
                archive_identity_proof=proof, blocks=blocks,
                completeness=dict(substantive_body=sufficient, has_body=bool(body),
                    body_word_count=word_count, body_character_count=len(prose),
                    abstract_only=abstract_only, placeholder_only=placeholder,
                    table_count=len(tables), missing_table_ids=sorted(set(missing_tables)),
                    table_caption_only_ids=tables, missing_referenced_object_ids=missing_refs,
                    figures=figures, figure_graphics_fetched=False, supplementary_files_fetched=False,
                    excluded_body_sections=excluded, bib_entry_count=len(document.get('bib_entries') or {}),
                    back_matter_paragraph_count=len(document.get('back_matter') or []),
                    evidence_excludes_bib_entries_and_back_matter=True,
                    source_is_machine_extracted_PMC_or_PDF_text=True))


def source_candidates(target, inventory_row):
    candidates = []
    for row_index, row in enumerate(target['snapshot_rows']):
        if row.get('cord_uid') != target['paper_id']:
            continue
        for key in ['pmc_json_files', 'pdf_json_files']:
            for path in split_values(row.get(key)):
                if PMC_PATH.fullmatch(path) or PDF_PATH.fullmatch(path):
                    candidates.append((0 if key == 'pmc_json_files' else 1, path, row_index, row))
    candidates.sort(key=lambda c: (c[0], c[1], c[2]))
    return candidates


def retrieve(target, inventory_row, fetcher, hashes):
    record = dict(schema_version=1, paper_id=target['paper_id'], original_title=inventory_row['title'],
                  original_identifiers=base.clean_ids(inventory_row['identifiers']),
                  status='unavailable', usable_for_judging=False,
                  null_reason='not_retrieved_via_original_snapshot_paths',
                  source_body_path=None, parsed_source_path=None, provenance=None,
                  started_utc=base.utc(), request_log=[], source_attempts=[], **hashes)
    seen_paths = set()
    for _, path, row_index, snapshot_row in source_candidates(target, inventory_row):
        # Reuse a network response across rows and aliases; row identity is still
        # checked separately and never merged into another corpus paper identity.
        if path in seen_paths:
            continue
        seen_paths.add(path)
        response = fetcher.get(path)
        record['request_log'].append(dict(snapshot_row_index=row_index, **response))
        if response.get('http_status') != 200 or response.get('error') or not response.get('raw_path'):
            continue
        try:
            document = json.loads((HERE / response['raw_path']).read_bytes())
        except (ValueError, TypeError) as exc:
            record['source_attempts'].append(dict(path=path, error='invalid_archive_JSON: ' + str(exc)))
            continue
        proof = identity(target, inventory_row, snapshot_row, path, document)
        proof['snapshot_row_index'] = row_index
        record['source_attempts'].append(proof)
        if not proof['identity_verified']:
            record.update(status='ambiguous', null_reason='original_snapshot_parse_identity_not_verified')
            continue
        parsed = parse_document(document, snapshot_row, proof)
        if parsed['version_risks']:
            record.update(status='ambiguous', null_reason='original_snapshot_version_not_verified')
            continue
        if not parsed['completeness']['substantive_body']:
            record.update(status='insufficientbody', null_reason='original_snapshot_has_no_substantive_body')
            continue
        # Snapshot row is part of the verified binding and may add identifiers;
        # therefore parsed objects are keyed by raw bytes AND that exact row.
        binding_sha = base.digest(base.json_bytes(dict(raw_sha256=response['raw_sha256'],
                                                       paper_id=target['paper_id'], row_index=row_index,
                                                       snapshot_row=snapshot_row)))
        parsed_path = HERE / 'sources' / ('archive_parsed_' + binding_sha + '.json')
        base.immutable_json(parsed_path, parsed)
        provenance = dict(response, parsed_source_path=base.relative(parsed_path),
                          parsed_sha256=base.digest(parsed_path.read_bytes()), route=parsed['route'],
                          release=RELEASE, snapshot_row_index=row_index, snapshot_path=path,
                          official_metadata_sha256=hashes['official_metadata_sha256'])
        record.update(status='accessible', null_reason=None, usable_for_judging=True,
                      parsed_source_path=base.relative(parsed_path), source_body_path=base.relative(parsed_path),
                      provenance=provenance, source_title=parsed['title'], source_identifiers=parsed['identifiers'],
                      completeness=parsed['completeness'], versions=parsed['versions'],
                      publication_history=parsed['publication_history'], licenses=parsed['licenses'],
                      archive_identity_proof=proof,
                      identity_resolution=dict(method='original_snapshot_exact_UID_title_internal_parse_ID',
                                               identifiers=parsed['identifiers']),
                      identity_corroboration=dict(original_title_matches_JATS=True,
                          original_title_matches_archive_metadata=True, conflicting_identifier_types=[],
                          identifier_overlap=[list(v) for v in sorted(base.tokens(parsed['identifiers']))],
                          archive_UID_and_path_and_internal_ID_verified=True))
        break
    record['completed_utc'] = base.utc()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Maximum new paper checkpoints; default all eligible targets.')
    parser.add_argument('--paper-id', action='append', help='Restrict to these IDs (repeatable).')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    inventory_data = (HERE / 'inventory.json').read_bytes()
    target_data = (HERE / 'cord_metadata_targets.json').read_bytes()
    inventory = {r['paper_id']: r for r in json.loads(inventory_data)}
    targets = json.loads(target_data)
    metadata_summary = json.loads((HERE / 'cord_metadata_summary.json').read_text())
    if metadata_summary['release'] != RELEASE or len(targets) != len(inventory):
        raise RuntimeError('Archive metadata release/count does not match the frozen inventory')
    hashes = dict(inventory_sha256=base.digest(inventory_data),
                  protocol_sha256=base.digest((HERE / 'protocol.json').read_bytes()),
                  cord_metadata_targets_sha256=base.digest(target_data),
                  official_metadata_sha256=metadata_summary['source_sha256'])
    allowed_paths = {path for target in targets for row in target['snapshot_rows']
                     for key in ['pmc_json_files', 'pdf_json_files']
                     for path in split_values(row.get(key))}
    fetcher = Fetcher(allowed_paths)
    META.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    wanted = set(args.paper_id or [])
    if wanted - set(inventory):
        parser.error('Unknown paper IDs')
    attempted, preferred, eligible = 0, [], []
    for target in targets:
        paper_id = target['paper_id']
        row = inventory[paper_id]
        if wanted and paper_id not in wanted:
            continue
        if not source_candidates(target, row):
            continue
        eligible.append(paper_id)
        primary_path = HERE / 'retrieval_records' / f'{paper_id}.json'
        if primary_path.exists() and json.loads(primary_path.read_text())['status'] == 'accessible':
            preferred.append(paper_id)
            continue
        checkpoint = CHECKPOINTS / f'{paper_id}.json'
        if checkpoint.exists():
            previous = json.loads(checkpoint.read_text())
            if any(previous[k] != v for k, v in hashes.items()):
                raise RuntimeError('Archive checkpoint belongs to another frozen binding')
            continue
        if args.limit is not None and attempted >= args.limit:
            continue
        record = retrieve(target, row, fetcher, hashes)
        base.immutable_json(checkpoint, record)
        attempted += 1
        print(json.dumps(dict(paper_id=paper_id, status=record['status'], reason=record['null_reason'],
                              body_words=record.get('completeness', {}).get('body_word_count'),
                              attempted_this_run=attempted)), flush=True)
    records = [json.loads(p.read_text()) for p in CHECKPOINTS.glob('*.json')]
    summary = dict(generated_utc=base.utc(), release=RELEASE, eligible_snapshot_paper_ids=len(eligible),
                   newly_checkpointed_this_run=attempted, currently_accessible_primary_preferred=len(preferred),
                   archive_records=len(records), status_counts=dict(Counter(r['status'] for r in records)),
                   unique_downloaded_objects=len(list(META.glob('request_*.json'))),
                   preferred_primary_paper_ids=preferred, paid_API_calls=0, grading_performed=False, **hashes)
    path = META / 'retrieval_summary.json'
    temp = path.with_suffix('.json.tmp')
    temp.write_bytes(base.json_bytes(summary))
    temp.replace(path)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
