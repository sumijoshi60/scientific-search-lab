#!/usr/bin/env python3
"""Retrieve verified, free primary XML for the frozen null-only inventory.

No grading is performed. Checkpoints and request caches are immutable; rerunning
only attempts papers without a retrieval_records/<paper_id>.json checkpoint.
Uses Python's standard library, with no API keys or third-party dependencies.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
MAX_BYTES = 5 * 1024 * 1024
TIMEOUT_SECONDS = 10
MIN_REQUEST_INTERVAL = 0.55  # All requests sequential; stricter than NCBI's <=2/s.
MAX_RETRY_WAIT = 30
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
OAI = 'https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/'
ALLOWED_HOSTS = {'www.ebi.ac.uk', 'www.europepmc.org', 'europepmc.org',
                 'pmc.ncbi.nlm.nih.gov', 'www.ncbi.nlm.nih.gov'}
ID_TYPES = ('pmcids', 'pmids', 'dois')
TRANSIENT = {429, 500, 502, 503, 504}
EXCLUDED = {'back', 'ref-list', 'fn-group', 'ack', 'app-group',
            'supplementary-material', 'permissions'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def norm(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', value or '').casefold()
                   if c.isalnum())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def immutable_bytes(path, data):
    """Exclusive creation; an existing different object is a hard integrity error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.retrieval-', delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise RuntimeError(f'Immutable file differs: {path}')
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def immutable_json(path, value):
    immutable_bytes(path, json_bytes(value))


def relative(path):
    return str(path.relative_to(HERE))


def clean_ids(value=None):
    value = value or {}
    out = {k: set() for k in ID_TYPES}
    for key in ID_TYPES:
        for item in value.get(key, []):
            item = str(item).strip()
            if key == 'pmcids':
                item = item.upper().split('.')[0]
                if item.isdigit():
                    item = 'PMC' + item
                if not re.fullmatch(r'PMC\d+', item):
                    continue
            elif key == 'pmids':
                if not item.isdigit():
                    continue
            else:
                item = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', item,
                              flags=re.I).casefold().rstrip(' .,;)')
                if not re.match(r'^10\.\d{4,9}/\S+$', item):
                    continue
            out[key].add(item)
    return {k: sorted(v) for k, v in out.items()}


def tokens(ids):
    return {(k, v) for k in ID_TYPES for v in ids.get(k, [])}


def conflicts(a, b):
    return [k for k in ID_TYPES if a.get(k) and b.get(k)
            and not set(a[k]).intersection(b[k])]


def merge_ids(*values):
    return clean_ids({k: sorted({x for v in values for x in v.get(k, [])})
                      for k in ID_TYPES})


def specific_title(title):
    return len(title.strip()) >= 25 and len(re.findall(r'\w+', title)) >= 4


def text(element):
    return ' '.join(''.join(element.itertext()).split()) if element is not None else ''


def child_path(parent_path, element, index):
    return f'{parent_path}/{element.tag}[{index}]'


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != 'https' or parsed.hostname not in ALLOWED_HOSTS:
            raise URLError('Redirect outside the permitted official HTTPS hosts')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Fetcher:
    """Content-addressed raw responses and URL-addressed immutable request logs."""
    def __init__(self, request_gate=None):
        self.last_request = 0.0
        self.host_not_before = {}
        self.opener = build_opener(OfficialRedirects())
        self.request_gate = request_gate

    @staticmethod
    def retry_delay(headers):
        value = headers.get('Retry-After', '')
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                return 2.0

    def get(self, url, purpose='metadata'):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError('Only configured official HTTPS endpoints are permitted')
        key = digest(url.encode('utf-8'))
        log_path = HERE / 'metadata' / f'request_{key}.json'
        if log_path.exists():
            log = json.loads(log_path.read_text())
            raw = HERE / log['raw_path'] if log.get('raw_path') else None
            if raw and (not raw.exists() or digest(raw.read_bytes()) != log['raw_sha256']):
                raise RuntimeError(f'Corrupt immutable response cache: {log_path}')
            return log
        host = parsed.hostname
        attempts = []
        raw_body = None
        final_url = url
        status = None
        content_type = None
        error = None
        for attempt_index in range(2):
            status = None
            cooldown = self.host_not_before.get(host, 0) - time.time()
            if cooldown > MAX_RETRY_WAIT:
                error = 'host_retry_after_cooldown; request not sent'
                break
            wait = max(cooldown, MIN_REQUEST_INTERVAL - (time.monotonic() - self.last_request))
            if wait > 0:
                time.sleep(wait)
            started = utc()
            self.last_request = time.monotonic()
            headers = {}
            try:
                request = Request(url, headers={
                    'User-Agent': 'TREC-COVID-null-only-primary-fulltext-research/1.0',
                    'Accept': 'application/xml, application/json;q=0.9',
                    'Accept-Encoding': 'identity'})
                try:
                    if self.request_gate is not None:
                        self.request_gate.start()
                        started = utc()
                    response = self.opener.open(request, timeout=TIMEOUT_SECONDS)
                except HTTPError as http_error:
                    response = http_error
                with response:
                    status = response.code
                    final_url = response.geturl()
                    headers = dict(response.headers.items())
                    if self.request_gate is not None and status in TRANSIENT:
                        retry_after = response.headers.get('Retry-After')
                        if retry_after is not None:
                            headers['Retry-After'] = retry_after
                        self.request_gate.defer(self.retry_delay(headers))
                    content_type = response.headers.get('Content-Type')
                    length = response.headers.get('Content-Length')
                    if length and int(length) > MAX_BYTES:
                        raise ValueError('response_exceeds_5MB_limit')
                    parts, size = [], 0
                    while True:
                        chunk = response.read(min(65536, MAX_BYTES + 1 - size))
                        if not chunk:
                            break
                        parts.append(chunk)
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise ValueError('response_exceeds_5MB_limit')
                    raw_body = b''.join(parts)
                error = None if status == 200 else f'HTTP_{status}'
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                raw_body = None
            attempt = dict(started_utc=started, completed_utc=utc(), http_status=status,
                           error=error, final_url=final_url, response_bytes=len(raw_body or b''))
            attempts.append(attempt)
            # A single retry only for explicit transient HTTP responses. Never retry
            # DNS/size/parser errors or use another endpoint to evade a 429.
            if status not in TRANSIENT:
                break
            delay = self.retry_delay(headers)
            self.host_not_before[host] = time.time() + delay
            attempt['retry_after_seconds'] = delay
            if attempt_index == 1:
                break
            if delay > MAX_RETRY_WAIT:
                attempt['retry_skipped'] = 'Retry-After exceeds bounded automatic wait'
                break
            if delay > 0:
                time.sleep(delay)
        raw_path = None
        raw_sha = None
        if raw_body is not None:
            raw_sha = digest(raw_body)
            extension = 'xml' if purpose == 'source' else 'json'
            folder = 'sources' if purpose == 'source' else 'metadata'
            raw_path = HERE / folder / f'raw_{raw_sha}.{extension}'
            immutable_bytes(raw_path, raw_body)
        log = dict(schema_version=1, requested_url=url, final_url=final_url,
                   fetched_utc=utc(), http_status=status, content_type=content_type,
                   raw_path=relative(raw_path) if raw_path else None,
                   raw_sha256=raw_sha, response_bytes=len(raw_body or b''),
                   error=error, attempts=attempts, request_cache_path=relative(log_path))
        immutable_json(log_path, log)
        return log


def core_ids(item):
    values = {k: [] for k in ID_TYPES}
    if item.get('pmcid'):
        values['pmcids'].append(item['pmcid'])
    if item.get('pmid'):
        values['pmids'].append(item['pmid'])
    if item.get('doi'):
        values['dois'].append(item['doi'])
    if item.get('source') == 'MED' and str(item.get('id', '')).isdigit():
        values['pmids'].append(str(item['id']))
    if item.get('source') == 'PMC' and str(item.get('id', '')).upper().startswith('PMC'):
        values['pmcids'].append(item['id'])
    return clean_ids(values)


def search(fetcher, query, steps):
    url = EPMC + 'search?' + urlencode(dict(query=query, format='json',
                                           resultType='core', pageSize=100))
    response = fetcher.get(url)
    step = dict(kind='EuropePMC_core_discovery', query=query, **response)
    steps.append(step)
    if response['http_status'] != 200 or response['error']:
        return None
    try:
        data = json.loads((HERE / response['raw_path']).read_bytes())
        step['hit_count'] = data.get('hitCount', 0)
        return data
    except (ValueError, TypeError) as exc:
        step['parse_error'] = str(exc)
        return None


def unique_results(items):
    """Coalesce duplicate MED/PMC records only when connected by shared IDs."""
    groups = []
    for item in items:
        identifiers = core_ids(item)
        if not tokens(identifiers):
            continue
        touches = [g for g in groups if tokens(g['identifiers']) & tokens(identifiers)]
        if not touches:
            groups.append(dict(identifiers=identifiers, items=[item]))
            continue
        group = touches[0]
        group['identifiers'] = merge_ids(group['identifiers'], identifiers)
        group['items'].append(item)
        for other in touches[1:]:
            group['identifiers'] = merge_ids(group['identifiers'], other['identifiers'])
            group['items'].extend(other['items'])
            groups.remove(other)
    return groups


def resolve(row, fetcher, steps):
    own = clean_ids(row['identifiers'])
    expected = own
    method = 'original_identifiers'
    aliases = []
    if any(len(own[k]) > 1 for k in ID_TYPES):
        return dict(status='ambiguous', reason='conflicting_original_identifiers')
    if not tokens(own):
        if not specific_title(row['title']):
            return dict(status='ambiguous', reason='generic_title_without_original_identifiers')
        candidates = [c for c in row.get('local_title_candidates', [])
                      if norm(c['title']) == norm(row['title']) and tokens(clean_ids(c['identifiers']))]
        if candidates:
            candidate_ids = [clean_ids(c['identifiers']) for c in candidates]
            merged = merge_ids(*candidate_ids)
            if any(len(merged[k]) > 1 for k in ID_TYPES):
                return dict(status='ambiguous', reason='conflicting_specific_local_alias_identifiers')
            connected = tokens(candidate_ids[0])
            remaining = candidate_ids[1:]
            while remaining:
                attached = [v for v in remaining if tokens(v) & connected]
                if not attached:
                    return dict(status='ambiguous', reason='disconnected_specific_local_alias_identifiers')
                for v in attached:
                    connected |= tokens(v)
                    remaining.remove(v)
            expected, aliases = merged, [c['paper_id'] for c in candidates]
            method = 'specific_exact_local_title_alias'
        else:
            query_title = row['title'].replace('\\', '\\\\').replace('"', '\\"')
            data = search(fetcher, f'TITLE:"{query_title}" AND SRC:MED', steps)
            if data is None:
                return dict(status='unavailable', reason='exact_title_discovery_request_failed')
            items = data.get('resultList', {}).get('result', [])
            if data.get('hitCount', 0) > len(items):
                return dict(status='ambiguous', reason='title_discovery_truncated')
            groups = unique_results([x for x in items if norm(x.get('title', '')) == norm(row['title'])])
            if len(groups) != 1 or any(len(groups[0]['identifiers'][k]) > 1 for k in ID_TYPES):
                return dict(status='ambiguous' if groups else 'unavailable',
                            reason='exact_title_not_unique' if groups else 'no_normalized_exact_title_match')
            group = groups[0]
            expected = group['identifiers']
            method = 'specific_exact_remote_title'
            if not expected['pmcids']:
                return dict(status='unavailable', reason='exact_title_match_has_no_PMC_fulltext',
                            identifiers=expected, discovery_metadata=group['items'])
            return dict(status='resolved', identifiers=expected, method=method,
                        alias_paper_ids=aliases, discovery_metadata=group['items'])
    if expected['pmcids']:
        return dict(status='resolved', identifiers=expected, method=method,
                    alias_paper_ids=aliases, discovery_metadata=[])
    # Prefer PMID, then DOI. A hit must agree with every original identifier type
    # present in both records, even if the index has an alternative article title.
    selected_metadata = []
    for kind, values in [('pmids', expected['pmids']), ('dois', expected['dois'])]:
        for identifier in values:
            query = (f'EXT_ID:{identifier} AND SRC:MED' if kind == 'pmids'
                     else 'DOI:"' + identifier.replace('"', '\\"') + '"')
            data = search(fetcher, query, steps)
            if data is None:
                # An unresolved 429/cooldown is not evaded using another route.
                if steps[-1].get('http_status') == 429 or 'cooldown' in (steps[-1].get('error') or ''):
                    return dict(status='unavailable', reason='discovery_rate_limited')
                continue
            items = data.get('resultList', {}).get('result', [])
            if data.get('hitCount', 0) > len(items):
                return dict(status='ambiguous', reason='identifier_discovery_truncated')
            groups = unique_results([x for x in items if identifier in core_ids(x)[kind]])
            if len(groups) > 1:
                return dict(status='ambiguous', reason='identifier_discovery_not_unique')
            if not groups:
                continue
            group = groups[0]
            if conflicts(expected, group['identifiers']) or any(
                    len(group['identifiers'][k]) > 1 for k in ID_TYPES):
                return dict(status='ambiguous', reason='discovery_identifiers_conflict_with_original')
            selected_metadata.extend(group['items'])
            combined = merge_ids(expected, group['identifiers'])
            if combined['pmcids']:
                return dict(status='resolved', identifiers=combined, method=method,
                            alias_paper_ids=aliases, discovery_metadata=selected_metadata)
    return dict(status='unavailable', reason='not_retrieved_via_attempted_official_PMC_routes',
                identifiers=expected, method=method, alias_paper_ids=aliases,
                discovery_metadata=selected_metadata)


def date_info(element, context):
    parts = {k: text(element.find(k)) for k in ['year', 'month', 'day']}
    return dict(context=context, attributes=dict(element.attrib), **parts, text=text(element))


def parse_source(raw, route):
    root = ET.fromstring(raw)
    for e in root.iter():
        e.tag = e.tag.rsplit('}', 1)[-1]
    oai_errors = [dict(code=e.get('code'), text=text(e)) for e in root.findall('.//error')]
    article = root if root.tag == 'article' else root.find('.//article')
    if article is None:
        return dict(schema_version=1, parse_status='no_article', oai_errors=oai_errors)
    article_meta = article.find('.//article-meta')
    if article_meta is None:
        article_meta = article
    raw_ids = [dict(type=e.get('pub-id-type'), value=text(e))
               for e in article_meta.findall('./article-id')]
    identifiers = clean_ids({
        'pmcids': [e['value'] for e in raw_ids if e['type'] in {'pmcid', 'pmc'}],
        'pmids': [e['value'] for e in raw_ids if e['type'] == 'pmid'],
        'dois': [e['value'] for e in raw_ids if e['type'] == 'doi']})
    versions = [dict(attributes=dict(e.attrib), value=text(e))
                for e in article_meta.findall('./article-version')]
    versions.extend(dict(attributes={'pub-id-type': e['type']}, value=e['value'])
                    for e in raw_ids if e['type'] == 'pmcid-ver')
    publication_history = [date_info(e, 'publication') for e in article_meta.findall('./pub-date')]
    history = article_meta.find('history')
    if history is not None:
        publication_history += [date_info(e, 'history') for e in history.findall('./date')]
    administrative_dates = [date_info(e, 'archive_processing')
                            for e in article.findall('./processing-meta//date')]
    custom = {text(e.find('meta-name')): text(e.find('meta-value'))
              for e in article_meta.findall('.//custom-meta')}
    licenses = [dict(attributes=dict(e.attrib), text=text(e),
                     xml=ET.tostring(e, encoding='unicode'))
                for e in article_meta.findall('.//license')]
    oai_sets = [text(e) for e in root.findall('.//header/setSpec')]
    permitted_oa = bool(licenses or 'pmc-open' in oai_sets or
                        custom.get('pmc-prop-open-access') == 'yes')
    body = article.find('body')
    blocks, tables, missing_tables, figures, supplements = [], [], [], [], []
    excluded_counts = Counter()
    section_labels = {}

    def walk(element, path, section_path):
        if element.tag in EXCLUDED:
            excluded_counts[element.tag] += 1
            return
        if element.tag == 'sec':
            heading = text(element.find('title'))
            label = heading or element.get('id') or path.rsplit('/', 1)[-1]
            section_path = section_path + [label]
            section_labels[path] = label
        if element.tag == 'table-wrap':
            table_id = element.get('id')
            table_elements = list(element.iter('table'))
            rows = []
            for table in table_elements:
                for tr in table.iter('tr'):
                    cells = [text(cell) for cell in tr if cell.tag in {'td', 'th'}]
                    if cells:
                        rows.append(cells)
            caption = text(element.find('caption'))
            label = text(element.find('label'))
            value = '\n'.join([v for v in [label, caption] if v] +
                              [' | '.join(row) for row in rows])
            if table_id:
                tables.append(table_id)
            if not rows:
                missing_tables.append(table_id or path)
            if value:
                blocks.append(dict(locator=path, kind='table', source_id=table_id,
                                   section_path=section_path, text=value, rows=rows,
                                   table_content_available=bool(rows)))
            return
        if element.tag == 'fig':
            graphics = [dict(g.attrib) for g in element.iter('graphic')]
            figures.append(dict(locator=path, source_id=element.get('id'),
                                graphic_references=graphics, graphics_downloaded=False))
            caption = text(element.find('caption'))
            if caption:
                blocks.append(dict(locator=path + '/caption[1]', kind='figure_caption',
                                   source_id=element.get('id'), section_path=section_path,
                                   text=caption))
            return
        if element.tag == 'p':
            # Block-level XML can be embedded inside a paragraph; preserve the
            # paragraph's mixed prose while emitting its table/figure separately.
            values = []
            def inline(node):
                if node.text:
                    values.append(node.text)
                for child in node:
                    if child.tag not in EXCLUDED | {'table-wrap', 'fig'}:
                        inline(child)
                    if child.tail:
                        values.append(child.tail)
            inline(element)
            value = ' '.join(''.join(values).split())
            if value:
                blocks.append(dict(locator=path, kind='paragraph', source_id=element.get('id'),
                                   section_path=section_path, text=value))
            counts = Counter()
            for child in element:
                counts[child.tag] += 1
                if child.tag in {'table-wrap', 'fig'}:
                    walk(child, child_path(path, child, counts[child.tag]), section_path)
            return
        if element.tag == 'disp-formula' or (element.tag == 'list-item' and
                not any(x.tag in {'p', 'table-wrap', 'fig'} for x in element.iter() if x is not element)):
            value = text(element)
            if value:
                blocks.append(dict(locator=path, kind=element.tag.replace('-', '_'),
                                   source_id=element.get('id'), section_path=section_path, text=value))
            return
        counts = Counter()
        for child in element:
            counts[child.tag] += 1
            if child.tag not in {'title', 'label'}:
                walk(child, child_path(path, child, counts[child.tag]), section_path)

    if body is not None:
        walk(body, '/article/body', [])
    for e in article.iter('supplementary-material'):
        supplements.append(dict(source_id=e.get('id'), attributes=dict(e.attrib),
                                title=text(e.find('label')), text=text(e), downloaded=False))
    referenced_tables = {rid for x in (body.iter('xref') if body is not None else [])
                         if x.get('ref-type') == 'table' for rid in x.get('rid', '').split()}
    missing_tables.extend(sorted(referenced_tables - set(tables)))
    body_text = '\n\n'.join(b['text'] for b in blocks if b['kind'] != 'figure_caption')
    prose = '\n\n'.join(b['text'] for b in blocks if b['kind'] in {'paragraph', 'list_item'})
    abstract_texts = [text(e) for e in article_meta.findall('./abstract')]
    abstract_only = bool(body_text and any(norm(body_text) == norm(a) for a in abstract_texts if a))
    words = len(re.findall(r'\w+', prose))
    placeholder = bool(re.search(r'^(?:the )?(?:full text|article) (?:is )?available (?:only )?(?:as|in) (?:a )?pdf',
                                 prose, flags=re.I)) and words < 80
    sufficient = body is not None and words >= 40 and len(prose) >= 200 and not abstract_only and not placeholder
    version_risks = []
    for version in versions:
        attrs = version['attributes']
        value = version['value']
        if attrs.get('article-version-type') == 'pmc-version':
            match = re.search(r'\d+', value)
            if match and int(match.group()) > 1:
                version_risks.append('explicit_PMC_version_greater_than_1')
        if attrs.get('pub-id-type') == 'pmcid-ver':
            match = re.search(r'\.(\d+)$', value)
            if match and int(match.group(1)) > 1:
                version_risks.append('versioned_PMC_identifier_greater_than_1')
    publication_years = [int(d['year']) for d in publication_history
                         if d['context'] == 'publication' and d['year'].isdigit()]
    if publication_years and min(publication_years) > 2020:
        version_risks.append('earliest_JATS_publication_after_2020')
    for event in publication_history:
        date_type = event['attributes'].get('date-type', '').casefold()
        if event['context'] == 'history' and event['year'].isdigit() and int(event['year']) > 2020 and any(
                word in date_type for word in ['revis', 'updat', 'correct', 'retract']):
            version_risks.append('explicit_post_2020_revision_history')
    return dict(schema_version=1, parse_status='article', route=route,
                title=text(article_meta.find('.//article-title')),
                identifiers=identifiers, raw_article_ids=raw_ids,
                article_attributes=dict(article.attrib), versions=versions,
                publication_history=publication_history,
                archive_administrative_dates=administrative_dates,
                oai_header=dict(identifier=text(root.find('.//header/identifier')),
                                datestamp=text(root.find('.//header/datestamp')), sets=oai_sets),
                oai_response_date=text(root.find('./responseDate')),
                licenses=licenses, permitted_open_access=permitted_oa,
                custom_metadata=custom, version_risks=sorted(set(version_risks)),
                abstract_metadata=abstract_texts, blocks=blocks, sections=section_labels,
                completeness=dict(has_body=body is not None, body_word_count=words,
                                  body_character_count=len(body_text), prose_character_count=len(prose),
                                  substantive_body=sufficient, abstract_only=abstract_only,
                                  placeholder_only=placeholder, table_count=len(tables),
                                  missing_table_ids=sorted(set(missing_tables)),
                                  figures=figures, supplements=supplements,
                                  excluded_body_elements=dict(excluded_counts),
                                  back_reference_count=len(article.findall('./back//ref')),
                                  figure_graphics_fetched=False, supplementary_files_fetched=False,
                                  evidence_excludes_references_and_backmatter=True),
                backmatter_metadata=[dict(tag=e.tag, source_id=e.get('id'), title=text(e.find('title')))
                                     for e in article.findall('./back/*')])


def source_for_pmcid(pmcid, fetcher, steps):
    number = pmcid.removeprefix('PMC')
    routes = [('PMC_OAI', OAI + '?' + urlencode(dict(
        verb='GetRecord', identifier='oai:pubmedcentral.nih.gov:' + number, metadataPrefix='pmc'))),
              ('EuropePMC_fullTextXML', EPMC + pmcid + '/fullTextXML')]
    fallback_source = None
    for route, url in routes:
        response = fetcher.get(url, purpose='source')
        steps.append(dict(kind=route, **response))
        if response['http_status'] != 200 or response['error']:
            if response['http_status'] == 429 or 'cooldown' in (response['error'] or ''):
                return None
            continue
        raw = (HERE / response['raw_path']).read_bytes()
        parsed_path = HERE / 'sources' / f'parsed_{response["raw_sha256"]}.json'
        try:
            if parsed_path.exists():
                parsed = json.loads(parsed_path.read_text())
            else:
                parsed = parse_source(raw, route)
                immutable_json(parsed_path, parsed)
        except (ET.ParseError, ValueError) as exc:
            steps[-1]['parse_error'] = str(exc)
            continue
        provenance = dict(response, parsed_source_path=relative(parsed_path),
                          parsed_sha256=digest(parsed_path.read_bytes()), route=route)
        if parsed.get('parse_status') != 'article':
            steps[-1]['source_errors'] = parsed.get('oai_errors', [])
            continue
        candidate = dict(parsed=parsed, provenance=provenance)
        # Never hide a known later version by falling back to an endpoint whose
        # XML happens to omit version information.
        if parsed['version_risks']:
            return candidate
        if not parsed['permitted_open_access']:
            steps[-1]['source_error'] = 'no_open_access_permission_marker'
            fallback_source = candidate
            continue
        if parsed['completeness']['substantive_body']:
            return candidate
        fallback_source = candidate
    return fallback_source


def publisher_candidates(row, resolution):
    """Discovery hints only: no publisher requests or claims of availability."""
    found = []
    identifiers = merge_ids(clean_ids(row['identifiers']), resolution.get('identifiers', {}))
    for doi in identifiers['dois']:
        found.append(dict(url='https://doi.org/' + doi, origin='exact_DOI_redirect',
                          availability='not_checked'))
    for item in resolution.get('discovery_metadata', []):
        for link in item.get('fullTextUrlList', {}).get('fullTextUrl', []):
            if link.get('url'):
                found.append(dict(link, origin='EuropePMC_fullTextUrlList'))
    for url in row.get('original_metadata', {}).get('url', '').split(';'):
        url = url.strip()
        if url.startswith(('https://', 'http://')):
            found.append(dict(url=url, origin='original_corpus_metadata', availability='not_checked'))
    unique = {}
    for item in found:
        key = (item['url'], item['origin'])
        unique[key] = item
    return list(unique.values())


def retrieve(row, fetcher, inventory_sha, protocol_sha):
    started = utc()
    steps = []
    resolution = resolve(row, fetcher, steps)
    record = dict(schema_version=1, paper_id=row['paper_id'], original_title=row['title'],
                  original_identifiers=clean_ids(row['identifiers']), started_utc=started,
                  inventory_sha256=inventory_sha, protocol_sha256=protocol_sha,
                  identity_resolution=resolution, request_log=steps,
                  publisher_fallback_candidates=publisher_candidates(row, resolution),
                  status=resolution['status'], usable_for_judging=False,
                  source_body_path=None, parsed_source_path=None, provenance=None)
    if resolution['status'] != 'resolved':
        record['null_reason'] = resolution['reason']
        record['completed_utc'] = utc()
        return record
    identifiers = resolution['identifiers']
    if len(identifiers['pmcids']) != 1:
        record.update(status='ambiguous', null_reason='multiple_or_missing_resolved_PMC_identifiers', completed_utc=utc())
        return record
    source = source_for_pmcid(identifiers['pmcids'][0], fetcher, steps)
    if source is None:
        record.update(status='unavailable', null_reason='official_fulltext_unavailable_or_request_failed', completed_utc=utc())
        return record
    parsed, provenance = source['parsed'], source['provenance']
    record.update(source_body_path=provenance['parsed_source_path'],
                  parsed_source_path=provenance['parsed_source_path'], provenance=provenance,
                  source_identifiers=parsed['identifiers'], source_title=parsed['title'],
                  completeness=parsed['completeness'], versions=parsed['versions'],
                  publication_history=parsed['publication_history'], licenses=parsed['licenses'])
    overlap = tokens(identifiers) & tokens(parsed['identifiers'])
    mismatch = conflicts(identifiers, parsed['identifiers'])
    title_matches = norm(row['title']) == norm(parsed['title'])
    indexed_titles = sorted({m.get('title', '') for m in resolution.get('discovery_metadata', [])})
    record['identity_corroboration'] = dict(
        identifier_overlap=[list(x) for x in sorted(overlap)], conflicting_identifier_types=mismatch,
        original_title_matches_JATS=title_matches, indexed_titles=indexed_titles,
        indexed_title_differs_from_JATS=any(norm(t) != norm(parsed['title']) for t in indexed_titles))
    if not overlap or mismatch or not title_matches:
        record.update(status='ambiguous', null_reason='final_JATS_identifier_or_original_title_mismatch')
    elif parsed['version_risks']:
        record.update(status='ambiguous', null_reason='known_or_suspected_later_version',
                      version_risks=parsed['version_risks'])
    elif not parsed['permitted_open_access']:
        record.update(status='unavailable', null_reason='fulltext_has_no_verified_open_access_marker')
    elif not parsed['completeness']['substantive_body']:
        record.update(status='insufficientbody', null_reason='no_substantive_original_body_beyond_abstract')
    else:
        record.update(status='accessible', null_reason=None, usable_for_judging=True)
    record['completed_utc'] = utc()
    return record


def summarize(inventory, inventory_sha, protocol_sha):
    records = []
    for row in inventory:
        path = HERE / 'retrieval_records' / f'{row["paper_id"]}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if record['inventory_sha256'] != inventory_sha or record['protocol_sha256'] != protocol_sha:
                raise RuntimeError('Checkpoint belongs to a different frozen inventory/protocol')
            records.append(record)
    summary = dict(schema_version=1, generated_utc=utc(), inventory_papers=len(inventory),
                   attempted_papers=len(records), remaining_papers=len(inventory) - len(records),
                   status_counts=dict(Counter(r['status'] for r in records)),
                   reason_counts=dict(Counter(r.get('null_reason') for r in records if r.get('null_reason'))),
                   unique_accessible_parsed_sources=len({r['parsed_source_path'] for r in records
                                                        if r['status'] == 'accessible'}),
                   inventory_sha256=inventory_sha, protocol_sha256=protocol_sha,
                   paid_API_calls=0, grading_performed=False)
    path = HERE / 'retrieval_summary.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_bytes(json_bytes(summary))
    tmp.replace(path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Attempt at most N previously uncheckpointed papers; default all.')
    parser.add_argument('--paper-id', action='append', help='Only these frozen paper IDs (repeatable).')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    inventory_path, protocol_path = HERE / 'inventory.json', HERE / 'protocol.json'
    inventory_sha, protocol_sha = digest(inventory_path.read_bytes()), digest(protocol_path.read_bytes())
    inventory = json.loads(inventory_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    if len(inventory) != protocol['corpus_paper_ids'] or len({r['paper_id'] for r in inventory}) != len(inventory):
        raise RuntimeError('Frozen inventory count/uniqueness disagrees with protocol')
    requested = set(args.paper_id or [])
    if requested - {r['paper_id'] for r in inventory}:
        parser.error('Unknown --paper-id: ' + ', '.join(sorted(requested - {r['paper_id'] for r in inventory})))
    for name in ['metadata', 'sources', 'retrieval_records']:
        (HERE / name).mkdir(exist_ok=True)
    fetcher, attempted = Fetcher(), 0
    for row in inventory:
        if requested and row['paper_id'] not in requested:
            continue
        record_path = HERE / 'retrieval_records' / f'{row["paper_id"]}.json'
        if record_path.exists():
            continue
        if args.limit is not None and attempted >= args.limit:
            break
        try:
            record = retrieve(row, fetcher, inventory_sha, protocol_sha)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            # Integrity errors stop the run instead of turning corrupt caches into
            # false unavailable labels. Other per-paper errors remain explicit.
            if isinstance(exc, RuntimeError):
                raise
            record = dict(schema_version=1, paper_id=row['paper_id'], original_title=row['title'],
                          original_identifiers=clean_ids(row['identifiers']), status='unavailable',
                          usable_for_judging=False, null_reason='retrieval_processing_error',
                          error=f'{type(exc).__name__}: {exc}', completed_utc=utc(),
                          inventory_sha256=inventory_sha, protocol_sha256=protocol_sha,
                          source_body_path=None, parsed_source_path=None, provenance=None)
        immutable_json(record_path, record)
        attempted += 1
        print(json.dumps(dict(paper_id=row['paper_id'], status=record['status'],
                              reason=record.get('null_reason'), attempted_this_run=attempted)), flush=True)
        summarize(inventory, inventory_sha, protocol_sha)
    print(json.dumps(summarize(inventory, inventory_sha, protocol_sha), indent=2), flush=True)


if __name__ == '__main__':
    main()
