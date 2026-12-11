#!/usr/bin/env python3
"""Bounded, public publisher HTML/XML fallback; never changes primary records.

Default: at most five uncheckpointed primary-unavailable source identities.
One candidate GET per source, no retry, no login/proxy/challenge handling. All
responses and secondary records are immutable and reusable across aliases.
"""
from __future__ import annotations

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse, unquote
from urllib.request import Request, build_opener, HTTPRedirectHandler

import retrieve_sources as base

HERE = Path(__file__).resolve().parent
META = HERE / 'metadata' / 'publisher'
SECONDARY = HERE / 'retrieval_records' / 'secondary'
PUBLISHERS = {'doi.org', 'www.doi.org', 'www.bmj.com', 'bmj.com',
              'vetrecord.bmj.com', 'veterinaryrecord.bmj.com',
              'bvajournals.onlinelibrary.wiley.com', 'onlinelibrary.wiley.com',
              'www.tandfonline.com', 'journals.sagepub.com', 'www.science.org',
              'science.sciencemag.org', 'academic.oup.com', 'www.nejm.org',
              'www.sciencedirect.com', 'link.springer.com', 'www.springer.com',
              'linkinghub.elsevier.com', 'journals.lww.com', 'www.thelancet.com',
              'www.nature.com', 'www.cell.com', 'cjasn.asnjournals.org',
              'journals.lww.com', 'ashpublications.org', 'www.acpjournals.org',
              'www.cambridge.org', 'www.journals.elsevier.com', 'www.frontiersin.org',
              'www.mdpi.com', 'www.degruyter.com', 'www.thieme-connect.com'}
EPMC_HOST = 'www.ebi.ac.uk'
VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
        'meta', 'param', 'source', 'track', 'wbr'}
SKIP = {'script', 'style', 'nav', 'header', 'footer', 'noscript', 'button', 'form'}
EXCLUDED = re.compile(r'(?:^|[\s_-])(?:abstract|references?|ref-list|related|metrics|'
                      r'author-info|permissions|article-tools|cited-by|supplementary)(?:$|[\s_-])', re.I)
BOT = re.compile(r'captcha|verify (?:that )?you are human|checking your browser|'
                 r'just a moment|access denied|enable javascript and cookies|'
                 r'robot check|automated access', re.I)
PAYWALL = re.compile(r'purchase (?:this|the) article|subscribe to (?:read|view|access)|'
                     r'log ?in to (?:read|view|access)|you do not have access|'
                     r'to (?:read|access) the full article', re.I)


def safe_host(url, metadata=False):
    parsed = urlparse(url)
    return (parsed.scheme == 'https' and parsed.username is None and parsed.password is None
            and parsed.port in {None, 443}
            and (parsed.hostname in PUBLISHERS or metadata and parsed.hostname == EPMC_HOST))


class Redirects(HTTPRedirectHandler):
    def __init__(self, redirects, fetcher):
        self.redirects, self.fetcher = redirects, fetcher

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirects.append(dict(status=code, from_url=req.full_url, to_url=newurl))
        if not safe_host(newurl):
            raise URLError('Redirect is not a permitted public HTTPS publisher')
        host = urlparse(newurl).hostname
        if host != 'doi.org' and (host in self.fetcher.blocked or
                self.fetcher.counts[host] >= self.fetcher.provider_limit):
            raise URLError('Publisher provider limit or previous public-access block; redirect not followed')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Fetcher:
    def __init__(self, provider_limit=1):
        self.last_request = 0
        self.counts = Counter()
        self.blocked = set()
        self.provider_limit = provider_limit

    def get(self, url, metadata=False):
        cache = META / ('request_' + base.digest(url.encode()) + '.json')
        if cache.exists():
            value = json.loads(cache.read_text())
            if value.get('raw_path') and base.digest((HERE / value['raw_path']).read_bytes()) != value['raw_sha256']:
                raise RuntimeError('Publisher response cache integrity failure')
            return value
        host = urlparse(url).hostname
        log = dict(requested_url=url, final_url=url, fetched_utc=base.utc(),
                   http_status=None, raw_path=None, raw_sha256=None, redirects=[],
                   error=None, request_cache_path=base.relative(cache))
        if not safe_host(url, metadata=metadata):
            log['error'] = 'not_a_permitted_public_HTTPS_publisher_candidate'
            return log
        if not metadata and (host in self.blocked or self.counts[host] >= self.provider_limit):
            log['error'] = 'provider_limit_or_previous_block; request_not_sent'
            return log
        wait = 1.0 - (time.monotonic() - self.last_request)
        if wait > 0:
            time.sleep(wait)
        self.last_request = time.monotonic()
        if host != 'doi.org':
            self.counts[host] += 1
        try:
            opener = build_opener(Redirects(log['redirects'], self))
            req = Request(url, headers={'User-Agent': 'TREC-COVID-primary-fulltext-research/1.0',
                                       'Accept-Encoding': 'identity',
                                       'Accept': 'text/html,application/xml,application/json;q=0.8'})
            try:
                response = opener.open(req, timeout=20)
            except HTTPError as error:
                response = error
            with response:
                log.update(http_status=response.code, final_url=response.geturl(),
                           content_type=response.headers.get('Content-Type'),
                           retry_after=response.headers.get('Retry-After'))
                length = response.headers.get('Content-Length')
                if length and int(length) > base.MAX_BYTES:
                    raise ValueError('response_exceeds_5MB_limit')
                raw = response.read(base.MAX_BYTES + 1)
                if len(raw) > base.MAX_BYTES:
                    raise ValueError('response_exceeds_5MB_limit')
            raw_sha = base.digest(raw)
            extension = 'json' if metadata else ('xml' if 'xml' in (log.get('content_type') or '') else 'html')
            folder = META if metadata else HERE / 'sources'
            raw_path = folder / ('publisher_raw_' + raw_sha + '.' + extension)
            base.immutable_bytes(raw_path, raw)
            log.update(raw_path=base.relative(raw_path), raw_sha256=raw_sha, response_bytes=len(raw))
            final_host = urlparse(log['final_url']).hostname
            if final_host != host:
                self.counts[final_host] += 1
            if response.code != 200:
                log['error'] = 'HTTP_' + str(response.code)
            if response.code in {401, 403, 429} or BOT.search(raw[:100000].decode('utf-8', 'replace')):
                self.blocked.update({host, final_host} - {'doi.org'})
                log['public_access_blocked'] = True
        except Exception as error:
            log['error'] = type(error).__name__ + ': ' + str(error)
        base.immutable_json(cache, log)
        return log


class Node:
    def __init__(self, tag, attrs=None, path=''):
        self.tag, self.attrs, self.path = tag, dict(attrs or []), path
        self.children = []
        self.counts = Counter()

    def nodes(self):
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.nodes()

    def value(self, exclude=True):
        values = []
        for child in self.children:
            if isinstance(child, str):
                values.append(child)
            elif not exclude or not excluded(child):
                values.append(child.value(exclude=exclude))
        return ' '.join(' '.join(values).split())


def excluded(node):
    label = node.attrs.get('id', '') + ' ' + node.attrs.get('class', '')
    return node.tag in SKIP or bool(EXCLUDED.search(label))


class Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node('document')
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        parent = self.stack[-1]
        parent.counts[tag] += 1
        node = Node(tag, attrs, parent.path + f'/{tag}[{parent.counts[tag]}]')
        parent.children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def html_source(raw, final_url):
    tree = Tree()
    tree.feed(raw.decode('utf-8', 'replace'))
    nodes = list(tree.root.nodes())
    metadata = {}
    for node in nodes:
        if node.tag == 'meta':
            key = (node.attrs.get('name') or node.attrs.get('property') or '').casefold()
            if key:
                metadata.setdefault(key, []).append(node.attrs.get('content', ''))
    def first(*keys):
        return next((v for k in keys for v in metadata.get(k, []) if v), '')
    title = first('citation_title', 'dc.title', 'dcterms.title')
    if not title:
        title = next((n.value() for n in nodes if n.tag == 'h1'), '')
    doi_values = []
    for key in ['citation_doi', 'dc.identifier', 'dc.identifier.doi', 'prism.doi', 'dc.identifier.uri']:
        for value in metadata.get(key, []):
            match = re.search(r'10\.\d{4,9}/[^\s<>";]+', unquote(value), flags=re.I)
            if match:
                doi_values.append(match.group())
    identifiers = base.clean_ids({'dois': doi_values,
                                  'pmids': metadata.get('citation_pmid', []),
                                  'pmcids': metadata.get('citation_pmcid', [])})
    published = first('citation_publication_date', 'dc.date', 'prism.publicationdate',
                      'article:published_time', 'dcterms.issued', 'citation_date')
    year = re.search(r'\b(?:19|20)\d{2}\b', published)
    publication_history = ([dict(context='publication', attributes={'source': 'publisher_HTML_meta'},
                                 year=year.group(), month='', day='', text=published)] if year else [])
    versions = [dict(attributes={'source': 'publisher_HTML_meta'}, value=v)
                for v in metadata.get('citation_version', [])]
    version_risks = []
    if not year:
        version_risks.append('publisher_original_publication_date_not_verified')
    elif int(year.group()) > 2020:
        version_risks.append('publisher_original_publication_after_2020')
    if any(re.search(r'\b([2-9]|[1-9]\d+)\b', v['value']) for v in versions):
        version_risks.append('explicit_publisher_version_greater_than_1')
    roots = []
    for node in nodes:
        css = node.attrs.get('class', '').casefold()
        if node.attrs.get('itemprop', '').casefold() == 'articlebody':
            roots = [node]
            break
        if any(value in css.split() for value in ['article-body', 'article__body', 'article-body-content',
                                                   'article-section__content', 'fulltext-view']):
            roots.append(node)
    # Do not take <article>, <main>, or the entire page: these can be metadata,
    # an abstract teaser, menus, or related-paper snippets behind a paywall.
    blocks, table_count, headings = [], 0, []
    visited = set()
    def walk(node):
        nonlocal table_count, headings
        if node.path in visited or excluded(node):
            return
        visited.add(node.path)
        if node.tag in {'h2', 'h3', 'h4'}:
            headings = [node.value()]
            return
        if node.tag == 'table':
            rows = [[c.value() for c in tr.children if isinstance(c, Node) and c.tag in {'td', 'th'}]
                    for tr in node.nodes() if tr.tag == 'tr']
            rows = [r for r in rows if r]
            table_count += 1
            if rows:
                blocks.append(dict(locator=node.path, kind='table', section_path=headings[:],
                                   text='\n'.join(' | '.join(r) for r in rows), rows=rows))
            return
        if node.tag == 'p':
            value = node.value()
            if value:
                blocks.append(dict(locator=node.path, kind='paragraph', section_path=headings[:], text=value))
            return
        for child in node.children:
            if isinstance(child, Node):
                walk(child)
    for root in roots:
        walk(root)
    prose = '\n\n'.join(b['text'] for b in blocks if b['kind'] == 'paragraph')
    words = len(re.findall(r'\w+', prose))
    abstract = first('citation_abstract', 'dc.description', 'description')
    abstract_only = bool(prose and abstract and base.norm(prose) == base.norm(abstract))
    bot = bool(BOT.search(next((n.value(exclude=False) for n in nodes if n.tag == 'title'), '')))
    paywall = bool(PAYWALL.search(prose))
    sufficient = bool(roots) and words >= 80 and len(prose) >= 400 and not abstract_only and not bot and not paywall
    return dict(schema_version=1, parse_status='article', route='public_publisher_HTML',
                title=title, identifiers=identifiers, versions=versions,
                publication_history=publication_history, version_risks=version_risks,
                licenses=[], permitted_open_access=False, public_free_access=sufficient,
                public_free_access_marker='substantive_semantic_article_body_returned_without_authentication' if sufficient else None,
                publisher_html_metadata=metadata, final_url=final_url,
                archive_administrative_dates=metadata.get('article:modified_time', []),
                blocks=blocks, completeness=dict(substantive_body=sufficient, has_body=bool(roots),
                    body_word_count=words, body_character_count=len(prose), abstract_only=abstract_only,
                    paywall_marker=paywall, bot_marker=bot, table_count=table_count,
                    missing_table_ids=[], tables_may_require_external_views=True,
                    figure_graphics_fetched=False, supplementary_files_fetched=False,
                    evidence_excludes_references_and_backmatter=True))


def candidate(row, primary, fetcher, logs):
    resolution = primary.get('identity_resolution', {})
    identifiers = base.merge_ids(base.clean_ids(row['identifiers']), resolution.get('identifiers', {}))
    items = resolution.get('discovery_metadata', [])
    if not items and identifiers['pmcids']:
        query = 'PMCID:' + identifiers['pmcids'][0]
        url = base.EPMC + 'search?' + urlencode(dict(query=query, format='json', resultType='core', pageSize=10))
        response = fetcher.get(url, metadata=True)
        logs.append(dict(kind='exact_PMCID_publisher_discovery', **response))
        if response.get('http_status') == 200 and response.get('raw_path'):
            data = json.loads((HERE / response['raw_path']).read_bytes())
            groups = base.unique_results([x for x in data.get('resultList', {}).get('result', [])
                                           if identifiers['pmcids'][0] in base.core_ids(x)['pmcids']])
            if len(groups) == 1 and not base.conflicts(identifiers, groups[0]['identifiers']):
                items = groups[0]['items']
                identifiers = base.merge_ids(identifiers, groups[0]['identifiers'])
    links = [dict(link) for item in items
             for link in item.get('fullTextUrlList', {}).get('fullTextUrl', [])]
    # A publisher's direct HTML URL with an explicit free flag is preferable to
    # a DOI redirect. PDF-only hints are retained but not converted/guessed.
    for link in links:
        url = link.get('url', '')
        if (link.get('availabilityCode') in {'F', 'OA'} and link.get('documentStyle') == 'html'
                and safe_host(url) and urlparse(url).hostname != 'doi.org'):
            return url, identifiers, items, links
    if identifiers['dois']:
        return 'https://doi.org/' + identifiers['dois'][0], identifiers, items, links
    return None, identifiers, items, links


def retrieve(row, primary, fetcher, inventory_sha, protocol_sha):
    logs = []
    record = dict(schema_version=1, paper_id=row['paper_id'], original_title=row['title'],
                  original_identifiers=base.clean_ids(row['identifiers']), started_utc=base.utc(),
                  inventory_sha256=inventory_sha, protocol_sha256=protocol_sha,
                  status='unavailable', usable_for_judging=False,
                  null_reason='not_retrieved_via_attempted_public_publisher_route',
                  source_body_path=None, parsed_source_path=None, provenance=None,
                  request_log=logs, primary_record_preserved=True)
    url, identifiers, metadata, links = candidate(row, primary, fetcher, logs)
    record.update(identity_resolution=dict(method='primary_identifiers_plus_exact_publisher_discovery',
                                          identifiers=identifiers, discovery_metadata=metadata),
                  publisher_candidates=links)
    if url:
        response = fetcher.get(url)
        logs.append(dict(kind='public_publisher_candidate', **response))
        if response.get('http_status') == 200 and response.get('raw_path') and not response.get('error'):
            raw = (HERE / response['raw_path']).read_bytes()
            if 'xml' in (response.get('content_type') or ''):
                try:
                    parsed = base.parse_source(raw, 'public_publisher_XML')
                except Exception as exc:
                    parsed = dict(parse_status='parse_error', error=str(exc))
            else:
                parsed = html_source(raw, response['final_url'])
            if parsed.get('parse_status') == 'article':
                overlap = base.tokens(identifiers) & base.tokens(parsed['identifiers'])
                conflicting = base.conflicts(identifiers, parsed['identifiers'])
                title_match = base.norm(row['title']) == base.norm(parsed['title'])
                corroboration = dict(identifier_overlap=[list(v) for v in sorted(overlap)],
                    conflicting_identifier_types=conflicting, original_title_matches_JATS=title_match,
                    publisher_title_exact_match=title_match)
                if not overlap or conflicting or not title_match:
                    record.update(status='ambiguous', null_reason='publisher_final_identity_not_corroborated')
                elif parsed['version_risks']:
                    record.update(status='ambiguous', null_reason='publisher_version_or_original_date_unverified',
                                  version_risks=parsed['version_risks'])
                elif not parsed['completeness']['substantive_body']:
                    record.update(status='insufficientbody', null_reason='publisher_has_no_verified_substantive_article_body')
                elif not (parsed.get('public_free_access') or parsed.get('permitted_open_access')):
                    record['null_reason'] = 'publisher_free_fulltext_access_not_verified'
                else:
                    parsed_path = HERE / 'sources' / ('publisher_parsed_' + response['raw_sha256'] + '.json')
                    base.immutable_json(parsed_path, parsed)
                    provenance = dict(response, parsed_source_path=base.relative(parsed_path),
                                      parsed_sha256=base.digest(parsed_path.read_bytes()), route=parsed['route'])
                    record.update(status='accessible', null_reason=None, usable_for_judging=True,
                        parsed_source_path=base.relative(parsed_path), source_body_path=base.relative(parsed_path),
                        provenance=provenance, identity_corroboration=corroboration,
                        source_title=parsed['title'], source_identifiers=parsed['identifiers'],
                        completeness=parsed['completeness'], versions=parsed['versions'],
                        publication_history=parsed['publication_history'], licenses=parsed['licenses'])
    else:
        record['null_reason'] = 'no_verified_public_publisher_candidate'
    record['completed_utc'] = base.utc()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=5, help='Maximum new source identities; default 5.')
    parser.add_argument('--paper-id', action='append', help='Restrict to these IDs (repeatable).')
    parser.add_argument('--provider-limit', type=int, default=1,
                        help='Maximum candidate requests per publisher host this run; default 1.')
    args = parser.parse_args()
    if args.limit < 0 or args.provider_limit < 1:
        parser.error('Invalid limit')
    inventory_bytes = (HERE / 'inventory.json').read_bytes()
    protocol_bytes = (HERE / 'protocol.json').read_bytes()
    inventory = json.loads(inventory_bytes)
    wanted = set(args.paper_id or [])
    META.mkdir(parents=True, exist_ok=True)
    SECONDARY.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(args.provider_limit)
    attempted, seen_sources = 0, set()
    for row in inventory:
        if wanted and row['paper_id'] not in wanted:
            continue
        checkpoint = SECONDARY / f'{row["paper_id"]}.json'
        primary_path = HERE / 'retrieval_records' / f'{row["paper_id"]}.json'
        if checkpoint.exists() or not primary_path.exists():
            continue
        primary = json.loads(primary_path.read_text())
        if primary['status'] != 'unavailable':
            continue
        ids = primary.get('identity_resolution', {}).get('identifiers', row['identifiers'])
        key = next((kind + ':' + ids[kind][0] for kind in ['pmcids', 'dois', 'pmids'] if ids.get(kind)), None)
        if not key or key in seen_sources:
            continue
        if attempted >= args.limit:
            break
        seen_sources.add(key)
        record = retrieve(row, primary, fetcher, base.digest(inventory_bytes), base.digest(protocol_bytes))
        base.immutable_json(checkpoint, record)
        attempted += 1
        print(json.dumps(dict(paper_id=row['paper_id'], title=row['title'], status=record['status'],
                              reason=record['null_reason'], attempted_sources=attempted)), flush=True)
    print(json.dumps(dict(attempted_sources=attempted, grading_performed=False, paid_API_calls=0)), flush=True)


if __name__ == '__main__':
    main()
