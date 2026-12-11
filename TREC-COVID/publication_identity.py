"""Conservative publication identities; never consult queries or relevance labels."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT/'results/publication_dedup_v1/grouping_v2/groups.json'
ID_TYPES = ('dois', 'pmids', 'pmcids')
GENERIC_TITLES = frozenset({
    'covid19', 'coronavirus', 'editorial', 'letter', 'lettertotheeditor',
    'reply', 'response', 'covid19pandemic', 'coronavirusdisease2019covid19',
    'sarscov2', 'news', 'introduction', 'preface', 'contents', 'index', 'erratum',
})


def normalize_title(value):
    return ''.join(c for c in unicodedata.normalize('NFKD', value or '').casefold() if c.isalnum())


def distinctive_title(value):
    return (len(value.strip()) >= 25 and len(re.findall(r'\w+', value)) >= 4
            and normalize_title(value) not in GENERIC_TITLES)


def expanded_covid_title(value):
    """One explicit acronym expansion; no general semantic/fuzzy title matching."""
    value=re.sub(r'\bcoronavirus\s+disease\s*[-‐‑– ]*2019\b'
                 r'(?:\s*[\[(]\s*COVID\s*[-‐‑– ]?\s*19\s*[\])])?',
                 'COVID-19',value,flags=re.I)
    return normalize_title(value)


def bilingual_segments(value):
    # A delimiter needs whitespace (or the common sentence-end ./ form).
    # Drug-name fractions and arbitrary substrings are never title segments.
    parts=re.split(r'\s+/\s*|(?<=[.!?])/\s+|\s*/\s+',value)
    parts=[p.strip()for p in parts if p.strip()]
    if len(parts)<2 or not all(distinctive_title(p)for p in parts):return set()
    return {expanded_covid_title(p)for p in parts}


def title_variant_equivalence(a,b):
    if not distinctive_title(a) or not distinctive_title(b):return None
    if normalize_title(a)==normalize_title(b):return None  # Existing exact rule.
    afull,bfull=expanded_covid_title(a),expanded_covid_title(b)
    if afull==bfull:return 'explicit_coronavirus_disease_2019_acronym_expansion'
    if afull in bilingual_segments(b) or bfull in bilingual_segments(a):
        return 'distinctive_full_title_matches_bounded_bilingual_segment'
    return None


def verified_title_variant_match(a,b):
    awork,bwork=set(a.get('s2_work_ids',())),set(b.get('s2_work_ids',()))
    if len(awork)!=1 or awork!=bwork:return None
    if not a.get('authors') or a['authors']!=b.get('authors'):return None
    if len(a.get('years',()))!=1 or a['years']!=b.get('years'):return None
    reason=title_variant_equivalence(a['title'],b['title'])
    if reason is None:return None
    return dict(reason=reason,recorded_s2_work_id=next(iter(awork)),
                corroborated_author_keys=sorted(a['authors']),publication_year=next(iter(a['years'])))


def empty_ids():
    return {k: set() for k in ID_TYPES}


def clean_identifiers(values):
    result = empty_ids()
    for kind in ID_TYPES:
        for raw in values.get(kind, ()):
            value = str(raw).strip()
            if kind == 'dois':
                value = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', value, flags=re.I).casefold()
                if re.fullmatch(r'10\.\d{4,9}/\S+', value):result[kind].add(value)
            elif kind == 'pmids':
                if value.isdigit():result[kind].add(value)
            else:
                value = value.upper()
                if value.isdigit():value = 'PMC'+value
                if re.fullmatch(r'PMC\d+', value):result[kind].add(value)
    return result


def identifiers_from_corpus(metadata):
    result = empty_ids()
    for kind, keys in [('dois', ('doi',)), ('pmids', ('pubmed_id', 'pmid')), ('pmcids', ('pmcid',))]:
        for key in keys:
            value = metadata.get(key)
            if value:result[kind].update(str(value).split(';'))
    for url in re.split(r'\s*;\s*(?=https?://)', str(metadata.get('url') or '')):
        parsed = urlparse(url.strip())
        host = (parsed.hostname or '').casefold()
        path = unquote(parsed.path)
        if host in {'doi.org', 'dx.doi.org'}:result['dois'].add(path.strip('/'))
        pmc = re.search(r'/pmc/articles/(PMC\d+)', path, flags=re.I)
        if pmc:result['pmcids'].add(pmc.group(1))
        pmid = re.search(r'/(?:pubmed/)?(\d+)/?$', path)
        if pmid and host in {'pubmed.ncbi.nlm.nih.gov', 'www.ncbi.nlm.nih.gov', 'ncbi.nlm.nih.gov'}:
            result['pmids'].add(pmid.group(1))
    return clean_identifiers(result)


def identifier_conflicts(a, b):
    return [k for k in ID_TYPES if a[k] and b[k] and not a[k].intersection(b[k])]


def merge_identifiers(records):
    return {k: set().union(*(r['identifiers'][k] for r in records)) for k in ID_TYPES}


def author_keys(value):
    """Surname+first-initial tokens, plus explicit normalized corporate names."""
    result = set()
    for name in (value or '').split(';'):
        name = name.strip()
        if not name:continue
        parts = name.split(',', 1)
        if len(parts) == 2:
            family, given = normalize_title(parts[0]), normalize_title(parts[1])
            if family and given:result.add('person:'+family+':'+given[0])
        elif len(normalize_title(name)) >= 5:
            result.add('organization:'+normalize_title(name))
    # This is a named bibliographic spelling variant, not fuzzy name matching.
    if normalize_title(value) in {'thelancethiv', 'hivthelancet'}:
        result.add('organization:thelancethiv')
    return result


def publication_kind(source_types, journals, identifiers):
    text = ' '.join(list(source_types)+list(journals)).casefold()
    if (re.search(r'\b(?:arxiv|biorxiv|medrxiv)\b', text) or
            any(d.startswith(('10.1101/', '10.48550/')) for d in identifiers['dois'])):
        return 'preprint'
    return 'journal' if any(j.strip() for j in journals) else 'unknown'


class _Union:
    def __init__(self, ids):self.parent = {i:i for i in ids}
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]];x = self.parent[x]
        return x
    def union(self, a, b):
        a,b = self.find(a),self.find(b)
        if a != b:self.parent[max(a,b)] = min(a,b)
    def components(self):
        out = defaultdict(list)
        for i in self.parent:out[self.find(i)].append(i)
        return [sorted(v) for v in out.values()]


def _incompatibility(records):
    ids = merge_identifiers(records)
    conflicts = ['multiple_'+k for k in ID_TYPES if len(ids[k]) > 1]
    kinds = {r.get('kind','unknown') for r in records} - {'unknown'}
    if {'preprint','journal'} <= kinds:conflicts.append('known_preprint_journal_version_difference')
    return conflicts


def _variant_incompatibility(records):
    conflicts=_incompatibility(records)
    work=set().union(*(set(r.get('s2_work_ids',()))for r in records))
    if len(work)>1:conflicts.append('conflicting_recorded_s2_work_ids')
    authors={tuple(sorted(r['authors']))for r in records if r.get('authors')}
    if len(authors)>1:conflicts.append('conflicting_title_variant_author_sets')
    years=set().union(*(set(r.get('years',()))for r in records))
    if len(years)>1:conflicts.append('conflicting_title_variant_publication_years')
    notice={bool(re.match(r'^(?:correction|erratum|corrigendum|retraction|expression of concern|'
                          r'correctif|rectificatif)\b',r['title'].strip(),flags=re.I))for r in records}
    if len(notice)>1:conflicts.append('correction_or_notice_role_difference')
    return conflicts


def _extend_verified_title_variants(valid,groups,methods,rejected):
    """Only add documented metadata-equivalent titles after the v1 exact rules."""
    owner={i:ids[0]for ids in groups for i in ids}
    members={ids[0]:ids for ids in groups}
    for i in valid:
        if i not in owner:owner[i]=i;members[i]=[i]
    union=_Union(members);index=defaultdict(list);links=[]
    for i,r in sorted(valid.items()):
        work=set(r.get('s2_work_ids',()))
        if len(work)!=1 or not r.get('authors') or len(r.get('years',()))!=1 or not distinctive_title(r['title']):continue
        variants={expanded_covid_title(r['title'])}|bilingual_segments(r['title'])
        prefix=(next(iter(work)),tuple(sorted(r['authors'])),next(iter(r['years'])))
        seen=set()
        for signature in sorted(variants):
            key=prefix+(signature,)
            for other in index[key]:
                if other in seen:continue
                seen.add(other)
                if owner[i]==owner[other]:continue
                proof=verified_title_variant_match(r,valid[other])
                if proof is not None:
                    union.union(owner[i],owner[other]);links.append((owner[i],owner[other],proof['reason']))
            index[key].append(i)
    output=[];out_methods={}
    for bases in union.components():
        ids=sorted(i for base in bases for i in members[base])
        why=_variant_incompatibility([valid[i]for i in ids]) if len(bases)>1 else []
        if why:
            rejected.append(dict(phase='verified_recorded_work_title_variant',aliases=ids,reasons=why))
            for base in bases:
                previous=members[base]
                if len(previous)>1:output.append(previous);out_methods[tuple(previous)]=methods[tuple(previous)]
        elif len(ids)>1:
            output.append(ids)
            prior={method for base in bases for method in methods.get(tuple(members[base]),())}
            if len(bases)>1:
                prior.add('shared_recorded_s2_work_title_variant_authors_year')
                prior.update(reason for a,b,reason in links if a in bases and b in bases)
            out_methods[tuple(ids)]=sorted(prior)
    return sorted(output),out_methods,rejected


def group_records(records):
    """Return non-singleton components and explicit rejected component evidence.

    Strong and title/author/year components are examined in their entirety before
    accepting any merge. An identifier-less bridge cannot arbitrarily attach to
    the first of two contradictory publications.
    """
    by_id = {r['id']:r for r in records}
    if len(by_id) != len(records):raise ValueError('Duplicate corpus identity')
    valid = {i:r for i,r in by_id.items() if not r.get('conflicted')}
    strong = _Union(valid)
    seen = {}
    rejected = []
    for i,r in sorted(valid.items()):
        title = normalize_title(r['title'])
        if not title:continue
        for kind in ID_TYPES:
            for value in sorted(r['identifiers'][kind]):
                key=(title,kind,value)
                if key in seen:strong.union(i,seen[key])
                else:seen[key]=i
    accepted_strong = []
    for ids in strong.components():
        why = _incompatibility([valid[i]for i in ids])
        if why and len(ids)>1:
            rejected.append(dict(phase='shared_identifier',aliases=ids,reasons=why))
            accepted_strong.extend([[i]for i in ids])
        else:accepted_strong.append(ids)
    base_group = {i:ids[0]for ids in accepted_strong for i in ids}
    base_members = {ids[0]:ids for ids in accepted_strong}
    weak = _Union(base_members)
    title_index = defaultdict(list)
    for i,r in valid.items():
        if distinctive_title(r['title']) and r.get('authors') and len(r.get('years',()))==1:
            title_index[normalize_title(r['title'])].append(i)
    # Inverted author/year keys avoid a quadratic comparison for common titles.
    weak_links = set()
    for title,ids in sorted(title_index.items()):
        author_index = defaultdict(list)
        for i in sorted(ids):
            r=valid[i];year=next(iter(r['years']))
            for author in sorted(r['authors']):
                key=(year,author)
                for other in author_index[key]:
                    a,b=base_group[i],base_group[other]
                    if a!=b:
                        weak.union(a,b);weak_links.add(tuple(sorted((a,b))))
                author_index[key].append(i)
    final = [];methods = {}
    for bases in weak.components():
        ids = sorted(i for base in bases for i in base_members[base])
        why = _incompatibility([valid[i]for i in ids])
        if why and len(bases)>1:
            rejected.append(dict(phase='exact_title_author_year',aliases=ids,reasons=why))
            for base in bases:
                group=base_members[base]
                if len(group)>1:final.append(group);methods[tuple(group)]=['shared_verified_identifier_and_exact_title']
        elif len(ids)>1:
            final.append(ids)
            methods[tuple(ids)] = (['shared_verified_identifier_and_exact_title'] if len(bases)==1 else
                                  ['exact_distinctive_title_correlated_author_and_year']+
                                  (['shared_verified_identifier_and_exact_title'] if any(len(base_members[b])>1 for b in bases) else []))
    return _extend_verified_title_variants(valid,sorted(final),methods,rejected)


class PublicationGroups:
    def __init__(self,payload,manifest,allow_unknown=False):
        self.manifest=manifest;self.version=manifest['groups_sha256'];self.revision=self.version
        self.dataset=dict(manifest['dataset']);self.document_ids=tuple(payload['document_ids'])
        self.known_ids=frozenset(self.document_ids);self.allow_unknown=allow_unknown
        if len(self.known_ids)!=len(self.document_ids):raise ValueError('Duplicate mapped document IDs')
        if 'documents' in self.dataset and len(self.document_ids)!=self.dataset['documents']:
            raise ValueError('Publication map document count differs from dataset')
        if 'ordered_ids_sha256' in self.dataset:
            actual=hashlib.sha256(json.dumps(self.document_ids,separators=(',',':')).encode()).hexdigest()
            if actual!=self.dataset['ordered_ids_sha256']:raise ValueError('Publication map IDs differ from dataset')
        self.groups=payload['groups'];self._group_by_id={}
        for key,group in self.groups.items():
            aliases=group['aliases']
            if len(aliases)<2 or len(set(aliases))!=len(aliases):raise ValueError('Invalid alias group')
            for i in aliases:
                if i not in self.known_ids or i in self._group_by_id:raise ValueError('Ambiguous mapped document')
                self._group_by_id[i]=key

    @classmethod
    def load(cls,path=None,allow_unknown=False):
        path=Path(path or DEFAULT_PATH)
        raw=path.read_bytes();manifest=json.loads(path.with_name('manifest.json').read_text())
        if hashlib.sha256(raw).hexdigest()!=manifest['groups_sha256']:raise ValueError('Publication group artifact changed')
        payload=json.loads(raw)
        if payload['format_version']!=1 or payload['dataset']!=manifest['dataset']:
            raise ValueError('Publication group manifest mismatch')
        return cls(payload,manifest,allow_unknown=allow_unknown)

    def _validate(self,document_id):
        if document_id not in self.known_ids and not self.allow_unknown:raise KeyError('Unmapped corpus ID: '+str(document_id))

    def group_for(self,document_id):
        self._validate(document_id)
        return self._group_by_id.get(document_id,'id:'+document_id)

    def aliases(self,document_id):
        key=self.group_for(document_id)
        return list(self.groups[key]['aliases']) if key in self.groups else [document_id]

    def group_metadata(self,document_id):
        key=self.group_for(document_id)
        if key in self.groups:return dict(self.groups[key])
        return dict(aliases=[document_id],representative_id=document_id,methods=['singleton'])

    def unique_candidates(self,pairs,limit=100):
        if type(limit)is not int or limit<1:raise ValueError('limit must be a positive integer')
        seen=set();selected=[]
        for document_id,score in pairs:
            key=self.group_for(document_id)
            if key in seen:continue
            seen.add(key);selected.append((document_id,score))
            if len(selected)==limit:break
        return selected
