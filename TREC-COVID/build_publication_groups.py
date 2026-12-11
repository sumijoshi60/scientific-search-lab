"""Build a frozen query-independent publication map from existing local sources."""
from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

from postgres_dataset import DatasetDigest
from publication_identity import (ROOT,ID_TYPES,author_keys,clean_identifiers,empty_ids,
    group_records,identifier_conflicts,identifiers_from_corpus,merge_identifiers,
    normalize_title,publication_kind,verified_title_variant_match)

OUT=ROOT/'results/publication_dedup_v1/grouping_v2'
CORPUS=ROOT/'data/raw/corpus.jsonl'
METADATA=ROOT/'results/fulltext_judging_v1/metadata/cord19_2020-07-16_metadata.csv'
EXPECTED_METADATA_SHA='bd93215b369d586169b119a7f51a6cf4c61485c68fa8a88ae99abe181393c16b'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def write_immutable(p,x,replace=False):
    data=json.dumps(x,indent=2,ensure_ascii=False)+'\n'
    if p.exists():
        if p.read_text()!=data:
            if not replace:raise ValueError('Refusing to overwrite different artifact: '+str(p))
            temporary=p.with_suffix(p.suffix+'.tmp');temporary.write_text(data);temporary.replace(p)
    else:p.write_text(data)

def build(replace=False):
    started=perf_counter();records={};ordered=[];digest=DatasetDigest()
    corpus_sha=sha(CORPUS);metadata_sha=sha(METADATA)
    if metadata_sha!=EXPECTED_METADATA_SHA:raise ValueError('Original snapshot metadata checksum changed')
    for row_number,line in enumerate(CORPUS.open(),1):
        raw=json.loads(line);i=raw['_id'];title=raw.get('title')or'';text=raw.get('text')or'';metadata=raw.get('metadata')or{}
        if i in records:raise ValueError('Repeated corpus ID')
        digest.add(dict(source_row=row_number,_id=i,title=title,text=text,metadata=metadata));ordered.append(i)
        original=identifiers_from_corpus(metadata)
        records[i]=dict(id=i,title=title,original_identifiers=original,identifiers={k:set(v)for k,v in original.items()},
            authors=set(),years=set(),author_strings=set(),source_types=set(),journals=set(),s2_work_ids=set(),
            abstract_characters=len(text.strip()),snapshot_rows=[],snapshot_identifiers=empty_ids(),
            snapshot_titles_mismatched=0,conflicted=False)
    csv.field_size_limit(8*1024*1024)
    with METADATA.open(newline='',encoding='utf-8-sig')as stream:
        for row_number,row in enumerate(csv.DictReader(stream),2):
            i=row['cord_uid']
            if i not in records:continue
            r=records[i]
            if normalize_title(row['title'])!=normalize_title(r['title']):
                r['snapshot_titles_mismatched']+=1;continue
            values=clean_identifiers({kind:[v.strip()for v in row.get(key,'').split(';')if v.strip()]
                for kind,key in [('dois','doi'),('pmids','pubmed_id'),('pmcids','pmcid')]})
            for kind in ID_TYPES:r['snapshot_identifiers'][kind].update(values[kind])
            r['authors'].update(author_keys(row['authors']));r['author_strings'].add(row['authors'])
            r['s2_work_ids'].update(v.strip()for v in row.get('s2_id','').split(';')if v.strip().isdigit())
            year=re.search(r'\b(?:19|20)\d{2}\b',row['publish_time'])
            if year:r['years'].add(year.group())
            r['source_types'].update(v.strip()for v in row['source_x'].split(';')if v.strip())
            if row['journal']:r['journals'].add(row['journal'])
            r['snapshot_rows'].append(dict(csv_row_number=row_number,row_sha256=hashlib.sha256(canonical(row)).hexdigest()))
    for r in records.values():
        additions=r.pop('snapshot_identifiers')
        conflicts=identifier_conflicts(r['identifiers'],additions)
        combined={kind:r['identifiers'][kind]|additions[kind]for kind in ID_TYPES}
        if conflicts or any(len(v)>1 for v in combined.values()):
            r['conflicted']=True;r['identifier_conflicts']=conflicts or ['multiple_identifiers']
        else:r['identifiers']=combined
        r['kind']=publication_kind(r['source_types'],r['journals'],r['identifiers'])
    dataset=digest.result()
    prior=json.loads((ROOT/'data/index/postgres_built_v1/bm25/manifest.json').read_text())['dataset']
    if any(dataset[k]!=prior[k]for k in dataset):raise ValueError('Corpus differs from database-built index dataset')
    dataset['revision']=prior['revision']
    components,methods,rejected=group_records(list(records.values()))
    groups={};group_evidence={}
    for ids in components:
        members=[records[i]for i in ids];identifiers=merge_identifiers(members)
        assert all(len(values)<=1 for values in identifiers.values())
        key='pub:'+hashlib.sha256(canonical(ids)).hexdigest()[:24]
        representative=min(ids,key=lambda i:(-records[i]['abstract_characters'],-sum(bool(v)for v in records[i]['identifiers'].values()),i))
        evidence={}
        for i in ids:
            r=records[i]
            evidence[i]=dict(title=r['title'],original_identifiers={k:sorted(v)for k,v in r['original_identifiers'].items()},
                identifiers={k:sorted(v)for k,v in r['identifiers'].items()},authors=sorted(r['author_strings']),
                corroborated_author_keys=sorted(r['authors']),years=sorted(r['years']),publication_kind=r['kind'],
                recorded_s2_work_ids=sorted(r['s2_work_ids']),
                source_types=sorted(r['source_types']),journals=sorted(r['journals']),
                abstract_characters=r['abstract_characters'],snapshot_rows=r['snapshot_rows'])
        groups[key]=dict(aliases=ids,representative_id=representative,title=records[representative]['title'],
            identifiers={k:sorted(v)for k,v in identifiers.items()},methods=methods[tuple(ids)])
        group_evidence[key]=evidence
        if 'shared_recorded_s2_work_title_variant_authors_year' in methods[tuple(ids)]:
            groups[key]['title_variant_evidence']=[dict(left=a,right=b,**proof)
                for number,a in enumerate(ids)for b in ids[number+1:]
                if (proof:=verified_title_variant_match(records[a],records[b])) is not None]
    payload=dict(format_version=1,dataset=dataset,document_ids=ordered,groups=groups)
    OUT.mkdir(parents=True,exist_ok=True);write_immutable(OUT/'groups.json',payload,replace=replace)
    write_immutable(OUT/'member_evidence.json',group_evidence,replace=replace)
    manifest=dict(format_version=1,groups_sha256=sha(OUT/'groups.json'),dataset=dataset,
        corpus_sha256=corpus_sha,metadata_sha256=metadata_sha,metadata_release='2020-07-16',
        mapping_recipe_sha256={p.name:sha(p)for p in [Path(__file__),ROOT/'publication_identity.py']},
        corpus_documents=len(records),publication_groups=len(records)-sum(len(i)-1 for i in components),
        non_singleton_groups=len(groups),records_in_non_singleton_groups=sum(map(len,components)),
        redundant_record_count=sum(len(i)-1 for i in components),
        group_size_counts=dict(sorted(Counter(map(len,components)).items())),
        member_evidence_path='member_evidence.json',member_evidence_sha256=sha(OUT/'member_evidence.json'),
        representative_policy='Completeness-ranked representative is audit only; runtime retains highest-ranked original candidate from each group.',
        matching_policy='V1 exact rules preserved. Limited bilingual full-title/segment or explicit coronavirus disease2019 acronym expansion additionally requires a shared single recorded S2 work ID and identical corroborated author/year. S2 is auxiliary, never an authoritative publication ID or sufficient alone. Whole-component publication ID/version/S2/author/year conflicts reject new merges. No arbitrary substring or fuzzy title grouping.',
        title_variant_group_count=sum('shared_recorded_s2_work_title_variant_authors_year' in g['methods']for g in groups.values()),
        qrels_queries_rankings_or_feedback_read=False,original_data_modified=False)
    write_immutable(OUT/'manifest.json',manifest,replace=replace)
    audit=dict(status='passed',all_original_ids_retained=True,dataset_matches_database_built_index=True,
        matched_snapshot_UIDs=sum(bool(r['snapshot_rows'])for r in records.values()),
        unmatched_snapshot_UIDs=[i for i,r in records.items()if not r['snapshot_rows']],
        snapshot_title_mismatch_rows=sum(r['snapshot_titles_mismatched']for r in records.values()),
        conflicted_metadata_records=[dict(id=i,reasons=r.get('identifier_conflicts'))for i,r in records.items()if r['conflicted']],
        rejected_components=rejected,known_alias_checks={},**{k:manifest[k]for k in ['corpus_documents','publication_groups','non_singleton_groups','redundant_record_count']})
    from publication_identity import PublicationGroups
    loaded=PublicationGroups.load(OUT/'groups.json')
    for a,b in [('02890iye','1ldgkkkb'),('72fu0keb','p0f5lrpb'),('2vf0nv94','24p1exg4'),('dc44okdj','nun9nh9k')]:
        if loaded.group_for(a)!=loaded.group_for(b):raise ValueError('Known verified alias pair was not grouped: '+a)
        audit['known_alias_checks'][a+' / '+b]=dict(group=loaded.group_for(a),aliases=loaded.aliases(a),passed=True)
    write_immutable(OUT/'audit.json',audit,replace=replace)
    print(json.dumps(dict(status='passed',seconds=perf_counter()-started,**{k:manifest[k]for k in ['corpus_documents','publication_groups','non_singleton_groups','redundant_record_count','groups_sha256']}),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace-build',action='store_true',help='Explicitly regenerate only this task-created grouping output directory.')
    build(replace=parser.parse_args().replace_build)
