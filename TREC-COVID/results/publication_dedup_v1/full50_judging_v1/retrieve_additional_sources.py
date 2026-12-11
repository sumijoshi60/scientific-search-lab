"""Finite, resumable public full-text checks for pending publication groups.

Only this new run's sources/cache/checkpoints are written. Source identity is
verified independently of relevance; no labels, rankings or model APIs change.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT.parent
FETCH=HERE/'metadata/public_source_fetches'
OLD=ROOT/'results/fulltext_judging_v1'
METADATA=OLD/'metadata/cord19_2020-07-16_metadata.csv'
METADATA_SHA='bd93215b369d586169b119a7f51a6cf4c61485c68fa8a88ae99abe181393c16b'
sys.path.insert(0,str(ROOT))
from publication_identity import PublicationGroups,identifiers_from_corpus


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


# The archive helper imports retrieve_sources by name. Bind that name to this
# isolated instance before importing it; its module globals point only here.
base=load_module('retrieve_sources',OLD/'retrieve_sources.py')
base.HERE=FETCH
archive=load_module('full50_archive_source_helpers',OLD/'recover_archived_texts.py')
archive.HERE=FETCH;archive.META=FETCH/'metadata/archive';archive.CHECKPOINTS=FETCH/'unused_archive_checkpoints'


def read(path):return json.loads(Path(path).read_text())
def sha(path):return base.digest(Path(path).read_bytes())
def relative(path):return str(Path(path).resolve().relative_to(BASE.resolve()))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(value,indent=2,ensure_ascii=False)+'\n'
    if path.exists() and path.read_text()==raw:return
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(raw);tmp.replace(path)
def checkpoint(group):return HERE/'retrieval_records'/(hashlib.sha256(group.encode()).hexdigest()[:24]+'.json')


def old_cached_response(url,purpose):
    key=base.digest(url.encode())
    options=[(OLD/'metadata'/f'request_{key}.json',OLD),
             (OLD/'metadata/archive'/f'request_{key}.json',OLD)]
    for log_path,home in options:
        if not log_path.exists():continue
        log=read(log_path)
        if log.get('requested_url')!=url:continue
        # Reuse public successful bytes and definitive access/not-found failures.
        # A past timeout/5xx is allowed one fresh bounded service attempt.
        if log.get('http_status')not in [200,400,401,402,403,404,410]:continue
        copied=dict(log,reused_prior_request_path=relative(log_path),reused_prior_request_sha256=sha(log_path))
        if log.get('raw_path'):
            source=home/log['raw_path'];assert sha(source)==log['raw_sha256']
            suffix='.xml'if purpose=='source'and source.suffix=='.xml'else'.json'
            dest=FETCH/'sources'/('reused_'+log['raw_sha256']+suffix)
            base.immutable_bytes(dest,source.read_bytes())
            copied['raw_path']=str(dest.relative_to(FETCH))
        return copied
    return None


class OfficialFetcher(base.Fetcher):
    def get(self,url,purpose='metadata'):
        prior=old_cached_response(url,purpose)
        return prior if prior is not None else super().get(url,purpose)


class SnapshotFetcher(archive.Fetcher):
    def get(self,path):
        prior=old_cached_response(archive.S3_BASE+path,'source')
        return prior if prior is not None else super().get(path)


def metadata_rows(needed):
    cache_path=FETCH/'alias_metadata.json'
    cache=read(cache_path)if cache_path.exists()else{}
    missing=set(needed)-set(cache)
    if missing:
        assert sha(METADATA)==METADATA_SHA,'Original snapshot metadata changed'
        for uid in missing:cache[uid]=[]
        csv.field_size_limit(8*1024*1024)
        with METADATA.open(newline='',encoding='utf-8-sig')as stream:
            for number,row in enumerate(csv.DictReader(stream),2):
                if row['cord_uid']in missing:
                    cache[row['cord_uid']].append(dict(row=row,csv_row_number=number,
                        row_sha256=base.digest(base.json_bytes(row))))
        save(cache_path,cache)
    return cache


def corpus_ids(record):
    ids=identifiers_from_corpus(record.get('metadata')or{})
    return base.clean_ids({key:list(value)for key,value in ids.items()})


def alias_rows(target,cache,groups):
    found=[]
    for original in target['aliases']:
        uid=original['_id'];assert groups.group_for(uid)==target['publication_group']
        for item in cache.get(uid,[]):
            row=item['row']
            if base.norm(row['title'])!=base.norm(original.get('title')or''):continue
            if base.conflicts(corpus_ids(original),archive.row_ids(row)):continue
            found.append((original,row,item))
    return found


def known_negative(target):
    timing=ROOT/'results/top10_fulltext_followup_v1/retrieval_records/epidural_timing.json'
    if timing.exists():
        r=read(timing)
        if set(r['paper_ids']).intersection(a['_id']for a in target['aliases']):
            return dict(reason=r['null_reason'],record_path=relative(timing),record_sha256=sha(timing),
                note='Prior exact publisher402 and repository-negative evidence reused; no access-control bypass.')
    return None


def clean_archive_body(parsed):
    """Remove recognized non-substantive metadata mislabeled as body paragraphs."""
    excluded=[];kept=[]
    for b in parsed['blocks']:
        headings=[base.norm(x)for x in b.get('section_path',[])]
        if b['kind']=='paragraph'and any(h.startswith(('uncitedref','declarationofcompetinginterest','authorcontribution','funding','acknowledg'))for h in headings):
            excluded.append(dict(locator=b['locator'],section_path=b.get('section_path',[])));continue
        kept.append(b)
    parsed['blocks']=kept
    prose='\n\n'.join(b['text']for b in kept if b['kind']=='paragraph')
    words=len(__import__('re').findall(r'\w+',prose))
    parsed['completeness'].update(body_word_count=words,body_character_count=len(prose),
        substantive_body=words>=40 and len(prose)>=200 and not parsed['completeness'].get('abstract_only'),
        additional_non_substantive_body_exclusions=excluded)
    return parsed


def publish(target,source,record,provenance,source_document_id,origin):
    assert source['completeness']['substantive_body']and not source.get('version_risks')
    source['source_acquisition_provenance']=provenance
    checksum=base.digest(base.json_bytes(source));path=HERE/'sources/newfulltext'/f'{checksum}.json'
    base.immutable_json(path,source)
    record.update(status='accessible',source_path=relative(path),source_sha256=sha(path),
        source_url=provenance['source_url'],source_document_id=source_document_id,
        identity_verified=True,version_verified=True,source_origin=origin,reason=None,
        source_completeness=source['completeness'],provenance=provenance,completed_utc=base.utc())
    save(checkpoint(target['publication_group']),record)
    return record


def retrieve(target,cache,groups,snapshot,official):
    group=target['publication_group'];rows=alias_rows(target,cache,groups)
    record=dict(publication_group=group,status='unavailable',reason='No verified substantive full text obtained through checked public routes.',
        source_path=None,source_sha256=None,source_url=None,source_document_id=None,
        identity_verified=False,version_verified=False,started_utc=base.utc(),attempts=[],
        source_metadata_sha256=METADATA_SHA,publication_map_sha256=groups.revision,paid_API_calls=0)
    paths=[]
    for original,row,item in rows:
        for field in ['pmc_json_files','pdf_json_files']:
            for path in archive.split_values(row.get(field)):
                if archive.PMC_PATH.fullmatch(path)or archive.PDF_PATH.fullmatch(path):
                    paths.append((0 if field=='pmc_json_files' else 1,path,original,row,item))
    seen=set()
    for _,path,original,row,item in sorted(paths,key=lambda x:(x[0],x[1],x[2]['_id'])):
        if path in seen:continue
        seen.add(path);response=snapshot.get(path)
        attempt=dict(route='recorded_original_snapshot',alias_id=original['_id'],snapshot_row_proof=item,**response)
        record['attempts'].append(attempt)
        if response.get('http_status')==429:
            record['reason']='Public source service rate limited; no alternate route used to evade.';break
        if response.get('http_status')!=200 or response.get('error')or not response.get('raw_path'):continue
        raw_path=FETCH/response['raw_path'];assert sha(raw_path)==response['raw_sha256']
        document=read(raw_path)
        proof=archive.identity(dict(paper_id=original['_id'],title_verified=True),
            dict(paper_id=original['_id'],title=original['title'],identifiers=corpus_ids(original)),row,path,document)
        attempt['identity_proof']=proof
        if not proof['identity_verified']:
            attempt['reason']='Exact original parse metadata identity not verified';record['status']='ambiguous'
            continue
        parsed=clean_archive_body(archive.parse_document(document,row,proof))
        attempt['completeness']=parsed['completeness'];attempt['version_risks']=parsed['version_risks']
        if parsed['version_risks']or not parsed['completeness']['substantive_body']:continue
        provenance=dict(source_url=response['final_url'],route='exact_recorded_original_2020_snapshot_alias_JSON',
            raw_source_path=relative(raw_path),raw_source_sha256=sha(raw_path),snapshot_release='2020-07-16',
            snapshot_path=path,source_alias_id=original['_id'],snapshot_row_proof=item,
            identity_proof=proof,publication_map_sha256=groups.revision,
            target_aliases=[r['_id']for r in target['aliases']])
        return publish(target,parsed,record,provenance,original['_id'],'verified_original_snapshot')
    else:
        # Exact snapshot copies were preferred. A prior known paywall is evidence
        # to retain unknown, not a reason to repeat requests against its block.
        negative=known_negative(target)
        if negative:
            record.update(reason=negative['reason'],known_negative_evidence=negative,completed_utc=base.utc())
            save(checkpoint(group),record);return record
        tried=set()
        for original in target['aliases']:
            matches=[row for o,row,item in rows if o['_id']==original['_id']]
            expected=base.merge_ids(corpus_ids(original),*(archive.row_ids(r)for r in matches))
            if any(len(v)>1 for v in expected.values()):continue
            if not base.tokens(expected):continue
            signature=tuple(sorted(base.tokens(expected)))
            if signature in tried:continue
            tried.add(signature)
            query_row=dict(paper_id=original['_id'],title=original['title'],identifiers=expected,
                original_metadata=original.get('metadata')or{},local_title_candidates=[])
            result=base.retrieve(query_row,official,'new_target_metadata_inventory',sha(HERE/'protocol.json'))
            attempt=dict(route='official_PMC_EuropePMC',source_alias_id=original['_id'],record=result)
            record['attempts'].append(attempt)
            if any(s.get('http_status')==429 for s in result.get('request_log',[])):
                record['reason']='Public service rate limited; no alternate route used to evade.';break
            if result['status']!='accessible':continue
            p=FETCH/result['parsed_source_path'];assert sha(p)==result['provenance']['parsed_sha256']
            parsed=read(p)
            provenance=dict(source_url=result['provenance']['final_url'],route=result['provenance']['route'],
                raw_source_path=relative(FETCH/result['provenance']['raw_path']),raw_source_sha256=result['provenance']['raw_sha256'],
                fetched_source_record=result,source_alias_id=original['_id'],publication_map_sha256=groups.revision,
                target_aliases=[r['_id']for r in target['aliases']],
                version_limit='Known later/revised versions rejected; no byte-identical original-snapshot claim for current official XML.')
            return publish(target,parsed,record,provenance,original['_id'],'verified_official_primary_XML')
    record['completed_utc']=base.utc();save(checkpoint(group),record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--limit',type=int,default=None);args=parser.parse_args()
    if args.limit is not None and args.limit<0:parser.error('limit must be nonnegative')
    FETCH.mkdir(parents=True,exist_ok=True)
    groups=PublicationGroups.load(HERE.parent/'grouping_v2/groups.json')
    targets=read(HERE/'retrieval_targets.json')if(HERE/'retrieval_targets.json').exists()else[]
    unique={r['publication_group']:r for r in targets};pending=[]
    for group,target in sorted(unique.items()):
        p=checkpoint(group)
        if p.exists():
            old=read(p)
            if old['status']=='accessible':assert sha(BASE/old['source_path'])==old['source_sha256']
            continue
        pending.append(target)
    if args.limit is not None:pending=pending[:args.limit]
    needed={r['_id']for t in pending for r in t['aliases']};cache=metadata_rows(needed)
    allowed={path for rows in cache.values()for item in rows for key in ['pmc_json_files','pdf_json_files']
             for path in archive.split_values(item['row'].get(key))}
    snapshot=SnapshotFetcher(allowed);official=OfficialFetcher();processed=[]
    for target in pending:
        result=retrieve(target,cache,groups,snapshot,official);processed.append(result)
        print(json.dumps(dict(publication_group=target['publication_group'],status=result['status'],reason=result.get('reason'),
            processed=len(processed),remaining=len(pending)-len(processed))),flush=True)
    records=[read(checkpoint(group))for group in unique if checkpoint(group).exists()]
    summary=dict(status='finite_pass_complete',target_publications=len(unique),new_groups_attempted=len(processed),
        pending_unattempted_groups=sum(not checkpoint(group).exists()for group in unique),
        status_counts=dict(Counter(r['status']for r in records)),paid_API_calls=0,old_files_modified=False,
        source_recipe_sha256=sha(Path(__file__)),publication_map_sha256=groups.revision)
    save(HERE/'source_acquisition_progress.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
