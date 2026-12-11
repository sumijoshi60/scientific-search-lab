"""Incremental, source-masked top-ten judging; never calls a model or the network."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
RUN = HERE.parent/'full50_v1'
LABELS = ROOT/'results/top10_fulltext_followup_v1/ai_relevance_judgments_v3.json'
GUIDES = ROOT/'results/ai_judging_full_v1/effective_guides.json'
GROUPS = HERE.parent/'grouping_v2/groups.json'
sys.path.insert(0,str(ROOT))
from publication_identity import PublicationGroups


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def object_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def relative(path): return str(Path(path).resolve().relative_to(BASE.resolve()))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,ensure_ascii=False)+'\n'
    if path.exists() and path.read_text()==text:return
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(text);tmp.replace(path)
def immutable(path,value):
    if Path(path).exists():
        assert read(path)==value,('Published evidence or packet changed',str(path))
    else:write(path,value)
def source_path(value):
    p=Path(value)
    return p.resolve() if p.is_absolute() else (BASE/p).resolve()


def validate_source_binding(source,group,groups):
    assert source['identity_verified'] is True and source['version_verified'] is True
    p=source_path(source['source_path'])
    assert p.is_relative_to(ROOT.resolve()) and sha(p)==source['source_sha256']
    if source.get('source_document_id'):
        assert groups.group_for(source['source_document_id'])==group
    origin=source['source_origin']
    if origin=='prior_verified_binding':
        assert sha(source_path(source['prior_binding_path']))==source['prior_binding_sha256']
        assert sha(source_path(source['prior_retrieval_record_path']))==source['prior_retrieval_record_sha256']
    elif origin=='parent_verified_fulltext_override':
        record_path=source_path(source['override_record_path'])
        assert record_path.is_relative_to((HERE/'retrieval_records').resolve())
        assert sha(record_path)==source['override_record_sha256']
        record=read(record_path)
        assert record['publication_group']==group and record['status']=='accessible'
        assert record['identity_verified'] is True and record['version_verified'] is True
        assert source_path(record['source_path'])==p and record['source_sha256']==sha(p)
    else:
        assert origin=='verified_original_corpus_alias'
        assert p.is_relative_to((HERE/'sources').resolve())
        document=read(p)
        assert document['provenance']['corpus_sha256']==groups.manifest['corpus_sha256']
        assert document['source_document_id']==source['source_document_id']
    return read(p)


def initialize():
    for name in ['sources','retrieval_records','judge_packets','judgments']:(HERE/name).mkdir(parents=True,exist_ok=True)
    protocol=dict(status='prospective_top10_unknown_only_evidence_extension',
        baseline_labels=relative(LABELS),baseline_labels_sha256=sha(LABELS),
        frozen_guides=relative(GUIDES),frozen_guides_sha256=sha(GUIDES),
        publication_groups=relative(GROUPS),publication_groups_sha256=sha(GROUPS),
        eligibility='Union of raw Haiku top10 and top10 after stable publication collapse of each full100 ranking, for both fixed variants.',
        known_label_policy='An agreeing known alias grade resolves a publication; conflicting known alias grades remain unknown and are excluded from new grading.',
        source_policy='Prefer prior identity/version-verified full text. Otherwise use the most informative original corpus abstract from a verified publication alias. Never grade from title or search snippets alone. Insufficient evidence stays null. A null abstract judgment may be supplemented by verified full text.',
        preservation='Every existing non-null judgment and every non-target row is preserved exactly; all old pairs retained. Old source files, labels and rankings are read-only.',
        masked_judging='One immutable query/publication packet; no ranks, method, corpus IDs, source URL or old labels. AI-only; no human validation.',
        no_new_inference_or_paid_API_calls=True)
    immutable(HERE/'protocol.json',protocol)
    return protocol


def stable_publication_top10(ranking,groups):
    seen=set();ids=[]
    for doc in ranking:
        group=groups.group_for(doc)
        if group not in seen:
            seen.add(group);ids.append(doc)
            if len(ids)==10:break
    return ids


def read_runs(groups,guides):
    targets={};run_hashes={};completed=[]
    for number in range(1,51):
        qid=f'DRAFT-{number:02}'
        for variant in ['reference','deduplicated']:
            path=RUN/'queries'/f'{qid}_{variant}.json'
            if not path.exists():continue
            r=read(path)
            assert r['query_id']==qid and r['query']==guides[qid]['question']
            ids=r['rankings']['haiku']
            assert len(ids)==len(set(ids))==100
            completed.append((qid,variant));run_hashes[relative(path)]=sha(path)
            eligibility=defaultdict(list)
            for rank,doc in enumerate(ids[:10],1):eligibility[doc].append(dict(variant=variant,view='raw_top10',rank=rank))
            for rank,doc in enumerate(stable_publication_top10(ids,groups),1):
                eligibility[doc].append(dict(variant=variant,view='stable_collapsed_top10',rank=rank))
            for doc,positions in eligibility.items():
                group=groups.group_for(doc);key=qid+'|'+group
                target=targets.setdefault(key,dict(target_key=key,query_id=qid,publication_group=group,
                    returned_paper_ids=[],eligibility_positions=[],publication_alias_ids=groups.aliases(doc)))
                if doc not in target['returned_paper_ids']:target['returned_paper_ids'].append(doc)
                target['eligibility_positions'].extend(dict(paper_id=doc,**p)for p in positions)
    return targets,run_hashes,completed


def known_group_labels(baseline,groups):
    by_group=defaultdict(list)
    for r in baseline:by_group[(r['query_id'],groups.group_for(r['paper_id']))].append(r)
    return by_group


def hydrate(ids):
    found={}
    if not ids:return found
    with(ROOT/'data/raw/corpus.jsonl').open()as stream:
        for line in stream:
            r=json.loads(line)
            if r['_id'] in ids:found[r['_id']]=r
    assert set(found)==set(ids),'Eligible corpus identity missing from frozen corpus'
    return found


def cached_fulltext_sources(groups):
    result=defaultdict(list)
    for binding_path in [ROOT/'results/fulltext_judging_v1/evidence_sources.json',ROOT/'results/top10_fulltext_followup_v1/evidence_sources.json']:
        for b in read(binding_path):
            assert b['identity_verified'] is True and b['version_verified'] is True
            p=source_path(b['source_path']);record=source_path(b['retrieval_record_path'])
            assert sha(p)==b['source_sha256'] and sha(record)==b['retrieval_record_sha256']
            d=read(p)
            assert d['completeness']['substantive_body'] and not d.get('version_risks')
            result[groups.group_for(b['paper_id'])].append(dict(source_path=relative(p),source_sha256=sha(p),
                source_scope='verified_full_text',source_url=b['source_url'],source_document_id=b['paper_id'],
                identity_verified=True,version_verified=True,source_origin='prior_verified_binding',
                prior_binding_path=relative(binding_path),prior_binding_sha256=sha(binding_path),
                prior_retrieval_record_path=relative(record),prior_retrieval_record_sha256=sha(record),
                completeness=deepcopy(d['completeness']),
                priority=[0 if str(d.get('route','')).startswith('original_CORD19') else 1,
                    -int(d['completeness'].get('body_word_count',0)),len(d['completeness'].get('missing_table_ids',[])),sha(p)]))
    return result


def override_source(group):
    path=HERE/'retrieval_records'/(hashlib.sha256(group.encode()).hexdigest()[:24]+'.json')
    if not path.exists():return None,None
    r=read(path);assert r['publication_group']==group
    if r['status']!='accessible':return None,r
    assert r['identity_verified'] is True and r['version_verified'] is True
    p=source_path(r['source_path'])
    assert p.is_relative_to((HERE/'sources').resolve()) and sha(p)==r['source_sha256']
    d=read(p);assert d['completeness']['substantive_body'] and not d.get('version_risks')
    return dict(source_path=relative(p),source_sha256=sha(p),source_scope='verified_full_text',
        source_url=r['source_url'],source_document_id=r.get('source_document_id'),identity_verified=True,
        version_verified=True,source_origin='parent_verified_fulltext_override',
        override_record_path=relative(path),override_record_sha256=sha(path),completeness=d['completeness']),r


def abstract_source(target,records,groups):
    usable=[]
    for doc in target['publication_alias_ids']:
        r=records[doc];text=(r.get('text')or'').strip()
        if text.casefold() not in {'','nan','none','null','no abstract','no abstract available','not available'}:
            usable.append(r)
    if not usable:return None
    r=min(usable,key=lambda x:(-len((x.get('text')or'').strip()),x['_id']))
    text=r['text'].strip()
    doc=dict(schema_version=1,source_kind='original_corpus_title_and_abstract',title=r.get('title')or'',
        source_document_id=r['_id'],blocks=[dict(locator='/abstract',kind='abstract',section_path=['Abstract'],text=text)],
        completeness=dict(abstract_present=True,abstract_words=len(text.split()),full_text_available=False),
        provenance=dict(corpus_path=relative(ROOT/'data/raw/corpus.jsonl'),corpus_sha256=groups.manifest['corpus_sha256'],
            original_record_sha256=object_sha(r),original_metadata=r.get('metadata')or{}))
    checksum=object_sha(doc);path=HERE/'sources'/('abstract_'+checksum+'.json');immutable(path,doc)
    return dict(source_path=relative(path),source_sha256=sha(path),source_scope='title_and_abstract',source_url=None,
        source_document_id=r['_id'],identity_verified=True,version_verified=True,
        source_origin='verified_original_corpus_alias',completeness=doc['completeness'])


def check_packet(packet,rows):
    assert isinstance(rows,list) and len(rows)==len(packet['questions'])
    expected={q['query_id']for q in packet['questions']}
    assert {r['query_id']for r in rows}==expected and len({r['query_id']for r in rows})==len(rows)
    blocks={b['locator']:b for b in packet['blocks']};assert len(blocks)==len(packet['blocks'])
    for r in rows:
        assert r['packet_id']==packet['packet_id']
        grade=r['grade'];assert grade is None or type(grade)is int and grade in [0,1,2]
        assert r['status']==('needs_review'if grade is None else'graded')
        assert all(isinstance(r[k],str)for k in ['evidence_excerpt','source_locator','rationale','uncertainty'])
        assert r['rationale'].strip() and len(r['evidence_excerpt'].split())<=25
        if grade is not None or r['evidence_excerpt']:
            assert r['evidence_excerpt'].strip() and r['source_locator']in blocks
            block=blocks[r['source_locator']]
            assert r['evidence_excerpt']in block['text'] and block['kind']not in ['title','reference','references']
            if packet['evidence_scope']=='verified_full_text':assert block['kind']!='abstract'
    return {r['query_id']:r for r in rows}


def packet_source(target,source,guides):
    d=read(source_path(source['source_path']));qid=target['query_id']
    checksum=object_sha(dict(source_sha256=source['source_sha256'],query_id=qid,guide=guides[qid]))
    packet_id='JG-'+checksum[:20]
    blocks=[{k:deepcopy(b[k])for k in ['locator','kind','section_path','text','rows','table_content_available']if k in b}for b in d['blocks']]
    packet=dict(packet_id=packet_id,title=d['title'],evidence_scope=source['source_scope'],
        completeness=deepcopy(d['completeness']),publication_history=deepcopy(d.get('publication_history',[])),
        blocks=blocks,questions=[dict(query_id=qid,question=guides[qid]['question'],guide=guides[qid])])
    immutable(HERE/'judge_packets'/f'{packet_id}.json',packet)
    return packet_id


def build(finalize=False):
    protocol=initialize();groups=PublicationGroups.load(GROUPS);baseline=read(LABELS);guides=read(GUIDES)
    by_group=known_group_labels(baseline,groups);by_pair={(r['query_id'],r['paper_id']):r for r in baseline}
    targets,run_hashes,completed=read_runs(groups,guides)
    eligible=[];resolved=[];conflicts=[]
    for key,t in sorted(targets.items()):
        prior=by_group.get((t['query_id'],t['publication_group']),[]);known={r['grade']for r in prior if r['grade']is not None}
        if len(known)>1:
            conflicts.append(dict(**t,known_alias_rows=prior,reason='Existing known alias grades disagree; no automatic regrading.'));continue
        if known:
            resolved.append(dict(target_key=key,grade=next(iter(known))));continue
        ids=set(t['returned_paper_ids'])|{r['paper_id']for r in prior if r['grade']is None}
        t['eligible_pairs']=[dict(query_id=t['query_id'],paper_id=d,was_existing=(t['query_id'],d)in by_pair,
            was_returned=d in t['returned_paper_ids'])for d in sorted(ids)]
        eligible.append(t)
    needed={d for t in eligible for d in t['publication_alias_ids']};records=hydrate(needed)
    fulltexts=cached_fulltext_sources(groups)
    locks=read(HERE/'source_locks.json')if(HERE/'source_locks.json').exists()else{}
    sources={};mapping=[];retrieval=[]
    for t in eligible:
        group,key=t['publication_group'],t['target_key'];override,attempt=override_source(group)
        candidates=fulltexts.get(group,[])
        source=override or (min(candidates,key=lambda s:s['priority'])if candidates else None)
        source=source or abstract_source(t,records,groups)
        lock=locks.get(key)
        if lock:
            old_packet=read(HERE/'judge_packets'/f"{lock['packet_id']}.json")
            jp=HERE/'judgments'/f"{lock['packet_id']}.json"
            previous=check_packet(old_packet,read(jp))[t['query_id']]if jp.exists()else None
            if (previous and previous['grade']is not None)or not source:
                source=lock['source']
            elif previous is None:
                # Do not change a source while a judge may be reading it.
                source=lock['source']
            elif lock['source']['source_scope']=='verified_full_text' and not override:
                source=lock['source']
        if source:
            validate_source_binding(source,group,groups)
            sid=packet_source(t,source,guides)
            locks[key]=dict(packet_id=sid,source=source)
            sources[key]=source
            mapping.append(dict(packet_id=sid,target_key=key,query_id=t['query_id'],publication_group=group,
                eligible_pairs=t['eligible_pairs'],source=source))
            t['selected_packet_id']=sid;t['selected_source_scope']=source['source_scope']
        else:t['selected_packet_id']=None;t['selected_source_scope']=None
        if (not source or (HERE/'judgments'/f"{t.get('selected_packet_id')}.json").exists()and
                check_packet(read(HERE/'judge_packets'/f"{t['selected_packet_id']}.json"),read(HERE/'judgments'/f"{t['selected_packet_id']}.json"))[t['query_id']]['grade']is None):
            retrieval.append(dict(publication_group=group,query_id=t['query_id'],title=records[t['publication_alias_ids'][0]].get('title'),
                aliases=[records[d]for d in t['publication_alias_ids']],target_key=key,
                reason='No usable text'if not source else'Initial source could not establish relevance',
                prior_override=attempt,cached_fulltext_available=bool(candidates)))
    write(HERE/'inventory.json',eligible);write(HERE/'known_resolved_groups.json',resolved);write(HERE/'conflicting_groups.json',conflicts)
    write(HERE/'source_locks.json',locks);write(HERE/'source_index.json',sources);write(HERE/'private_packet_mapping.json',mapping)
    write(HERE/'retrieval_targets.json',retrieval);write(HERE/'ranking_inputs_sha256.json',run_hashes)
    progress=dict(completed_searches=len(completed),expected_searches=100,queries_seen=len({q for q,v in completed}),
        top10_union_publication_questions=len(targets),already_resolved_groups=len(resolved),conflicting_groups=len(conflicts),
        eligible_unknown_groups=len(eligible),eligible_pairs=sum(len(t['eligible_pairs'])for t in eligible),
        source_packets=len(mapping),retrieval_target_pairs=len(retrieval),source_scope_counts=dict(Counter(s['source_scope']for s in sources.values())))
    write(HERE/'progress.json',progress)
    if finalize:
        assert len(completed)==100,'All100 fixed full50 search files must be ready before finalization'
        flag=dict(status='collection_complete',progress=progress,
            frozen_inputs_sha256={relative(p):sha(p)for p in [HERE/'inventory.json',HERE/'source_index.json',HERE/'private_packet_mapping.json',LABELS,GUIDES,GROUPS]},
            ranking_inputs_sha256=run_hashes)
        immutable(HERE/'collection_complete.json',flag)
    print(json.dumps(progress),flush=True)
    return progress


def validate():
    mapping=read(HERE/'private_packet_mapping.json');pending=[];errors={};valid={}
    for m in mapping:
        pid=m['packet_id'];path=HERE/'judgments'/f'{pid}.json'
        if not path.exists():pending.append(pid);continue
        try:valid[pid]=check_packet(read(HERE/'judge_packets'/f'{pid}.json'),read(path))
        except Exception as exc:errors[pid]=repr(exc)
    result=dict(packets=len(mapping),validated=len(valid),pending=pending,errors=errors)
    print(json.dumps(result),flush=True)
    return valid,result


def assemble():
    protocol=initialize();flag=read(HERE/'collection_complete.json')
    for name,digest in {**flag['frozen_inputs_sha256'],**flag['ranking_inputs_sha256']}.items():assert sha(BASE/name)==digest,('Sealed input changed',name)
    valid,status=validate();assert not status['pending']and not status['errors']
    baseline=read(LABELS);groups=PublicationGroups.load(GROUPS)
    old={(r['query_id'],r['paper_id']):r for r in baseline};merged=deepcopy(baseline)
    positions={(r['query_id'],r['paper_id']):i for i,r in enumerate(merged)}
    eligible=read(HERE/'inventory.json');mapping={m['target_key']:m for m in read(HERE/'private_packet_mapping.json')}
    changes=[];outputs=[]
    for t in eligible:
        m=mapping.get(t['target_key']);decision=valid[m['packet_id']][t['query_id']]if m else None
        source=m['source']if m else None
        if source:validate_source_binding(source,t['publication_group'],groups)
        for pair in t['eligible_pairs']:
            key=pair['query_id'],pair['paper_id'];assert groups.group_for(key[1])==t['publication_group']
            assert key not in old or old[key]['grade']is None
            if key in old and(not decision or decision['grade']is None):continue
            row=deepcopy(old[key])if key in old else dict(query_id=key[0],paper_id=key[1])
            if decision:
                row.update({k:deepcopy(decision[k])for k in ['packet_id','grade','status','evidence_excerpt','rationale','uncertainty']})
                row.update(source_path=source['source_path'],source_sha256=source['source_sha256'],source_url=source['source_url'],
                    source_locator=decision['source_locator'],evidence_scope=source['source_scope'])
            else:row.update(grade=None,status='needs_review',evidence_excerpt='',rationale='No adequate verified source obtained.',
                            uncertainty='Relevance remains unknown.',evidence_scope='unavailable')
            row.update(assessor_type='AI',human_validated=False,assessment_source=relative(HERE/'judgments'/f"{m['packet_id']}.json")if m else None,
                publication_alias_binding=dict(publication_group=t['publication_group'],source_document_id=source.get('source_document_id')if source else None,
                    target_paper_id=key[1],publication_map_sha256=sha(GROUPS)))
            if key in positions:merged[positions[key]]=row
            else:positions[key]=len(merged);merged.append(row)
            changes.append(dict(query_id=key[0],paper_id=key[1],grade=row['grade'],was_existing=key in old,
                target_key=t['target_key'],source=source,packet_id=m['packet_id']if m else None))
    assert len(merged)==len({(r['query_id'],r['paper_id'])for r in merged})
    indexed={(r['query_id'],r['paper_id']):r for r in merged}
    assert set(old)<=set(indexed)
    preserved=[r for r in baseline if r['grade']is not None]
    assert all(indexed[(r['query_id'],r['paper_id'])]==r for r in preserved)
    changed_keys={(r['query_id'],r['paper_id'])for r in changes}
    assert all(indexed[k]==r for k,r in old.items()if k not in changed_keys)
    write(HERE/'ai_relevance_judgments_v4.json',merged)
    import csv
    fields=list(dict.fromkeys(k for r in merged for k in r))
    for name,rows in [('ai_relevance_judgments_v4.csv',merged),('ungraded_v4.csv',[r for r in merged if r['grade']is None])]:
        with(HERE/name).open('w',newline='')as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerows({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else v for k,v in r.items()}for r in rows)
    with(HERE/'ai_qrels_v4.tsv').open('w',newline='')as f:
        csv.writer(f,delimiter='\t',lineterminator='\n').writerows((r['query_id'],0,r['paper_id'],r['grade'])for r in merged if r['grade']is not None)
    write(HERE/'judgment_changes.json',changes)
    verification=dict(status='passed',baseline_pairs=len(baseline),output_pairs=len(merged),
        preserved_non_null_dictionaries=len(preserved),all_old_pairs_retained=True,all_non_target_dictionaries_preserved=True,
        new_pairs=len(merged)-len(baseline),new_non_null_pairs=sum(r['grade']is not None and not r['was_existing']for r in changes),
        resolved_existing_nulls=sum(r['grade']is not None and r['was_existing']for r in changes),
        baseline_unknown=sum(r['grade']is None for r in baseline),remaining_unknown=sum(r['grade']is None for r in merged),
        unknown_publication_groups_targeted=len(eligible),conflicting_known_groups_excluded=len(read(HERE/'conflicting_groups.json')),
        eligible_group_keys=[t['target_key']for t in eligible],changes=changes,protocol=protocol,
        original_non_null_sha256=object_sha(preserved),baseline_labels_sha256=sha(LABELS),
        output_labels_sha256=sha(HERE/'ai_relevance_judgments_v4.json'),ranking_inputs_sha256=flag['ranking_inputs_sha256'],
        source_index_sha256=sha(HERE/'source_index.json'),private_packet_mapping_sha256=sha(HERE/'private_packet_mapping.json'),
        workflow_sha256=sha(Path(__file__)),assessor_type='AI',human_validated=False,paid_API_calls=0)
    write(HERE/'source_and_merge_verification.json',verification)
    print(json.dumps({k:v for k,v in verification.items()if k not in ['changes','protocol','ranking_inputs_sha256','eligible_group_keys']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['build','validate','assemble']);parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    if args.command=='build':build(args.finalize)
    elif args.command=='validate':validate()
    else:assemble()
