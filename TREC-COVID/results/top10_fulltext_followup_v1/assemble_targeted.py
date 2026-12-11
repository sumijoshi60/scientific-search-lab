"""Bind independently retrieved sources to the five frozen null pairs."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import unicodedata

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
OLD=HERE.parent/'fulltext_judging_v1'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):return ''.join(c for c in unicodedata.normalize('NFKD',x).casefold() if c.isalnum())
def write(p,x):
    text=json.dumps(x,indent=2,ensure_ascii=False)+'\n'
    if p.exists():assert read(p)==x,('Existing object changed',str(p))
    else:p.write_text(text)

def main():
    protocol=read(HERE/'protocol.json')
    inventory={r['paper_id']:r for r in read(OLD/'inventory.json')}
    targets={r['paper_id']:r for r in read(OLD/'cord_metadata_targets.json')}
    supplements=read(OLD/'snapshot_identifier_supplements.json')['papers']
    mapping=read(HERE/'private_packet_mapping.json')
    record_by_paper={pid:m for m in mapping for pid in m['paper_ids']}
    unavailable=read(HERE/'retrieval_records/epidural_timing.json')
    bindings=[];patch=[];audits=[]
    for eligible in protocol['eligible_pairs']:
        qid,pid=eligible['query_id'],eligible['paper_id']
        original=inventory[pid]
        metadata=targets[pid]
        assert metadata['title_verified'] and all(norm(r['title'])==norm(original['title']) for r in metadata['snapshot_rows'])
        if pid not in record_by_paper:
            assert pid in unavailable['paper_ids'] and unavailable['source_status']=='unavailable'
            record=dict(paper_id=pid,query_id=qid,status='unavailable',usable_for_judging=False,
                original_title=original['title'],original_identifiers=original['identifiers'],
                group_record_path='retrieval_records/epidural_timing.json',
                group_record_sha256=sha(HERE/'retrieval_records/epidural_timing.json'),
                null_reason=unavailable['null_reason'],paid_API_calls=0)
            write(HERE/'retrieval_records'/f'{pid}.json',record)
            patch.append(dict(query_id=qid,paper_id=pid,grade=None,status='needs_review',evidence_excerpt='',
                rationale='The exact publication is identified, but publisher access requires payment and no verified public full-text manuscript was found.',
                uncertainty='Relevance remains unknown; title, metadata and citing-paper descriptions were not substituted for the source body.',
                evidence_scope='full_text_not_retrieved_or_unverified'))
            continue
        m=record_by_paper[pid];source_path=BASE/m['source_path'];source=read(source_path)
        assert sha(source_path)==m['source_sha256'] and source['completeness']['substantive_body']
        assert not source['version_risks'] and norm(source['title'])==norm(original['title'])
        expected=supplements[pid]
        assert expected['status']=='supported' and not expected['conflicts']
        for kind in ('pmcids','pmids','dois'):
            a=set(expected['resolved_identifiers'][kind]);b=set(source['identifiers'][kind])
            assert not(a and b and not a.intersection(b)),(pid,kind)
        assert set(expected['resolved_identifiers']['dois']) & set(source['identifiers']['dois'])
        group_path=HERE/m['group_record'];group=read(group_path)
        if qid=='DRAFT-22':
            selected=group['selected'];raw_path=HERE/selected['raw_source_path']
            assert sha(raw_path)==selected['raw_source_sha256']
            assert group['identity_verified'] and group['version_verified']
            assert source['archive_identity_proof']['identity_verified']
            assert expected['direct_pmcids']==source['identifiers']['pmcids']
            assert source['identifiers']['dois']==['10.1111/anae.15122']
            url=selected['source_url']
            identity_basis='Original snapshot alias UID/title/authors/PMCID/DOI and internal parse ID agree with the frozen target metadata binding.'
            version_basis='Exact recorded original 2020-07-16 snapshot object; no later-version substitution.'
            raw_kind='original_snapshot_JSON_bytes'
        else:
            raw_path=HERE/group['raw_web_text_path']
            assert sha(raw_path)==group['raw_web_text_sha256']
            assert group['identity_verified'] and group['version_verified_to_recorded_publication']
            raw=raw_path.read_text();flat=' '.join(raw.split())
            assert norm(source['title']) in norm(raw) and 'Gareth Iacobucci' in raw
            assert '10.1136/bmj.m2639' in raw and 'Published: 01 July 2020' in raw
            assert all(' '.join(b['text'].split()) in flat for b in source['blocks'])
            assert source['completeness']['source_reported_pages']==1
            assert source['completeness']['all_reported_pdf_text_lines_preserved']==46
            url=group['primary_url']
            identity_basis='Complete primary-publisher one-page PDF web extraction has exact original title, DOI, author and 1 July 2020 date; duplicate target identities corroborated by frozen author/DOI alias metadata.'
            version_basis='Text identifies the original 2020 publication with no explicit revision notice. The 2025 download footer is not a revision date. Binary identity to the 2020 snapshot is not claimed.'
            raw_kind='complete_primary_PDF_web_extracted_text_not_PDF_binary'
        judgment_path=HERE/'judgments'/f"{m['packet_id']}.json"
        rows=read(judgment_path);packet=read(HERE/'judge_packets'/f"{m['packet_id']}.json")
        assert len(rows)==len(packet['questions'])==1
        decision=rows[0];assert decision['packet_id']==m['packet_id'] and decision['query_id']==qid
        assert decision['grade'] in (0,1,2,None) and not isinstance(decision['grade'],bool)
        assert decision['status']==('needs_review' if decision['grade'] is None else 'graded')
        blocks={b['locator']:b for b in source['blocks']}
        if decision['grade'] is not None:
            assert decision['source_locator'] in blocks and decision['evidence_excerpt'] in blocks[decision['source_locator']]['text']
            assert 0<len(decision['evidence_excerpt'].split())<=25
        record=dict(paper_id=pid,query_id=qid,status='accessible',usable_for_judging=True,
            original_title=original['title'],original_identifiers=original['identifiers'],
            parsed_source_path=m['source_path'],parsed_source_sha256=m['source_sha256'],source_url=url,
            identity_verified=True,version_verified=True,identity_basis=identity_basis,version_basis=version_basis,
            source_completeness=source['completeness'],raw_source_kind=raw_kind,
            raw_source_path=str(raw_path.relative_to(BASE)),raw_source_sha256=sha(raw_path),
            group_record_path=m['group_record'],group_record_sha256=sha(group_path),
            frozen_target_snapshot_metadata=metadata,frozen_identifier_binding=expected,
            source_and_rank_masked_judging=True,paid_API_calls=0)
        record_path=HERE/'retrieval_records'/f'{pid}.json';write(record_path,record)
        binding=dict(paper_id=pid,source_path=m['source_path'],source_sha256=m['source_sha256'],source_url=url,
            identity_verified=True,version_verified=True,retrieval_record_path=str(record_path.relative_to(BASE)),
            retrieval_record_sha256=sha(record_path));bindings.append(binding)
        item={k:deepcopy(decision[k]) for k in ('query_id','grade','status','evidence_excerpt','rationale','uncertainty')}
        item.update(paper_id=pid,evidence_scope='verified_full_text',source_path=m['source_path'],
            source_sha256=m['source_sha256'],source_url=url,source_locator=decision['source_locator'])
        patch.append(item)
        audits.append(dict(paper_id=pid,source_identity_verified=True,version_basis=version_basis,
            original_identifiers_preserved=True,raw_source_kind=raw_kind,raw_source_sha256=sha(raw_path),
            source_sha256=m['source_sha256'],source_record_sha256=sha(record_path),
            judgment_sha256=sha(judgment_path),judgment_quote_exact_and_short=True))
    assert len(patch)==5 and len({(r['query_id'],r['paper_id'])for r in patch})==5
    write(HERE/'evidence_sources.json',bindings);write(HERE/'targeted_patch.json',patch)
    write(HERE/'source_and_judging_verification.json',dict(status='passed',targeted_pairs=5,
        verified_source_paper_bindings=len(bindings),masked_source_packets=len(mapping),
        assigned_packet_judgments_complete=True,source_audits=audits,paid_API_calls=0,
        rawPDF_binary_identity_claimed_for_BMJ=False,search_rankings_or_settings_changed=False))
    print(json.dumps(dict(targeted_pairs=5,newly_graded=sum(r['grade'] is not None for r in patch),
        still_unknown=sum(r['grade'] is None for r in patch))))

if __name__=='__main__':main()
