"""Publish the bounded exact-title discovery evidence, without grading."""
from pathlib import Path
import datetime
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[3]
DISC=HERE/'metadata/focused_title_discovery'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rel(p):return str(p.relative_to(BASE))
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def record(group):return HERE/'retrieval_records'/(hashlib.sha256(group.encode()).hexdigest()[:24]+'.json')

now=datetime.datetime.now(datetime.timezone.utc).isoformat()
raw=DISC/'ics_preproof_cached_web_extraction.txt'
lines={int(n):text for n,text in re.findall(r'^L(\d+): ?(.*)$',raw.read_text(),re.M)}
assert set(lines)==set(range(208))
title='Use of inhaled corticosteroids in asthma and COVID-19 : Keep calm and carry on'
assert lines[33]==title and 'Lipworth' in lines[35] and 'Chan' in lines[35] and 'Kuo' in lines[35]
assert lines[38]=='DOI: https://doi.org/10.1016/j.anai.2020.06.026'
assert '15 June 2020' in lines[45] and '9 June 2020' in lines[44]
alias=read(HERE/'metadata/public_source_fetches/alias_metadata.json')['pkkgpl17'][0]
assert alias['row']['title']==title
assert alias['row']['authors']=='Lipworth, Brian; Chan, Rory; RuiWen Kuo, Chris'
assert alias['row']['who_covidence_id']=='#32585180'
snapshot=HERE.parents[1]/'fulltext_judging_v1/metadata/cord19_2020-07-16_metadata.csv'
assert sha(snapshot)=='bd93215b369d586169b119a7f51a6cf4c61485c68fa8a88ae99abe181393c16b'
blocks=[dict(locator='web:L33',kind='title',section_path=['Title'],text=title)]
def paragraph(start,end,kind='paragraph',section='Main text'):
    # Retain source wording and punctuation; remove only printed manuscript line
    # numbers and explicitly identified running/page headers.
    text=[];numbers=[]
    for i in range(start,end+1):
        s=lines[i]
        m=re.match(r'^(\d+)\s+(.*)$',s)
        if m and int(m[1]) in range(1,77):
            numbers.append(int(m[1]));text.append(m[2])
    assert text
    blocks.append(dict(locator=f'web:L{start}-L{end}',kind=kind,section_path=[section],
        text=' '.join(text),manuscript_line_numbers=numbers,web_line_range=[start,end]))
paragraph(79,97)
paragraph(98,109)
paragraph(110,126)
paragraph(127,141)
paragraph(142,150)
paragraph(153,165,'caption','Figure legend')
covered=[x for b in blocks[1:]for x in b['manuscript_line_numbers']]
assert set(covered)==set(range(1,67))|set(range(69,77)) and len(covered)==len(set(covered))
body=' '.join(b['text']for b in blocks if b['kind']=='paragraph')
source=dict(schema_version=1,source_kind='primary_publisher_PDF_cached_web_extracted_text',
    title=title,identifiers=dict(pmcids=[],pmids=['32585180'],dois=['10.1016/j.anai.2020.06.026']),
    authors=['Brian Lipworth','Rory Chan','Chris RuiWen Kuo'],
    route='primary_publisher_original_2020_preproof_web_extraction',blocks=blocks,version_risks=[],
    publication_history=[dict(type='received',date='2020-05-18'),dict(type='revised_before_acceptance',date='2020-06-09'),dict(type='accepted',date='2020-06-15')],
    completeness=dict(substantive_body=True,body_word_count=len(body.split()),
        body_character_count=len(body),abstract_only=False,body_manuscript_lines_preserved='1-66',
        figure_caption_manuscript_lines_preserved='69-76',raw_web_extraction_reported_lines=208,
        all_reported_web_extraction_lines_preserved=True,complete_original_PDF_claimed=False,
        original_PDF_binary_obtained=False,source_reported_PDF_page_count=None,
        missing_table_ids=[],tables_present_in_available_extraction=False,
        missing_figures=['Figure graphic: not visually verified; only its written legend is included.'],
        screenshot_verification='Attempted primary PDF screenshots for pages0,3,7; web tool returned cache miss for each. No visual geometry or image contents inferred.',
        limitations=['Text was recovered from the web tool cached primary PDF extraction, not PDF bytes.',
            'The figure graphic and its machine-described relationships were excluded because screenshots were unavailable.',
            'Full original PDF layout/page completeness and byte identity to the2020 snapshot are not claimed.']),
    source_acquisition_provenance=dict(raw_source_path=rel(raw),raw_source_sha256=sha(raw),
        source_url='https://www.annallergy.org/article/S1081120620304336/pdf#page=2',
        raw_source_kind='cached_primary_PDF_web_extracted_text_not_PDF_binary',
        web_tool_report='application/pdf;208 numbered extraction lines; original pre-proof text with 2020 received/revised/accepted dates',
        binary_PDF_sha256=None,binary_identity_to_2020_snapshot_claimed=False,
        frozen_snapshot_row=alias,snapshot_path=rel(snapshot),snapshot_sha256=sha(snapshot),
        identity_basis='Exact original title and all three authors match the frozen2020 metadata; frozen WHO identifier#32585180 matches primary PubMedPMID32585180; pre-proof DOI10.1016/j.anai.2020.06.026 matches the public Dundee repository record.',
        version_basis='Original title/2020 received-May18,revised-June9,accepted-June15 pre-proof identified explicitly. Current PMC version with expanded title/body was not substituted. The2024 Dundee download footer is not a publication revision date.',
        access_basis='Primary web extraction identifies CC-BY-NC-ND4.0 manuscript; Dundee author repository lists licensed accepted manuscript. Direct publisher and repositoryPDF403 responses were not retried or bypassed.'))
source_bytes=(json.dumps(source,indent=2,ensure_ascii=False)+'\n').encode()
source_path=HERE/'sources/newfulltext'/('ics_preproof_'+hashlib.sha256(source_bytes).hexdigest()+'.json')
assert not source_path.exists()or source_path.read_bytes()==source_bytes
source_path.write_bytes(source_bytes)
path=record('id:pkkgpl17');old=read(path)
save(DISC/'ics_prior_unavailable_override.json',old)
logs=[dict(path=rel(p),sha256=sha(p),request=read(p))for p in sorted(DISC.glob('*.json'))if p.name not in ['ics_prior_unavailable_override.json']]
old.update(status='accessible',reason=None,source_path=rel(source_path),source_sha256=sha(source_path),
    source_url=source['source_acquisition_provenance']['source_url'],source_document_id='pkkgpl17',
    identity_verified=True,version_verified=True,source_origin='verified_primary_preproof_web_extraction',
    source_completeness=source['completeness'],completed_utc=now,
    provenance=source['source_acquisition_provenance'],
    focused_title_discovery=dict(request_logs=logs,searches=['Exact original ICS title','Exact DOI and Dundee author repository'],
        screenshot_attempts=[dict(page=p,result='cache_miss',binary_obtained=False)for p in [0,3,7]],
        cached_web_extraction_path=rel(raw),cached_web_extraction_sha256=sha(raw)))
save(path,old)

domestic_path=record('pub:cf423b75cd464c794223a941');domestic=read(domestic_path)
domestic['focused_title_discovery']=dict(completed_utc=now,
    publisher_pdf=dict(url='https://adc.bmj.com/content/archdischild/early/2020/06/01/archdischild-2020-319547.full.pdf',http_status=403,route='web_open',no_retry_or_bypass=True),
    institutional_repository=dict(url='https://www.research.unipd.it/handle/11577/3353441',http_status=403,request_log=[r for r in logs if '3353441'in r['request'].get('requested_url','')]),
    alternate_institutional_record=dict(url='https://www.research.unipd.it/handle/11577/3462201',indexed_record='Exact DOI,title,and authors match; record states no associated files. Web open cache miss. No body obtained.'),
    conclusion='No verified lawful substantive full text obtained in this bounded title-discovery pass; remain unknown. Search snippets were not used as relevance evidence.')
domestic['completed_utc']=now;save(domestic_path,domestic)
save(DISC/'focused_pass_summary.json',dict(completed_utc=now,
    ICS=dict(status='accessible',source_path=rel(source_path),source_sha256=sha(source_path),
        original_preproof_verified=True,body_manuscript_lines='1-66',graphic_unavailable=True),
    domestic_accidents=dict(status='unavailable',reason='PublisherPDF403;repository403 and alternate institutional record lists no files.'),
    paid_API_calls=0,grades_changed=0,search_settings_changed=False,
    old_protected_files_changed=False))
print(json.dumps(dict(source_path=rel(source_path),source_sha256=sha(source_path),body_words=len(body.split()),status='ready_for_parent_build')))
