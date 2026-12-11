"""Extend the frozen AI-judging pilot to all50 questions, without paid calls."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = ROOT / 'results/ai_judging_pilot_v1'
sys.path.insert(0, str(ROOT))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
from postgres_dataset import identity
from quality_experiment_search import QualitySearch


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def protected_files():
    base = ROOT.parent
    paths = set()
    for project in ['TREC-COVID', 'SciFact', 'Country Search']:
        paths.update((base / project).glob('*.py'))
    paths.update(PILOT.rglob('*'))
    paths.update((ROOT / 'results/blind_question_drafts_v1').glob('*'))
    paths.update((ROOT / 'results/blind_judging_guides_v1').glob('*'))
    paths.update((ROOT / 'data/raw/qrels').glob('*'))
    paths.update((ROOT / 'data/index').rglob('*.json'))
    for name in ['data/raw/queries.jsonl', 'results/default_pipeline_v1/configuration.json',
                 'results/ndcg_improvement/selected_lexical.joblib',
                 'results/ndcg_improvement/lexical_summary.json',
                 'resource_pilots/cross_encoder_minilm/model_manifest.json']:
        paths.add(ROOT / name)
    return {str(p.relative_to(base)): sha(p) for p in sorted(paths) if p.is_file()}


def packet(saved, guide):
    q = saved['query_id']
    papers = list(saved['papers'])
    random.Random(20261130 + int(q[-2:])).shuffle(papers)
    rows = [dict(packet_id=f'{q}-P{i:03d}', title=p['title'], abstract=p['text'])
            for i, p in enumerate(papers, 1)]
    mapping = [dict(query_id=q, packet_id=r['packet_id'], paper_id=p['document_id'])
               for r, p in zip(rows, papers)]
    return dict(query_id=q, question=saved['question'], guide=guide, papers=rows), mapping


def main():
    if (HERE / 'collection_complete.json').exists():
        raise FileExistsError('Collection complete; preserve the frozen pool.')
    before = HERE / 'protected_before.json'
    if not before.exists():
        write(before, protected_files())
    old_protocol = json.loads((PILOT / 'protocol.json').read_text())
    qpath = ROOT / 'results/blind_question_drafts_v1/questions.csv'
    gpath = ROOT / 'results/blind_judging_guides_v1/judging_guides.json'
    assert sha(qpath) == old_protocol['source_question_sha256']
    assert sha(gpath) == old_protocol['source_guide_sha256']
    questions = {r['query_id']: r['text'] for r in csv.DictReader(qpath.open())}
    assert len(questions) == 50
    guides = {g['query_id']: g for g in json.loads(gpath.read_text())['guides']}
    guides.update(json.loads((PILOT / 'effective_guides.json').read_text()))
    pilot_ids = old_protocol['pilot_query_ids']
    remaining = [q for q in questions if q not in pilot_ids]
    assert len(remaining) == 45
    protocol = dict(old_protocol, status='prospective_AI_judging_full_collection',
                    all_query_ids=list(questions), new_query_ids=remaining,
                    pilot_reused_without_retrieval_or_regrading=True,
                    scope='Collect and AI-judge the remaining45 questions; preserve existing five. No search evaluation or tuning.',
                    metrics_policy='No search-quality scores in this task. Labels are AI-generated, pool-incomplete and title/abstract based; uncertainty remains ungraded. Later evaluation requires explicit coverage and unjudged handling.',
                    production_changes=False, paid_api_calls=0)
    write(HERE / 'protocol.json', protocol)
    write(HERE / 'effective_guides.json', guides)
    write(HERE / 'assignments.json', {f'judge_{i+1}': remaining[i::3] for i in range(3)})
    instruction = (PILOT / 'judge_instructions.txt').read_text()
    instruction += (
        '\nContinuation: no human review; use the same question guides and title/abstract policy as the pilot. '
        'Default COVID/pandemic context is required. Useful earlier-disease analogues are at most1, otherwise0, '
        'except DRAFT-07 and DRAFT-10 where directly answering general methods can score2. '
        'A small case report can be directly relevant; do not confuse relevance with scientific certainty. '
        'No abstract => null/needs_review under this protocol. Lack of a needed condition can justify1 '
        'when partial relevance is clear; unresolved ambiguity => null. '
        'Read all papers; do not infer grades from keywords or a template. Save one JSON list per question '
        'to judgments/DRAFT-XX.json with all required fields; checkpoint before moving on. '
        'Never read private files, mappings, retrieval code/metrics, previous labels or other agents outputs.\n'
    )
    (HERE / 'judge_instructions.txt').write_text(instruction)
    (HERE / 'judge_packets').mkdir(exist_ok=True)
    (HERE / 'judgments').mkdir(exist_ok=True)
    all_mapping = []
    expected_dataset = None
    for q in pilot_ids:
        saved = json.loads((PILOT / f'private_{q}.json').read_text())
        assert saved['question'] == questions[q]
        expected_dataset = saved['dataset'] if expected_dataset is None else expected_dataset
        assert saved['dataset'] == expected_dataset
        data, mapping = packet(saved, guides[q])
        assert data == json.loads((PILOT / 'judge_packets' / f'{q}.json').read_text())
        write(HERE / 'judge_packets' / f'{q}.json', data)
        all_mapping.extend(mapping)
    engine = QualitySearch(minilm_batch_size=8)
    try:
        assert engine.dataset == expected_dataset
        for i, q in enumerate(remaining, 1):
            checkpoint = HERE / f'private_{q}.json'
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                assert saved['question'] == questions[q] and saved['dataset'] == expected_dataset
            else:
                base = engine.search(questions[q], 'minilm', 100)
                assert len(base['results']) == 100
                with engine.records.snapshot() as version:
                    assert identity(version) == expected_dataset
                    lexical = engine.lexical.search(questions[q], 20)
                    semantic = engine.dense.semantic('trec', questions[q], expected_dataset)['rankings'][:20]
                    rankings = dict(multifield_bm25=[(d, float(s)) for d, s in lexical],
                                    semantic=[(d, float(s)) for d, s in semantic],
                                    bm25_minilm_fp32_batch8_top100=[(p['document_id'], float(p['score'])) for p in base['results'][:20]])
                    assert all(len(r) == 20 and len({d for d, _ in r}) == 20 for r in rankings.values())
                    ids = sorted({d for r in rankings.values() for d, _ in r})
                    papers = engine.records.request('fetch', ids=ids)
                assert [p['document_id'] for p in papers] == ids
                saved = dict(query_id=q, question=questions[q], dataset=expected_dataset,
                             rankings=rankings, papers=papers)
                write(checkpoint, saved)
            data, mapping = packet(saved, guides[q])
            write(HERE / 'judge_packets' / f'{q}.json', data)
            all_mapping.extend(mapping)
            print(f'{i}/45 {q}: {len(mapping)} pairs ready for judging', flush=True)
    finally:
        engine.close()
    write(HERE / 'private_packet_mapping.json', all_mapping)
    report = dict(status='all50_pools_collected', new_questions=45, pilot_questions_reused=5,
                  query_paper_pairs=len(all_mapping), new_query_paper_pairs=sum(m['query_id'] in remaining for m in all_mapping),
                  unique_papers=len({m['paper_id'] for m in all_mapping}), dataset=expected_dataset,
                  paid_API_calls=0, final_search_evaluation_run=False)
    write(HERE / 'collection_complete.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
