"""One checkpointed evaluation of the frozen live three-stage pipeline."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parent
SOURCE = ROOT / 'results/ai_judging_full_v1'
PILOT = ROOT / 'results/ai_judging_pilot_v1'
sys.path.insert(0, str(ROOT))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from streamlit_haiku_engine import HaikuStreamlitSearch, METHOD, MINILM_BATCH_SIZE
from claude_credentials import MODEL, API_VERSION
from haiku_relevance_prompt import SYSTEM

RESERVE = Decimal('0.005512')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_preserved():
    for name, expected in read(HERE / 'protected_before.json').items():
        if sha(BASE / name) != expected:
            raise ValueError('Frozen source/search/judgment changed: ' + name)


def initialize():
    if (HERE / 'protocol.json').exists():
        check_preserved()
        return
    HERE.mkdir(exist_ok=True)
    for folder in ['local', 'queries', 'payloads', 'responses']:
        (HERE / folder).mkdir(exist_ok=True)
    old = read(SOURCE / 'protected_before.json')
    protected = dict(old)
    for p in SOURCE.rglob('*'):
        if p.is_file():
            protected[str(p.relative_to(BASE))] = sha(p)
    for name, expected in old.items():
        assert sha(BASE / name) == expected, name
    write(HERE / 'protected_before.json', protected)
    queries = list(csv.DictReader((ROOT / 'results/blind_question_drafts_v1/questions.csv').open()))
    assert len(queries) == 50
    labels = {(r['query_id'], r['paper_id']): r['grade'] for r in read(SOURCE / 'ai_relevance_judgments.json')}
    common = []
    for q in queries:
        path = SOURCE / f"private_{q['query_id']}.json"
        if not path.exists():
            path = PILOT / path.name
        saved = read(path)
        if all(labels[q['query_id'], d] is not None for d, _ in saved['rankings']['bm25_minilm_fp32_batch8_top100']):
            common.append(q['query_id'])
    assert len(common) == 42
    protocol = dict(status='frozen_before_inference', date='2026-12-01', questions=queries,
        model=MODEL, api_version=API_VERSION, prompt_version='clearer_relevance_v1', prompt=SYSTEM,
        search_settings=dict(candidate_depth=100, minilm='pinned MiniLM-L6-v2', precision='FP32',
                             device='MPS', batch_size=8, max_length=512, haiku_depth=20,
                             output_cap=1024, thinking='disabled', sampling_parameters='omitted as in production',
                             corrective_retry=1, fallback='entire original MiniLM100',
                             opaque_ids='production SHA256(query) seed, not benchmark queryID'),
        stages=['bm25', 'minilm', 'haiku'], complete_result_cache_used=False, Compare_used=False,
        timing='Warmed uncached algorithm/backend requests; standalone BM25 includes retrieval/record lookup; MiniLM includes retrieval/lookup/reranking; Haiku cumulative = same MiniLM request + native Haiku stage. Count/access/validation/retry/fallback included; initialization, checkpoint I/O and browser rendering excluded. No paid warm-up.',
        request_order='BM25 standalone, then the shared MiniLM and Haiku cascade; all50 questions in accepted ID order',
        primary_metrics=dict(ndcg='Exact pool-conditional min/max over every0/1/2 assignment to unknown pool labels; linear gain rel and log2 discount; IDCG recalculated, including unknowns outside top10',
                             mrr='Exact min/max at10 with relevance>=1',
                             mean='Arithmetic macro mean over all50 questions',
                             paired='Exact paired stage-delta bounds with shared hypothetical labels',
                             unknown='Remain null in source and artifacts. Hypothetical completion bounds are not assigned qrels, confidence intervals, or AI-label error bounds.',
                             no_corpus_recall_claim=True),
        secondary=dict(name='Common fully judged top20 subset; judged-reference scores only',
                       query_ids=common, selection='Frozen before Haiku results: all MiniLMtop20 graded; BM25top10 also allgraded',
                       ndcg='IDCG restricted to graded pooled records; ungraded records omitted from this conditional reference, never given a relevance label. Not a full50/corpus score.'),
        cost=dict(input_USD_per_million='0.10', output_USD_per_million='0.50',
                  source='https://platform.claude.com/docs/en/about-claude/pricing',
                  price_verified='2026-12-01', actual_invoice='Provider authoritative',
                  session_reservation_cap_USD='0.50', per_query_native_cap_USD='0.02',
                  per_generation_reservation_USD=str(RESERVE), maximum_generations=90,
                  local_hardware_cost='Not monetized; local-stage API cost zero'),
        generative_variability='One run/query; no best-of repeats or quality-based reruns; completed queries skipped on resume',
        source_judgments='AI-generated, not human validated; pool incomplete',
        application_changes=False)
    write(HERE / 'protocol.json', protocol)
    write(HERE / 'attempts.json', [])
    print('Frozen50-question protocol; protected source/search files and all AI labels unchanged.', flush=True)


def run():
    initialize()
    protocol = read(HERE / 'protocol.json')
    check_preserved()
    assert MODEL == protocol['model'] and API_VERSION == protocol['api_version']
    assert MINILM_BATCH_SIZE == 8 and SYSTEM == protocol['prompt']
    attempts = read(HERE / 'attempts.json')
    finished = {p.stem for p in (HERE / 'queries').glob('*.json')}
    if any(a['query_id'] not in finished for a in attempts):
        raise ValueError('Interrupted paid attempt needs offline recovery; no generation will be repeated automatically.')
    engine = HaikuStreamlitSearch()
    client = engine.haiku_client
    active = {}
    native = client._request

    def request(key, session, path, body):
        if path != '/v1/messages':
            return native(key, session, path, body)
        qid = active['query_id']
        number = 1 + sum(a['query_id'] == qid for a in attempts)
        if number > 2 or len(attempts) >= 90:
            raise ValueError('Frozen maximum paid attempts reached')
        entry = dict(query_id=qid, attempt=number, status='reserved_before_request',
                     reservation_USD=str(RESERVE), payload_sha256=hashlib.sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest())
        write(HERE / 'payloads' / f'{qid}_{number}.json', body)
        attempts.append(entry)
        write(HERE / 'attempts.json', attempts)
        start = perf_counter()
        try:
            response = native(key, session, path, body)
            entry.update(status='response', seconds=perf_counter() - start,
                         usage=response.get('usage'), model=response.get('model'))
            write(HERE / 'responses' / f'{qid}_{number}.json', response)
            write(HERE / 'attempts.json', attempts)
            return response
        except BaseException:
            entry.update(status='failed_or_interrupted_unknown_billing', seconds=perf_counter() - start)
            write(HERE / 'attempts.json', attempts)
            raise

    client._request = request
    try:
        # Read-only model check plus the normal two local preparation requests.
        preparation = engine.prepare(METHOD)
        assert client.reserved == 0 and len(attempts) < 91
        client.reserved = len(attempts) * RESERVE
        write(HERE / 'preparation.json', dict(report=preparation, paid_warmup_calls=0,
                                            model_worker=engine.minilm_engine.minilm.stats()))
        for query in protocol['questions']:
            qid, text = query['query_id'], query['text']
            if qid in finished:
                continue
            active.clear(); active['query_id'] = qid
            saved_path = SOURCE / f'private_{qid}.json'
            if not saved_path.exists():
                saved_path = PILOT / saved_path.name
            pool = read(saved_path)
            local_path = HERE / 'local' / f'{qid}.json'
            if local_path.exists():
                local = read(local_path)
                assert local['query'] == text
            else:
                bm25 = engine.minilm_engine.search(text, 'lexical', 100)
                minilm = engine.minilm_engine.search(text, 'minilm', 100)
                assert len(bm25['results']) == len(minilm['results']) == 100
                assert bm25['ranking_ids'][:20] == [d for d, _ in pool['rankings']['multifield_bm25']]
                assert minilm['ranking_ids'][:20] == [d for d, _ in pool['rankings']['bm25_minilm_fp32_batch8_top100']]
                assert set(bm25['ranking_ids']) == set(minilm['ranking_ids'])
                local = dict(query_id=qid, query=text, bm25=bm25, minilm=minilm)
                write(local_path, local)
            base = local['minilm']
            output = client.rerank(text, base['results'])
            ids, trace = output['ranking_ids'], output['trace']
            original = base['ranking_ids']
            assert len(ids) == len(set(ids)) == 100 and set(ids) == set(original)
            assert ids[20:] == original[20:]
            assert not trace['fallback'] or ids == original
            record = dict(query_id=qid, query=text,
                rankings=dict(bm25=local['bm25']['ranking_ids'], minilm=original, haiku=ids),
                latency_seconds=dict(bm25=local['bm25']['request_seconds'],
                                     minilm=base['request_seconds'],
                                     haiku=base['request_seconds'] + trace['seconds']),
                retrieval_and_lookup_seconds=base['retrieval_and_lookup_seconds'],
                haiku_trace=trace, top20_membership_and_tail_preserved=True,
                pool_rankings_reproduced=True, complete_result_cache_used=False)
            write(HERE / 'queries' / f'{qid}.json', record)
            finished.add(qid)
            print(json.dumps(dict(query=qid, completed=len(finished), seconds=record['latency_seconds'],
                                  fallback=trace['fallback'], retried=trace['retried'], cost=trace['estimated_cost_usd'])), flush=True)
            if trace['api_calls'] == 0 and trace['fallback']:
                raise RuntimeError('Haiku unavailable before inference; saved MiniLM fallback, stopped remaining paid evaluation for review.')
        check_preserved()
        write(HERE / 'inference_complete.json', dict(questions=len(finished), all50_complete=len(finished)==50,
            generations=len(attempts), reserved_USD=str(client.reserved), search_and_judgments_unchanged=True))
    finally:
        engine.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    initialize() if args.prepare else run()
