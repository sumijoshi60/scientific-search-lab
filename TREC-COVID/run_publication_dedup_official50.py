"""Frozen paired official TREC-COVID50 comparison, without paid replays.

Initialization and pure self-checks never access credentials or the network.
Use --run only after reviewing the saved protocol. Existing search code, prompt,
models, native spending limits, validation, retry and fallback are untouched.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from claude_credentials import API_VERSION, MODEL
from haiku_live_client import HaikuLiveClient, HaikuUnavailable, REQUEST_CAP, SESSION_CAP
from haiku_pilot_support import MAX_INPUT, MAX_OUTPUT, INPUT_RATE, OUTPUT_RATE, usage_cost
from haiku_relevance_prompt import SYSTEM
from quality_experiment_search import QualitySearch
from streamlit_dedup_engine import DedupCachedSearch, METHOD
from streamlit_haiku_engine import MINILM_BATCH_SIZE

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OUT = ROOT/'results/publication_dedup_v1/official50_v1'
SOURCE = ROOT/'data/raw'
QUERIES = SOURCE/'queries.jsonl'
GROUPS = ROOT/'results/publication_dedup_v1/grouping_v2/groups.json'
GROUP_MANIFEST = GROUPS.with_name('manifest.json')
LABELS = SOURCE/'qrels/test.tsv'
EXPECTED_MAP = '4363369e2f121556628551ab96f72a71a5a806e878625ce6b3fd8fe66c9e8033'
RESERVE = MAX_INPUT*INPUT_RATE + MAX_OUTPUT*OUTPUT_RATE
GLOBAL_COST_CAP = Decimal('0.50')
MAX_GENERATIONS = 200
ISSUED_RESERVATION_CAP = Decimal('1.12')
MODES = ('reference', 'deduplicated')


class OfflineRecoveryRequired(RuntimeError):
    """A prior attempt is retained, never quietly regenerated."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(BASE.resolve()))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Refusing to change frozen object: '+str(path))
    else:
        save(path, value)


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def mode_order(index):
    return list(MODES if index % 2 == 0 else reversed(MODES))


def batch_for(index):
    return min(index//20, 2)


def task_budget(entries):
    known, held = Decimal(0), Decimal(0)
    unresolved = []
    for row in entries:
        if row.get('usage_verified') is True:
            amount = Decimal(row['verified_usage_cost_USD'])
            if not amount.is_finite() or not Decimal(0) <= amount <= RESERVE:
                raise ValueError('Verified usage outside the unchanged native reservation')
            known += amount
        else:
            held += RESERVE
            unresolved.append(row['token'])
    return dict(known_usage_cost_USD=str(known), unresolved_reservation_USD=str(held),
                cost_upper_bound_USD=str(known+held), generations_issued=len(entries),
                cumulative_issued_reservations_USD=str(RESERVE*len(entries)),
                unresolved_tokens=unresolved)


def authorize_next(entries):
    state = task_budget(entries)
    if len(entries) >= MAX_GENERATIONS:
        raise HaikuUnavailable('Full comparison generation cap reached; retained MiniLM results.')
    if RESERVE*(len(entries)+1) > ISSUED_RESERVATION_CAP:
        raise HaikuUnavailable('Full comparison cumulative reservation cap reached; retained MiniLM results.')
    if Decimal(state['cost_upper_bound_USD'])+RESERVE > GLOBAL_COST_CAP:
        raise HaikuUnavailable('Full comparison global cost/reservation cap reached; retained MiniLM results.')
    return state


def query_source():
    ids = [str(i) for i in range(1, 51)]
    records = [json.loads(line) for line in QUERIES.read_text().splitlines() if line.strip()]
    if len(records) != 50 or {q['_id'] for q in records} != set(ids):
        raise ValueError('Exactly the50 unchanged official query IDs1..50 are required')
    indexed = {q['_id']:q for q in records}
    if len(indexed) != 50:
        raise ValueError('Duplicate official query IDs')
    query_digest = sha(QUERIES)
    rows = []
    for index, qid in enumerate(ids):
        query = indexed[qid]['text']
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Invalid official query text')
        rows.append(dict(query_id=qid, query=query, batch=batch_for(index),
                         mode_order=mode_order(index), source_path=relative(QUERIES),
                         source_sha256=query_digest, source_field='text'))
    return rows


def judgment_inventory():
    with LABELS.open(newline='') as stream:
        table = csv.DictReader(stream, delimiter='\t')
        if table.fieldnames != ['query-id', 'corpus-id', 'score']:
            raise ValueError('Supplied judgment columns changed')
        rows = list(table)
    pairs = {(r['query-id'], r['corpus-id']) for r in rows}
    if len(pairs) != len(rows) or {r['query-id'] for r in rows} != {str(i) for i in range(1, 51)}:
        raise ValueError('Supplied judgment identities are invalid')
    if any(r['score'] not in ('-1', '0', '1', '2') for r in rows):
        raise ValueError('Supplied judgment grades are invalid')
    skipped = [r for r in rows if r['score'] == '-1']
    if skipped != [dict(zip(('query-id', 'corpus-id', 'score'), row)) for row in
                   [('38', '9hbib8b3', '-1'), ('50', 'svo94kuo', '-1')]]:
        raise ValueError('The two supplied negative-sentinel rows changed')
    provenance = read(ROOT/'results/download_manifest.json')
    source_hashes = {item['local_path']:item['sha256'] for item in provenance['archive_members']}
    if sha(LABELS) != source_hashes['data/raw/qrels/test.tsv'] or sha(QUERIES) != source_hashes['data/raw/queries.jsonl']:
        raise ValueError('Official source files differ from their download manifest')
    return dict(path=relative(LABELS), sha256=sha(LABELS), pairs=len(rows),
                usable_pairs=len(rows)-len(skipped), negative_sentinel_rows_excluded_by_standard_evaluation=skipped,
                query_count=50, grades=dict(Counter(r['score'] for r in rows)))


def initialize():
    if sha(GROUPS) != EXPECTED_MAP:
        raise ValueError('The agreed publication map changed')
    if MINILM_BATCH_SIZE != 8 or SESSION_CAP != Decimal('0.50') or RESERVE != Decimal('0.005512'):
        raise ValueError('The fixed native search/cost settings changed')
    OUT.mkdir(exist_ok=True)
    for name in ('queries', 'payloads', 'responses', 'preparation'):
        (OUT/name).mkdir(exist_ok=True)
    rows = query_source()
    protocol = dict(status='prospective_frozen_official50_paired_comparison', queries=rows,
        query_count=50, searches_expected=100, original_and_unique_both_fresh=True,
        original_pilots_preserved=True, reuse_previous_pilot_searches=False,
        groups_path=relative(GROUPS), groups_sha256=EXPECTED_MAP,
        supplied_qrels=judgment_inventory(),
        official_query_file=relative(QUERIES), official_query_file_sha256=sha(QUERIES),
        query_input='Official text field only; metadata query/narrative are not sent to search.',
        model=MODEL, api_version=API_VERSION, prompt=SYSTEM, prompt_version='clearer_relevance_v1',
        fixed_search_settings=dict(candidate_depth=100, BM25_pool_limit=1000,
            deduplication='before MiniLM; highest-ranked actual candidate retained',
            minilm='pinned MiniLM-L6-v2', precision='FP32', device='MPS', batch_size=8,
            max_pair_tokens=512, haiku_depth=20, output_cap=MAX_OUTPUT,
            thinking='disabled', sampling_parameters='omitted as in production',
            corrective_retry=1, fallback='entire MiniLM candidate ordering'),
        compare_used=False, complete_result_cache_used=False, paid_warmup=False,
        local_model='One shared MiniLM process across both methods and every batch',
        native_request_cap_USD=str(REQUEST_CAP), native_session_cap_USD=str(SESSION_CAP),
        native_session_batches=[dict(batch=0, query_ids=[r['query_id']for r in rows[:20]]),
            dict(batch=1, query_ids=[r['query_id']for r in rows[20:40]]),
            dict(batch=2, query_ids=[r['query_id']for r in rows[40:]])],
        native_session_batch_policy='Fresh native client only at predefined20/20/10-query boundaries, never in response to a cap failure. Resume restores each batch native reserved counter from all issued batch generations.',
        global_task_max_generations=MAX_GENERATIONS,
        global_task_max_cumulative_issued_reservations_USD=str(ISSUED_RESERVATION_CAP),
        global_task_cost_upper_bound_USD=str(GLOBAL_COST_CAP), per_generation_reservation_USD=str(RESERVE),
        budget_policy='Known verified response usage plus maximum reservations for every unresolved/in-flight generation must remain within USD0.50. Unused reserve is released only after the unchanged usage verifier accepts the fixed-model response. Failed/interrupted attempts hold reserve and require offline root recovery; no silent repeat.',
        resume_policy='Completed query/mode files are skipped. Any attempted generation lacking a completed query file, saved response or verified usage stops resume for offline recovery.',
        timing='Warmed uncached backend, mode order alternates per question. Includes retrieval, PostgreSQL lookup, MiniLM, native API access/token counting/generation/validation/retry/fallback. Excludes initial preparation, per-batch free model-access GET, browser rendering and measured checkpoint/capture overhead. Raw clocks and all overhead corrections retained.',
        candidate_evidence='Save all100 original candidate IDs/title/abstract/metadata/scores before the first paid generation, without changing any input sent to the search models.',
        new_judging=False,
        evaluation='Primary: unchanged official corpus-ID qrels via established evaluation_support.library_metrics: pytrec_eval nDCG@10/Recall@100, ir_measures RR@10 (msmarco provider), with independent arithmetic verification. Unjudged earns zero benchmark credit without being relabeled irrelevant; the two supplied negative sentinel rows are excluded, as in existing evaluations. No alias propagation or replacement IDs in official metrics. Secondary: fixed publication-group duplicate and supplied-label coverage diagnostics, clearly separate from official scores.',
        comparison='All50 repeatedly reused official BEIR TREC-COVID topics with supplied relevance judgments; exploratory comparison, not a new held-out or blind test.',
        corpus_database_labels_and_prior_results_modified=False)
    immutable(OUT/'protocol.json', protocol)
    code = ['run_publication_dedup_official50.py', 'publication_identity.py', 'publication_dedup_search.py',
        'streamlit_dedup_engine.py', 'streamlit_haiku_engine.py', 'streamlit_result_cache.py',
        'quality_experiment_search.py', 'quality_model_worker.py', 'quality_cross_encoder.py',
        'haiku_live_client.py', 'haiku_pilot_support.py', 'haiku_relevance_prompt.py', 'llm_consensus.py',
        'claude_credentials.py', 'postgres_dataset.py', 'postgres_corpus_client.py',
        'postgres_corpus_worker.py', 'postgres_record_worker.py', 'persistent_neural_client.py']
    paths = [ROOT/n for n in code] + [OUT/'protocol.json', GROUPS, GROUP_MANIFEST, LABELS, QUERIES,
        ROOT/'results/download_manifest.json',
        ROOT/'resource_pilots/cross_encoder_minilm/model_manifest.json',
        ROOT/'results/ndcg_improvement/selected_lexical.joblib',
        ROOT/'results/ndcg_improvement/lexical_summary.json']
    frozen = {relative(p):dict(sha256=sha(p), stat=stamp(p)) for p in paths}
    immutable(OUT/'frozen_inputs.json', frozen)
    if not (OUT/'attempts.json').exists():
        save(OUT/'attempts.json', [])
    return protocol, frozen


def verify_frozen(frozen, full=False):
    for name, expected in frozen.items():
        path = BASE/name
        if stamp(path) != expected['stat']:
            raise ValueError('Frozen input metadata changed: '+name)
        if full and sha(path) != expected['sha256']:
            raise ValueError('Frozen input bytes changed: '+name)


def audit_resume(entries, protocol):
    tokens = set()
    allowed = {(q['query_id'], m):q['batch'] for q in protocol['queries'] for m in MODES}
    counts = Counter()
    for row in entries:
        key = row['query_id'], row['mode']
        if key not in allowed or row['batch'] != allowed[key]:
            raise ValueError('Ledger query/mode/batch is outside the frozen plan')
        counts[key] += 1
        if row['token'] in tokens or row['attempt'] != counts[key] or counts[key] > 2:
            raise ValueError('Duplicate/out-of-order generation ledger identity')
        tokens.add(row['token'])
        finished = OUT/'queries'/f'{key[0]}_{key[1]}.json'
        if not finished.exists() or row.get('status') != 'response' or not row.get('usage_verified'):
            raise OfflineRecoveryRequired('Attempt '+row['token']+' needs offline recovery; no generation will be repeated.')
        response_path = OUT/'responses'/f"{row['token']}.json"
        if not response_path.exists() or sha(response_path) != row.get('response_sha256'):
            raise OfflineRecoveryRequired('Saved response is missing or changed: '+row['token'])
    task_budget(entries)


def candidate_snapshot(query, papers, raw_records, groups, qid, mode, batch):
    ids = [p['document_id'] for p in papers]
    if len(ids) != 100 or len(set(ids)) != 100 or set(raw_records) != set(ids):
        raise ValueError('Exactly100 fetched original records are required before generation')
    enriched = []
    for p in papers:
        original = raw_records[p['document_id']]
        if (p.get('title') or '') != (original.get('title') or '') or (p.get('text') or '') != (original.get('text') or ''):
            raise ValueError('Candidate text changed between database fetch and ranking')
        row = dict(original, **p)
        row['metadata'] = deepcopy(original['metadata'])
        row['publication_group'] = groups.group_for(row['document_id'])
        row['publication_aliases'] = groups.aliases(row['document_id'])
        enriched.append(row)
    bm25 = sorted(enriched, key=lambda p:p.get('bm25_rank', p.get('hybrid_rank')))
    return dict(query_id=qid, query=query, mode=mode, batch=batch,
        candidate_count=100, minilm_order=ids, bm25_order=[p['document_id']for p in bm25],
        papers=enriched, original_input_text_preserved=True,
        captured_before_first_generation=True, group_map_revision=groups.revision)


def run():
    protocol, frozen = initialize()
    review_path = OUT/'root_review.json'
    if not review_path.is_file():
        raise ValueError('Root must review the frozen protocol before any provider/model access')
    review = read(review_path)
    if review.get('approved_for_inference') is not True or review.get('protocol_sha256') != sha(OUT/'protocol.json'):
        raise ValueError('Root inference review does not match this frozen protocol')
    protected_path = OUT/'protected_before.json'
    if not protected_path.is_file() or not read(protected_path):
        raise ValueError('Root preservation manifest must exist before inference')
    if review.get('protected_manifest_sha256') != sha(protected_path):
        raise ValueError('Root review does not match the preservation manifest')
    entries = read(OUT/'attempts.json')
    audit_resume(entries, protocol)
    verify_frozen(frozen, full=True)
    if all((OUT/'queries'/f"{q['query_id']}_{m}.json").exists() for q in protocol['queries']for m in MODES):
        finalize(protocol, frozen, entries)
        return
    engine = DedupCachedSearch(cache_path=OUT/'unused_result_cache.sqlite3')
    active = {}
    batch_active = None
    native_rerank = None

    def status(state, **extra):
        save(OUT/'runner_status.json', dict(status=state, updated_utc=utc(),
            completed_searches=len(list((OUT/'queries').glob('*.json'))),
            expected_searches=100, budget=task_budget(entries), **extra))

    def request(key, session, path, body):
        client = engine.haiku_client
        native = client._full50_original_request
        # Check the task budget before free token counting AND before generation.
        # A cap denial is handled by the unchanged live-client fallback policy.
        if path in ('/v1/messages/count_tokens', '/v1/messages'):
            authorize_next(entries)
        if path != '/v1/messages':
            return native(key, session, path, body)
        total = perf_counter()
        qid, mode, batch = active['query_id'], active['mode'], active['batch']
        number = 1+sum(r['query_id']==qid and r['mode']==mode for r in entries)
        if number > 2:
            raise HaikuUnavailable('Two generations already recorded for this fixed search.')
        if not active.get('candidate_checkpoint'):
            raise ValueError('Candidate evidence must be checkpointed before generation')
        token = f'{qid}_{mode}_{number}'
        payload_path = OUT/'payloads'/f'{token}.json'
        immutable(payload_path, body)
        row = dict(token=token, query_id=qid, mode=mode, batch=batch, attempt=number,
            started_utc=utc(), status='reserved_before_request', usage_verified=False,
            reservation_USD=str(RESERVE), payload_path=relative(payload_path), payload_sha256=sha(payload_path),
            candidate_checkpoint=active['candidate_checkpoint'], candidate_sha256=active['candidate_sha256'])
        entries.append(row)
        save(OUT/'attempts.json', entries)
        started = perf_counter()
        try:
            response = native(key, session, path, body)
        except BaseException as error:
            duration = perf_counter()-started
            row.update(status='failed_or_interrupted', completed_utc=utc(), native_seconds=duration,
                error_type=type(error).__name__, billing_unknown=True)
            save(OUT/'attempts.json', entries)
            active['generation_checkpoint_overhead'] += perf_counter()-total-duration
            raise
        duration = perf_counter()-started
        response_path = OUT/'responses'/f'{token}.json'
        immutable(response_path, response)
        row.update(status='response', completed_utc=utc(), native_seconds=duration,
            response_path=relative(response_path), response_sha256=sha(response_path),
            usage=response.get('usage'), model=response.get('model'))
        try:
            if response.get('model') != MODEL:
                raise ValueError('Wrong fixed model')
            cost = usage_cost(response['usage'])
        except (ValueError, KeyError, TypeError, InvalidOperation):
            row.update(usage_verified=False, billing_unknown=True)
        else:
            row.update(usage_verified=True, billing_unknown=False, verified_usage_cost_USD=str(cost))
        save(OUT/'attempts.json', entries)
        active['generation_checkpoint_overhead'] += perf_counter()-total-duration
        return response

    def capture_rerank(query, papers):
        tick = perf_counter()
        snapshot = candidate_snapshot(query, papers, active['raw_records'], engine.publication_groups,
            active['query_id'], active['mode'], active['batch'])
        path = OUT/'payloads'/f"{active['query_id']}_{active['mode']}_candidates.json"
        immutable(path, snapshot)
        active.update(candidate_checkpoint=relative(path), candidate_sha256=sha(path), snapshot=snapshot)
        active['candidate_checkpoint_overhead'] += perf_counter()-tick
        return engine.haiku_client._full50_original_rerank(query, papers)

    try:
        status('preparing')
        # The first prepare retains the normal production warm-up, never a paid search.
        preparation = engine.prepare(METHOD)
        if engine.haiku_client.reserved != 0 or engine.minilm_engine.minilm is not engine.dedup_engine.minilm:
            raise ValueError('Preparation made a paid generation or duplicated the local model')
        if engine.publication_groups.revision != EXPECTED_MAP:
            raise ValueError('Wrong publication map')
        immutable(OUT/'preparation'/'local.json', dict(report=preparation, paid_generations=0,
            local_worker=engine.dedup_engine.minilm.stats()))
        original_record_request = engine.dedup_engine.records.request

        def capture_records(operation, **kwargs):
            result = original_record_request(operation, **kwargs)
            if active and operation == 'fetch':
                tick = perf_counter()
                active['raw_records'] = {p['document_id']:deepcopy(p)for p in result}
                active['local_capture_overhead'] += perf_counter()-tick
            return result

        engine.dedup_engine.records.request = capture_records
        for index, question in enumerate(protocol['queries']):
            qid, query, batch = question['query_id'], question['query'], question['batch']
            pending = [m for m in question['mode_order'] if not (OUT/'queries'/f'{qid}_{m}.json').exists()]
            if not pending:
                continue
            if batch != batch_active:
                verify_frozen(frozen)
                engine.haiku_client.close()
                client = HaikuLiveClient()
                client.reserved = RESERVE*sum(r['batch']==batch for r in entries)
                if client.reserved > SESSION_CAP:
                    raise ValueError('Saved native batch reservation exceeds its unchanged cap')
                engine.haiku_client = client
                # The new transport is prepared only at this predetermined boundary.
                # No provider call is made if the task-wide budget has no allowance.
                before = len(entries)
                prep_tick = perf_counter()
                try:
                    authorize_next(entries)
                    access = client.prepare()
                    access_error = None
                except HaikuUnavailable as error:
                    access = None
                    access_error = str(error)
                preparation_record = dict(batch=batch, started_utc=utc(), access=access,
                    access_error=access_error, seconds=perf_counter()-prep_tick, paid_generations=0,
                    native_reserved_restored_USD=str(client.reserved), native_session_cap_USD=str(SESSION_CAP))
                save(OUT/'preparation'/f'batch_{batch}_invocation_{before}.json', preparation_record)
                client._full50_original_request = client._request
                client._full50_original_rerank = client.rerank
                client._request = request
                client.rerank = capture_rerank
                batch_active = batch
            for mode in pending:
                verify_frozen(frozen)
                active.clear()
                active.update(query_id=qid, mode=mode, batch=batch, raw_records={},
                    local_capture_overhead=0., candidate_checkpoint_overhead=0., generation_checkpoint_overhead=0.)
                status('running', query_id=qid, mode=mode, batch=batch)
                tick = perf_counter()
                if mode == 'reference':
                    local = QualitySearch.search(engine.dedup_engine, query, 'minilm', 100)
                    local_raw = perf_counter()-tick
                    output = engine.haiku_client.rerank(query, local['results'])
                    rankings = dict(bm25=active['snapshot']['bm25_order'], minilm=local['ranking_ids'],
                                    haiku=output['ranking_ids'])
                    trace = output['trace']
                    dedup_trace = None
                    minilm_trace = local.get('minilm_trace')
                else:
                    result = engine.normal_search(METHOD, query, 100)
                    rankings = result['stage_rankings']
                    trace = result['haiku_trace']
                    local_raw = result['baseline_request_seconds']
                    dedup_trace = result['publication_dedup']
                    minilm_trace = None
                raw_seconds = perf_counter()-tick
                overhead = sum(active[k]for k in ('local_capture_overhead','candidate_checkpoint_overhead','generation_checkpoint_overhead'))
                for stage, ranking in rankings.items():
                    if len(ranking) != 100 or len(set(ranking)) != 100:
                        raise ValueError('Saved stage must retain100 distinct corpus IDs')
                    if mode == 'deduplicated' and len({engine.publication_groups.group_for(d)for d in ranking}) != 100:
                        raise ValueError('Duplicate publication reached the new route')
                if rankings['haiku'][20:] != rankings['minilm'][20:] or set(rankings['haiku'][:20]) != set(rankings['minilm'][:20]):
                    raise ValueError('Haiku changed candidate membership or the preserved tail')
                if trace['fallback'] and rankings['haiku'] != rankings['minilm']:
                    raise ValueError('Fallback changed the MiniLM ordering')
                lookup = {p['document_id']:p for p in active['snapshot']['papers']}
                final = []
                for rank, doc in enumerate(rankings['haiku'], 1):
                    p = dict(lookup[doc], rank=rank, minilm_rank=lookup[doc]['rank'])
                    if not trace['fallback']:
                        p.update(score=None, score_kind='rank_only')
                    final.append(p)
                query_entries = [r for r in entries if r['query_id']==qid and r['mode']==mode]
                row = dict(query_id=qid, query=query, mode=mode, batch=batch, rankings=rankings,
                    final_papers=final, candidate_checkpoint=active['candidate_checkpoint'],
                    candidate_sha256=active['candidate_sha256'],
                    measurements=dict(source='fresh paired warmed uncached backend; Compare disabled',
                        request_latency_seconds=raw_seconds-overhead, raw_request_seconds=raw_seconds,
                        checkpoint_wrapper_overhead_seconds=overhead,
                        local_seconds=local_raw-active['local_capture_overhead'],
                        local_raw_seconds=local_raw, local_capture_overhead_seconds=active['local_capture_overhead'],
                        candidate_checkpoint_overhead_seconds=active['candidate_checkpoint_overhead'],
                        generation_checkpoint_overhead_seconds=active['generation_checkpoint_overhead'],
                        haiku_stage_seconds=trace['seconds']-active['generation_checkpoint_overhead'],
                        haiku_generation_seconds=trace.get('generation_seconds',0)-active['generation_checkpoint_overhead'],
                        api_cost_usd=trace['estimated_cost_usd'], known_api_cost_usd=trace['known_cost_usd'],
                        api_generations=trace['api_calls'], ledger_generations=len(query_entries),
                        retried=trace['retried'], fallback=trace['fallback'],
                        billing_unknown=any(not e.get('usage_verified')for e in query_entries)),
                    haiku_trace=trace, minilm_trace=minilm_trace, dedup_trace=dedup_trace,
                    native_client_reserved_USD=str(engine.haiku_client.reserved),
                    worker_pid=engine.dedup_engine.minilm.stats()['pid'], completed_utc=utc())
                immutable(OUT/'queries'/f'{qid}_{mode}.json', row)
                print(json.dumps(dict(query_id=qid, mode=mode, batch=batch,
                    seconds=row['measurements']['request_latency_seconds'],
                    duplicate_top10=10-len({engine.publication_groups.group_for(d)for d in rankings['haiku'][:10]}),
                    retried=trace['retried'], fallback=trace['fallback'])), flush=True)
                if any(not e.get('usage_verified')for e in query_entries):
                    raise OfflineRecoveryRequired('Unresolved billing/response in completed fallback; held reservation requires offline root recovery.')
        verify_frozen(frozen, full=True)
        audit_resume(entries, protocol)
        finalize(protocol, frozen, entries)
    except BaseException as error:
        status('needs_offline_recovery' if isinstance(error,OfflineRecoveryRequired)else 'stopped',
               error_type=type(error).__name__, error=str(error))
        raise
    finally:
        engine.close()


def finalize(protocol, frozen, entries):
    verify_frozen(frozen, full=True)
    rows = []
    pids = set()
    for q in protocol['queries']:
        a = read(OUT/'queries'/f"{q['query_id']}_reference.json")
        b = read(OUT/'queries'/f"{q['query_id']}_deduplicated.json")
        if a['query'] != b['query'] or a['query'] != q['query']:
            raise ValueError('Saved question text changed')
        pids.update((a['worker_pid'],b['worker_pid']))
        for item in (a,b):
            path = BASE/item['candidate_checkpoint']
            if sha(path) != item['candidate_sha256']:
                raise ValueError('Candidate evidence changed')
        rows.append(dict(query_id=q['query_id'], query=q['query'],
            reference_rankings=a['rankings'], deduplicated_rankings=b['rankings'],
            reference_measurements=a['measurements'], deduplicated_measurements=b['measurements']))
    save(OUT/'input.json', dict(label_source=relative(LABELS), groups=relative(GROUPS), queries=rows))
    complete = dict(status='passed', queries=50, searches=100, generations=len(entries), budget=task_budget(entries),
        native_sessions_predefined=3, native_batches=[20,20,10], native_limits_unchanged=True,
        one_shared_MiniLM_worker_per_invocation=True, worker_pids=sorted(pids),
        settings_fixed=True, Compare_used=False, complete_result_cache_used=False,
        no_paid_warmup=True, no_generation_replayed=True, all100_candidate_evidence_saved_before_generation=True,
        supplied_judgments_unchanged=True, official_query_text_unchanged=True,
        AI_judgments_used=False, completed_utc=utc())
    save(OUT/'runner_status.json', complete)
    print(json.dumps(complete, indent=2), flush=True)


def self_check():
    assert RESERVE == Decimal('0.005512')
    assert Counter(batch_for(i)for i in range(50)) == {0:20,1:20,2:10}
    assert mode_order(0) == ['reference','deduplicated'] and mode_order(1) == ['deduplicated','reference']
    assert 80*RESERVE < SESSION_CAP
    authorize_next([])
    cheap = [dict(token=str(i),usage_verified=True,verified_usage_cost_USD='0.001')for i in range(100)]
    assert task_budget(cheap)['cost_upper_bound_USD'] == '0.100'
    authorize_next(cheap)
    held = [dict(token=str(i),usage_verified=False)for i in range(90)]
    try:
        authorize_next(held)
    except HaikuUnavailable:
        pass
    else:
        raise AssertionError('Unresolved/in-flight reservations exceeded global cost cap')
    try:
        authorize_next(cheap*2)
    except HaikuUnavailable:
        pass
    else:
        raise AssertionError('Task generation cap was bypassed')
    assert Decimal(task_budget([dict(token='x',usage_verified=False)])['unresolved_reservation_USD']) == RESERVE
    assert Decimal(task_budget([dict(token='x',usage_verified=True,verified_usage_cost_USD='0.001')])['unresolved_reservation_USD']) == 0
    questions = query_source()
    assert [q['query_id'] for q in questions] == [str(i) for i in range(1,51)]
    assert len(questions) == 50 and all(q['source_field'] == 'text' for q in questions)
    supplied = judgment_inventory()
    assert supplied['query_count'] == 50 and supplied['pairs'] > 0
    assert LABELS == ROOT/'data/raw/qrels/test.tsv' and OUT.name == 'official50_v1'
    print(json.dumps(dict(status='passed', checks=13, network_calls=0, credentials_accessed=False, files_written=0,
                         official_query_count=50, supplied_judgment_pairs=supplied['pairs'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--initialize-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.initialize_only:
        protocol, frozen = initialize()
        print(json.dumps(dict(status='frozen_before_inference', questions=len(protocol['queries']),
            expected_searches=100, frozen_files=len(frozen), protocol=str(OUT/'protocol.json'))))
    else:
        run()
