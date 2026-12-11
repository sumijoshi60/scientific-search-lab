"""Frozen 50-query prompt/context comparison using saved MiniLM inputs only.

The production client remains unchanged. One instance-local request adapter
replaces only the system field for the experimental arm; HTTP, validation,
one corrective retry and full-MiniLM fallback remain the production policy.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT.parent
sys.path.insert(0, str(ROOT))
from claude_credentials import MODEL, API_VERSION
from haiku_live_client import HaikuLiveClient, HaikuUnavailable, REQUEST_CAP, SESSION_CAP
from haiku_pilot_support import MAX_INPUT, MAX_OUTPUT, INPUT_RATE, OUTPUT_RATE, usage_cost
from haiku_relevance_prompt import SYSTEM as BASELINE

PILOT = HERE.parent / 'haiku_context_pilot_v1'
CONTEXT = (PILOT / 'system_context.txt').read_text()
assert hashlib.sha256(CONTEXT.encode()).hexdigest() == 'e1d0a81c9a083f37d0385b8384c26d53b64dc4b1cd8e8c36cedd84604c601039'
assert BASELINE == (PILOT / 'system_baseline.txt').read_text()
PROMPTS = {'baseline': BASELINE, 'context': CONTEXT}
IDS = [str(i) for i in range(1, 51)]
PILOT_IDS = ['21', '50', '11', '31', '1']

RESERVE = MAX_INPUT * INPUT_RATE + MAX_OUTPUT * OUTPUT_RATE
CAP = Decimal('0.50')
ISSUED_RESERVATION_CAP = Decimal('1.12')
MAX_GENERATIONS = 200


class RecoveryRequired(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text())


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen artifact differs: ' + str(path))
    else:
        write(path, value)


def utc():
    return datetime.now(timezone.utc).isoformat()


def protect():
    manifest = read(HERE / 'protected_before.json')
    changed = [name for name, value in manifest.items()
               if not (BASE / name).is_file() or sha(BASE / name) != value]
    if changed:
        raise ValueError('Protected file changed: ' + repr(changed))
    return len(manifest)


def cases():
    source = ROOT / 'results/publication_dedup_v1/official50_v1'
    queries = {r['_id']: r['text'] for r in
               (json.loads(line) for line in (ROOT / 'data/raw/queries.jsonl').read_text().splitlines())}
    assert set(queries) == set(IDS)
    result = {}
    for qid in IDS:
        snapshot_path = source / f'payloads/{qid}_deduplicated_candidates.json'
        body_path = source / f'payloads/{qid}_deduplicated_1.json'
        saved_path = source / f'queries/{qid}_deduplicated.json'
        snapshot, body, saved = map(read, (snapshot_path, body_path, saved_path))
        papers = snapshot['papers']
        assert [p['document_id'] for p in papers] == snapshot['minilm_order'] == saved['rankings']['minilm']
        assert len(papers) == len(set(snapshot['minilm_order'])) == 100
        assert body['system'] == BASELINE and body['model'] == MODEL
        assert saved['query'] == snapshot['query'] == queries[qid]
        assert len({p['publication_group'] for p in papers}) == 100
        user = json.loads(body['messages'][0]['content'])
        assert user['query'] == queries[qid] and len(user['papers']) == 20
        assert [(p['title'], p['abstract']) for p in user['papers']] == [
            (p['title'], p['text']) for p in papers[:20]]
        result[qid] = dict(query=saved['query'], papers=papers, expected_body=body,
                           source_files=[snapshot_path, body_path, saved_path], historical=saved)
    return result


def plan():
    return [(qid, mode) for i, qid in enumerate(IDS)
            for mode in (('baseline', 'context') if i % 2 == 0 else ('context', 'baseline'))]


def batch_for(qid):
    return min((int(qid) - 1) // 20, 2)


def task_budget(entries):
    known, held = Decimal(0), Decimal(0)
    for row in entries:
        if row.get('usage_verified') is True:
            amount = Decimal(row['verified_cost_USD'])
            assert amount.is_finite() and Decimal(0) <= amount <= RESERVE
            known += amount
        else:
            held += RESERVE
    return dict(known_cost_USD=str(known), unresolved_reservation_USD=str(held),
                cost_upper_bound_USD=str(known + held), generations=len(entries),
                cumulative_issued_reservations_USD=str(RESERVE * len(entries)))


def authorize(entries):
    state = task_budget(entries)
    if (len(entries) >= MAX_GENERATIONS or RESERVE * (len(entries) + 1) > ISSUED_RESERVATION_CAP
            or Decimal(state['cost_upper_bound_USD']) + RESERVE > CAP):
        raise HaikuUnavailable('Full50 task budget reached; no request repeated.')


def initialize():
    protected = protect()
    assert IDS == [str(i) for i in range(1, 51)] and RESERVE == Decimal('0.005512')
    assert 80 * RESERVE < SESSION_CAP
    assert REQUEST_CAP == Decimal('0.02') and SESSION_CAP == Decimal('0.50')
    data = cases()
    for name in ('queries', 'payloads', 'responses', 'token_counts'):
        (HERE / name).mkdir(exist_ok=True)
    for name, value in PROMPTS.items():
        path = HERE / f'system_{name}.txt'
        if path.exists():
            assert path.read_text() == value
        else:
            path.write_text(value)
    files = [Path(__file__), ROOT / 'haiku_live_client.py', ROOT / 'haiku_relevance_prompt.py',
             ROOT / 'haiku_pilot_support.py', ROOT / 'llm_consensus.py', ROOT / 'claude_credentials.py',
             ROOT / 'app.py', HERE / 'system_baseline.txt', HERE / 'system_context.txt',
             PILOT / 'protocol.json', PILOT / 'system_context.txt',
             ROOT / 'data/raw/queries.jsonl', ROOT / 'data/raw/qrels/test.tsv',
             HERE.parent / 'official50_publication_v1/final/publication_judgments.json',
             HERE.parent / 'grouping_v2/groups.json', HERE.parent / 'grouping_v2/manifest.json']
    files += [p for row in data.values() for p in row['source_files']]
    hashes = {str(p.relative_to(BASE)): sha(p) for p in files}
    protocol = dict(status='frozen_before_inference', query_ids=IDS,
        trials=[dict(query_id=qid, mode=mode) for qid, mode in plan()],
        model=MODEL, api_version=API_VERSION, only_request_change='Initial system prompt; first user message and every other API parameter remain identical.',
        prompts=PROMPTS, prompt_sha256={name: digest(text) for name, text in PROMPTS.items()},
        candidates='Reuse saved100 unique MiniLM candidates; rerank only original top20; retain tail80.',
        local_retrieval_or_model_scoring=False, native_request_cap_USD=str(REQUEST_CAP),
        native_session_cap_USD=str(SESSION_CAP), global_task_cost_upper_bound_USD=str(CAP),
        global_cumulative_issued_reservations_cap_USD=str(ISSUED_RESERVATION_CAP),
        native_session_batches=[IDS[:20], IDS[20:40], IDS[40:]],
        budget_policy='Known verified usage plus unresolved maximum reservations must stay within USD0.50. Release unused global reserve only after fixed-model usage verification. Native reservations are never released. Fresh clients only at fixed20/20/10 query boundaries; restore batch reservations on resume.',
        reservation_per_generation_USD=str(RESERVE), maximum_generations=MAX_GENERATIONS,
        correction_policy='Unchanged one corrective retry, then complete saved MiniLM100 fallback.',
        no_transport_retries=True, no_paid_warmup=True, query_specific_examples=False,
        narrative_or_qrels_sent=False, selection='All50 original official topics in numeric order; includes5 prompt-development topics. No independent-test claim.',
        previous_pilot_query_ids=PILOT_IDS, frozen_context_prompt_reused=True,
        comparison='Fresh production-prompt control and context variant, alternating order; historical default retained as context.',
        timing='Fresh Haiku-stage time excludes model-access preparation and measured artifact I/O. Estimated total adds saved BM25/MiniLM local time; no fresh full-pipeline timing claim.',
        judgments='Reuse one publication pool: agreeing grades only; conflicts and unjudged stay unknown0/1/2. Recall100 cannot change with identical candidates.',
        resume='Completed trials skipped. Any failed/interrupted generation or missing completed trial requires offline recovery before further paid calls; no replay.',
        streamlit_default_and_search_settings_changed=False, source_sha256=hashes,
        protected_files=protected)
    immutable(HERE / 'protocol.json', protocol)
    if not (HERE / 'attempts.json').exists():
        write(HERE / 'attempts.json', [])
    return data, protocol


def verify_sources(protocol):
    if any(sha(BASE / name) != value for name, value in protocol['source_sha256'].items()):
        raise ValueError('Frozen pilot input changed')


def audit_resume(entries, folder=HERE):
    tokens = set()
    counts = {}
    for entry in entries:
        trial = entry['query_id'], entry['mode']
        assert trial in plan()
        counts[trial] = counts.get(trial, 0) + 1
        assert entry['attempt'] == counts[trial] <= 2 and entry['token'] not in tokens
        tokens.add(entry['token'])
        completed = folder / 'queries' / f'{trial[0]}_{trial[1]}.json'
        response = folder / 'responses' / f"{entry['token']}.json"
        if not completed.exists() or not entry.get('usage_verified') or entry.get('status') != 'response':
            raise RecoveryRequired('Prior attempt requires offline review; it will not be repeated: ' + entry['token'])
        if not response.exists() or sha(response) != entry.get('response_sha256'):
            raise RecoveryRequired('Saved response changed: ' + entry['token'])
    assert len(entries) <= MAX_GENERATIONS and RESERVE * len(entries) <= ISSUED_RESERVATION_CAP
    assert Decimal(task_budget(entries)['cost_upper_bound_USD']) <= CAP
    for entry in entries:
        assert entry['batch'] == batch_for(entry['query_id'])
    for batch in range(3):
        assert RESERVE * sum(e['batch'] == batch for e in entries) <= SESSION_CAP


class Recorder:
    def __init__(self, client, entries, folder=HERE):
        self.native = client._request
        self.entries, self.folder, self.active = entries, folder, {}
        client._request = self.request

    def request(self, key, session, path, body):
        started = perf_counter()
        assert path in ('/v1/messages/count_tokens', '/v1/messages')
        assert body['system'] == BASELINE
        expected = self.active['case']['expected_body']
        if len(body['messages']) == 1:
            for field in body:
                assert body[field] == expected[field], 'Native initial request changed: ' + field
        else:
            assert body['messages'][0] == expected['messages'][0]
            assert len(body['messages']) == 3
            for field in body:
                if field not in ('messages',):
                    assert body[field] == expected[field]
        outbound = deepcopy(body)
        outbound['system'] = PROMPTS[self.active['mode']]
        assert {k: v for k, v in outbound.items() if k != 'system'} == {k: v for k, v in body.items() if k != 'system'}
        authorize(self.entries)
        qid, mode = self.active['query_id'], self.active['mode']
        attempt = 1 + sum(e['query_id'] == qid and e['mode'] == mode for e in self.entries)
        assert attempt <= 2
        token = f'{qid}_{mode}_{attempt}'
        if path.endswith('count_tokens'):
            tick = perf_counter()
            response = self.native(key, session, path, outbound)
            elapsed = perf_counter() - tick
            immutable(self.folder / 'token_counts' / f'{token}.json', response)
            self.active['overhead'] += perf_counter() - started - elapsed
            return response
        payload_path = self.folder / 'payloads' / f'{token}.json'
        if payload_path.exists():
            raise RecoveryRequired('Payload exists; do not repeat a paid generation: ' + token)
        immutable(payload_path, outbound)
        row = dict(token=token, query_id=qid, mode=mode, attempt=attempt, batch=batch_for(qid),
                   status='reserved_before_request', usage_verified=False, started_utc=utc(),
                   reservation_USD=str(RESERVE), payload_sha256=sha(payload_path))
        self.entries.append(row)
        write(self.folder / 'attempts.json', self.entries)
        tick = perf_counter()
        try:
            response = self.native(key, session, path, outbound)
        except BaseException as error:
            elapsed = perf_counter() - tick
            row.update(status='failed_or_interrupted', error_type=type(error).__name__, billing_unknown=True,
                       native_seconds=elapsed, ended_utc=utc())
            write(self.folder / 'attempts.json', self.entries)
            self.active['overhead'] += perf_counter() - started - elapsed
            raise
        elapsed = perf_counter() - tick
        response_path = self.folder / 'responses' / f'{token}.json'
        immutable(response_path, response)
        row.update(status='response', response_sha256=sha(response_path), usage=response.get('usage'),
                   returned_model=response.get('model'), native_seconds=elapsed, ended_utc=utc())
        try:
            assert response.get('model') == MODEL
            cost = usage_cost(response['usage'])
        except (AssertionError, ValueError, KeyError, TypeError):
            row.update(usage_verified=False, billing_unknown=True)
        else:
            row.update(usage_verified=True, billing_unknown=False, verified_cost_USD=str(cost))
        write(self.folder / 'attempts.json', self.entries)
        self.active['overhead'] += perf_counter() - started - elapsed
        return response


def run():
    data, protocol = initialize()
    review = read(HERE / 'root_review.json')
    assert review['approved'] is True and review['protocol_sha256'] == sha(HERE / 'protocol.json')
    entries = read(HERE / 'attempts.json')
    audit_resume(entries)
    verify_sources(protocol)
    pending = [(q, m) for q, m in plan() if not (HERE / 'queries' / f'{q}_{m}.json').exists()]
    if not pending:
        print('All100 trials already saved; no new calls.')
        return
    for batch in range(3):
        batch_pending = [(q, m) for q, m in pending if batch_for(q) == batch]
        if not batch_pending:
            continue
        client = HaikuLiveClient()
        client.reserved = RESERVE * sum(e['batch'] == batch for e in entries)
        recorder = Recorder(client, entries)
        try:
            authorize(entries)
            before = len(entries)
            access = client.prepare()
            assert len(entries) == before
            write(HERE / f'preparation_batch_{batch}.json', dict(access=access, paid_generations=0,
                  native_reserved_restored_USD=str(client.reserved), time_utc=utc()))
            for qid, mode in batch_pending:
                verify_sources(protocol)
                authorize(entries)
                recorder.active = dict(query_id=qid, mode=mode, case=data[qid], overhead=0.)
                tick = perf_counter()
                result = client.rerank(data[qid]['query'], data[qid]['papers'])
                raw_seconds = perf_counter() - tick
                ids = result['ranking_ids']
                original = [p['document_id'] for p in data[qid]['papers']]
                assert len(ids) == len(set(ids)) == 100 and set(ids) == set(original)
                assert ids[20:] == original[20:] and set(ids[:20]) == set(original[:20])
                assert not result['trace']['fallback'] or ids == original
                local_seconds = data[qid]['historical']['measurements']['local_seconds']
                seconds = raw_seconds - recorder.active['overhead']
                relevant_entries = [e for e in entries if e['query_id'] == qid and e['mode'] == mode]
                assert len(relevant_entries) == result['trace']['api_calls']
                saved = dict(query_id=qid, mode=mode, batch=batch, query=data[qid]['query'], ranking_ids=ids,
                    minilm_ids=original, native_trace=result['trace'], actual_prompt_sha256=digest(PROMPTS[mode]),
                    measured_haiku_seconds=seconds, raw_haiku_seconds=raw_seconds,
                    measured_checkpoint_overhead_seconds=recorder.active['overhead'],
                    saved_local_seconds=local_seconds, estimated_complete_search_seconds=local_seconds + seconds,
                    estimated_complete_time_is_not_fresh_full_pipeline=True,
                    paid_generations=len(relevant_entries), created_utc=utc())
                immutable(HERE / 'queries' / f'{qid}_{mode}.json', saved)
                if any(not e['usage_verified'] for e in relevant_entries):
                    raise RecoveryRequired('Saved fallback has unresolved billing; stop for offline recovery')
                assert client.reserved == RESERVE * sum(e['batch'] == batch for e in entries)
                write(HERE / 'status.json', dict(status='running',
                    completed_trials=len(list((HERE / 'queries').glob('*.json'))), budget=task_budget(entries)))
                print(json.dumps(dict(query_id=qid, mode=mode, haiku_seconds=round(seconds, 4),
                    retried=result['trace']['retried'], fallback=result['trace']['fallback'],
                    completed_trials=len(list((HERE / 'queries').glob('*.json'))),
                    known_cost_USD=task_budget(entries)['known_cost_USD'])), flush=True)
        finally:
            client.close()
    audit_resume(entries)
    verify_sources(protocol)
    protect()
    assert len(list((HERE / 'queries').glob('*.json'))) == 100
    write(HERE / 'status.json', dict(status='passed', completed_trials=100,
          generations=len(entries), known_cost_USD=task_budget(entries)['known_cost_USD'],
          budget=task_budget(entries), production_unchanged=True))


def self_check():
    data = cases()
    assert len(plan()) == len(set(plan())) == 100 and [q for q, m in plan()[::2]] == IDS
    assert 80 * RESERVE < SESSION_CAP == CAP
    assert 200 * RESERVE <= ISSUED_RESERVATION_CAP
    assert [sum(batch_for(q) == b for q in IDS) for b in range(3)] == [20, 20, 10]
    assert task_budget([dict(usage_verified=True, verified_cost_USD='0.001')] * 100)['cost_upper_bound_USD'] == '0.100'
    assert task_budget([dict(usage_verified=False)])['unresolved_reservation_USD'] == str(RESERVE)
    try:
        authorize([{}] * 200)
    except HaikuUnavailable:
        pass
    else:
        raise AssertionError('Generation cap did not stop')
    for scenario in ('valid', 'retry', 'fallback'):
        with TemporaryDirectory(dir=HERE) as directory:
            folder = Path(directory)
            client = HaikuLiveClient()
            calls, entries = [], []
            client._preflight = lambda: ('FAKE', None)
            def fake(key, session, path, body):
                assert body['system'] == CONTEXT
                assert body['messages'][0] == data['21']['expected_body']['messages'][0]
                if path.endswith('count_tokens'):
                    return dict(input_tokens=1000)
                calls.append(body)
                labels = [p['id'] for p in json.loads(body['messages'][0]['content'])['papers']]
                order = list(reversed(labels))
                if scenario == 'fallback' or (scenario == 'retry' and len(calls) == 1):
                    order[-1] = order[0]
                return dict(model=MODEL, stop_reason='end_turn', content=[dict(type='text', text=json.dumps({'ranking': order}))],
                            usage=dict(input_tokens=1000, output_tokens=70))
            client._request = fake
            recorder = Recorder(client, entries, folder)
            recorder.active = dict(query_id='21', mode='context', case=data['21'], overhead=0.)
            result = client.rerank(data['21']['query'], data['21']['papers'])
            original = data['21']['historical']['rankings']['minilm']
            assert len(calls) == (1 if scenario == 'valid' else 2)
            assert result['trace']['fallback'] == (scenario == 'fallback')
            assert result['ranking_ids'] == (original if scenario == 'fallback' else list(reversed(original[:20])) + original[20:])
            assert all(e['usage_verified'] for e in entries)
            try:
                audit_resume(entries, folder)
            except RecoveryRequired:
                pass
            else:
                raise AssertionError('Incomplete trial would be replayed')
            client.close()
    print(json.dumps(dict(status='passed', test_groups=11, network_calls=0, real_credentials_accessed=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--initialize-only', action='store_true')
    action.add_argument('--self-check', action='store_true')
    action.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.initialize_only:
        _, protocol = initialize()
        print(json.dumps(dict(status='frozen_before_inference', trials=len(plan()), protocol_sha256=sha(HERE / 'protocol.json'))))
    else:
        run()
