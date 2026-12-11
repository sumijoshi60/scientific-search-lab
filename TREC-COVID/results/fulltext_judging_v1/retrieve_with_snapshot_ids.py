"""Resume public full-text checks using audited original-snapshot identifiers.

Original inventory/protocol/checkpoints are immutable. Existing failed checks can
receive a separate identified/ checkpoint when an audited direct PMCID is new.
Unattempted targets receive a normal primary checkpoint. No search or judging.
"""
from copy import deepcopy
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import threading
import time

import retrieve_sources as base
from concurrent_source_fetcher import ConcurrentFetcher, RequestCoordinator

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 5),
                        help='Concurrent I/O workers (1-4); every HTTP start shares the same 0.55s gate.')
    parser.add_argument('--limit', type=int, help='Maximum new checkpoints this run; default all pending.')
    parser.add_argument('--paper-id', action='append', help='Only these frozen IDs (repeatable).')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    inventory_path, protocol_path = HERE/'inventory.json', HERE/'protocol.json'
    inventory_bytes = inventory_path.read_bytes()
    inventory = json.loads(inventory_bytes)
    inventory_sha, protocol_sha = base.digest(inventory_bytes), base.digest(protocol_path.read_bytes())
    supplement_path = HERE/'snapshot_identifier_supplements.json'
    supplements = json.loads(supplement_path.read_text())
    assert supplements['release'] == '2020-07-16'
    assert supplements['source_metadata_sha256'] == 'bd93215b369d586169b119a7f51a6cf4c61485c68fa8a88ae99abe181393c16b'
    assert supplements['input_sha256']['inventory_sha256'] == inventory_sha
    supplement_sha = base.digest(supplement_path.read_bytes())
    wanted = set(args.paper_id or [])
    if wanted - {row['paper_id'] for row in inventory}:
        parser.error('Unknown paper ID')
    coordinator, worker_state = RequestCoordinator(), threading.local()
    jobs = []
    for original in inventory:
        paper_id = original['paper_id']
        if wanted and paper_id not in wanted:
            continue
        primary = HERE/'retrieval_records'/f'{paper_id}.json'
        prior_bytes = primary.read_bytes() if primary.exists() else None
        prior = json.loads(prior_bytes) if prior_bytes is not None else None
        if prior:
            assert prior['inventory_sha256'] == inventory_sha and prior['protocol_sha256'] == protocol_sha
        supplement = supplements['papers'][paper_id]
        direct = supplement.get('direct_pmcids', [])
        binding_supported = supplement.get('status') == 'supported' and not supplement.get('conflicts')
        direct_supported = len(direct) == 1 and binding_supported
        if prior and (prior['status'] == 'accessible' or not direct_supported):
            continue
        checkpoint = HERE/'retrieval_records/identified'/f'{paper_id}.json' if prior else primary
        if checkpoint.exists():
            existing = json.loads(checkpoint.read_text())
            assert existing['inventory_sha256'] == inventory_sha and existing['protocol_sha256'] == protocol_sha
            continue
        row = deepcopy(original)
        if binding_supported:
            ids = base.clean_ids(supplement['resolved_identifiers'])
            if direct_supported:
                assert ids['pmcids'] == direct
            assert not base.conflicts(base.clean_ids(original['identifiers']), ids)
            assert all(set(base.clean_ids(original['identifiers'])[kind]) <= set(ids[kind]) for kind in base.ID_TYPES)
            assert all(len(ids[kind]) <= 1 for kind in base.ID_TYPES)
            row['identifiers'] = ids
        jobs.append(dict(original=original, row=row, checkpoint=checkpoint, supplement=supplement,
                         binding_supported=binding_supported, direct=direct if direct_supported else [],
                         prior_primary_sha256=base.digest(prior_bytes) if prior_bytes is not None else None))
        if args.limit is not None and len(jobs) >= args.limit:
            break
    if args.limit == 0:
        jobs = []

    def process(job):
        original, row = job['original'], job['row']
        if not hasattr(worker_state, 'fetcher'):
            worker_state.fetcher = ConcurrentFetcher(coordinator)
        try:
            record = base.retrieve(row, worker_state.fetcher, inventory_sha, protocol_sha)
        except (RuntimeError, AssertionError):
            raise
        except Exception as error:
            record = dict(schema_version=1, paper_id=original['paper_id'], original_title=original['title'],
                          status='unavailable', usable_for_judging=False,
                          null_reason='retrieval_processing_error', error=f'{type(error).__name__}: {error}',
                          completed_utc=base.utc(), inventory_sha256=inventory_sha, protocol_sha256=protocol_sha,
                          source_body_path=None, parsed_source_path=None, provenance=None)
        record['original_identifiers'] = base.clean_ids(original['identifiers'])
        if job['binding_supported']:
            resolution = record.setdefault('identity_resolution', {})
            resolution['method'] = 'audited_original_snapshot_identifier_binding/' + resolution.get('method', 'unresolved')
            record['snapshot_identifier_supplement'] = job['supplement']
            record['snapshot_supplement_path'] = base.relative(supplement_path)
            record['snapshot_supplement_sha256'] = supplement_sha
        if job['prior_primary_sha256']:
            record['prior_primary_checkpoint_sha256'] = job['prior_primary_sha256']
        record['io_concurrency'] = dict(workers=args.workers, request_start_interval_seconds=base.MIN_REQUEST_INTERVAL,
                                        global_RetryAfter_cooldown=True, exact_URL_locking=True)
        base.immutable_json(job['checkpoint'], record)
        return dict(paper_id=original['paper_id'], status=record['status'], reason=record.get('null_reason'),
                    direct_snapshot_pmcid=job['direct'], checkpoint=base.relative(job['checkpoint']))

    print(json.dumps(dict(event='starting', pending_checkpoints=len(jobs), workers=args.workers,
                          global_request_start_interval_seconds=base.MIN_REQUEST_INTERVAL)), flush=True)
    executor = ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix='public-source')
    futures = {executor.submit(process, job) for job in jobs}
    completed, last_progress = 0, time.monotonic()
    try:
        while futures:
            ready, futures = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
            for future in ready:
                result = future.result()
                completed += 1
                print(json.dumps(dict(result, completed_this_run=completed, pending_this_run=len(futures))), flush=True)
                # Summary writes stay in this one thread; workers only write their
                # distinct immutable checkpoints/content-addressed source objects.
                base.summarize(inventory, inventory_sha, protocol_sha)
            if time.monotonic() - last_progress >= 30:
                print(json.dumps(dict(event='progress', completed_this_run=completed, pending_this_run=len(futures),
                                      **coordinator.gate.snapshot())), flush=True)
                last_progress = time.monotonic()
    except BaseException:
        coordinator.gate.cancel()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    print(json.dumps(dict(event='completed', completed_this_run=completed, **coordinator.gate.snapshot())), flush=True)
    print(json.dumps(base.summarize(inventory, inventory_sha, protocol_sha), indent=2), flush=True)


if __name__ == '__main__':
    main()
