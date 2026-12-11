"""Summarize the resource pilot; intentionally never read relevance labels."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(path):
    data = read(path)
    times = sorted(row['seconds'] for row in data['timings'])
    return dict(model='Ettin-32M' if path.parent.name == 'ettin32_control' else 'Ettin-68M',
                device=data['device'], batch=data['batch_size'], observations=len(times),
                mean_seconds=statistics.mean(times), median_seconds=statistics.median(times),
                p95_nearest_rank_seconds=times[-1], max_seconds=max(times),
                cold_start_to_ready_seconds=data['cold_start_to_ready_seconds'],
                parameters=data['model_parameters'],
                memory_mib={key:value/2**20 for key,value in data['memory'].items() if key.endswith('_bytes')},
                swap_change_mib=(data['system_after']['swap_used_bytes']-data['system_before']['swap_used_bytes'])/2**20)


def compare(reference, other):
    a = {(r['query_id'],r['repeat']):r for r in reference['timings']}
    b = {(r['query_id'],r['repeat']):r for r in other['timings']}
    if a.keys() != b.keys():
        raise ValueError('Mismatched pilot observations')
    rows = []
    for key,x in a.items():
        y = b[key]
        if x['scores'].keys() != y['scores'].keys():
            raise ValueError('Candidate IDs changed')
        rows.append(dict(query_id=key[0],repeat=key[1],
                         max_abs_logit_difference=max(abs(v-y['scores'][d]) for d,v in x['scores'].items()),
                         top10_identical=x['ranking_ids'][:10] == y['ranking_ids'][:10],
                         top100_identical=x['ranking_ids'] == y['ranking_ids']))
    return dict(max_abs_logit_difference=max(r['max_abs_logit_difference'] for r in rows),
                top10_changed_observations=sum(not r['top10_identical'] for r in rows),
                top100_changed_observations=sum(not r['top100_identical'] for r in rows),rows=rows)


if __name__ == '__main__':
    paths = [HERE/f'{device}_batch{batch}.json' for device in ('cpu','mps') for batch in (1,4,8)]
    paths += [HERE/'ettin32_control'/f'{device}_batch{batch}.json' for device,batch in [('cpu',4),('mps',8)]]
    if not all(p.exists() for p in paths):
        raise ValueError('Wait until all eight measurements complete')
    summaries = [summarize(p) for p in paths]
    reference = read(paths[0])
    consistency = {p.stem:compare(reference,read(p)) for p in paths[:6]}
    repeats = {}
    for p in paths:
        data = read(p)
        first = {r['query_id']:r for r in data['timings'] if r['repeat']==1}
        differences = [dict(query_id=r['query_id'],
                            top100_identical=r['ranking_ids']==first[r['query_id']]['ranking_ids'],
                            max_abs_logit_difference=max(abs(v-first[r['query_id']]['scores'][d]) for d,v in r['scores'].items()))
                       for r in data['timings'] if r['repeat']==2]
        repeats[str(p.relative_to(HERE))] = differences
    original = read(HERE/'protected_before.json')
    changes = [name for name,expected in original.items() if not (ROOT/name).is_file() or digest(ROOT/name)!=expected]
    manifests_ok = {}
    for folder in [HERE,HERE/'ettin32_control']:
        manifest = read(folder/'model_manifest.json')
        manifests_ok[folder.name] = all(digest(folder/'model'/name)==expected for name,expected in manifest['files_sha256'].items())
    fixture_identical = digest(HERE/'candidate_pairs.json') == digest(HERE/'ettin32_control'/'candidate_pairs.json')
    verified = dict(protected_files=len(original),changed_protected_paths=changes,
                    only_allowed_gitignore_changed=set(changes)<= {'.gitignore'},
                    model_manifests_valid=manifests_ok,matched_fixtures_identical=fixture_identical,
                    device_batch_consistency=consistency,repeat_consistency=repeats,
                    relevance_evaluation_run=False,app_changed=False)
    if not verified['only_allowed_gitignore_changed'] or not all(manifests_ok.values()) or not fixture_identical:
        raise ValueError('Preservation verification failed')
    result = dict(configurations=summaries,fastest_tested_68m=min(summaries[:6],key=lambda r:r['median_seconds']),
                  timing_scope=reference['timing_scope'],memory_scope=reference['memory_scope'],
                  limitations='Five fixed queries, two repeats each; timing is exploratory and affected by other live Mac workloads. No relevance metrics, no full-pipeline timing.')
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (HERE/'verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(json.dumps(result,indent=2))
