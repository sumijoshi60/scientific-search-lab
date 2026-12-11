"""Summarize speed/memory and numerical consistency, without relevance labels."""
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def percentile(values,q):
    values = sorted(values)
    p = (len(values)-1)*q
    low = int(p)
    return values[low]+(values[min(low+1,len(values)-1)]-values[low])*(p-low)


def summarize(data):
    values = [row['seconds'] for row in data['timings']]
    return dict(median_seconds=statistics.median(values),mean_seconds=statistics.mean(values),
                p95_seconds=percentile(values,.95),max_seconds=max(values),
                requests=len(values),above_1_5_seconds=sum(v>1.5 for v in values),
                peak_rss_mib=data['memory']['peak_rss_bytes']/2**20,
                observed_mps_current_peak_mib=data['memory']['observed_mps_current_peak_bytes']/2**20,
                observed_mps_driver_peak_mib=data['memory']['observed_mps_driver_peak_bytes']/2**20)


def main():
    paths = [HERE/f'{device}_batch{batch}.json' for device in ['cpu','mps'] for batch in [1,4,8]]
    data = {p.stem:json.loads(p.read_text()) for p in paths}
    summaries = {name:summarize(d) for name,d in data.items()}
    reference = {row['query_id']:row for row in data['cpu_batch1']['timings'] if row['repeat']==1}
    consistency = {}
    for name,d in data.items():
        max_delta = 0.
        top10_changed = top100_changed = repeat_top10_changed = 0
        first_pass = {}
        for row in d['timings']:
            expected = reference[row['query_id']]
            if set(row['scores']) != set(expected['scores']) or len(row['ranking_ids']) != 100:
                raise ValueError('Missing/added candidate IDs')
            max_delta = max(max_delta,max(abs(v-expected['scores'][doc]) for doc,v in row['scores'].items()))
            if row['repeat']==1:
                first_pass[row['query_id']] = row
                top10_changed += row['ranking_ids'][:10]!=expected['ranking_ids'][:10]
                top100_changed += row['ranking_ids']!=expected['ranking_ids']
            else:
                repeat_top10_changed += row['ranking_ids'][:10]!=first_pass[row['query_id']]['ranking_ids'][:10]
        consistency[name] = dict(max_abs_score_difference_vs_cpu_batch1=max_delta,
            top10_orders_different_vs_cpu_batch1=top10_changed,
            top100_orders_different_vs_cpu_batch1=top100_changed,
            repeated_query_top10_changes=repeat_top10_changed,
            candidate_membership_preserved=True)
    best = min(summaries,key=lambda n:summaries[n]['median_seconds'])
    controls = {device:json.loads((HERE/f'minilm_control_{device}.json').read_text()) for device in ['cpu','mps']}
    report = dict(configurations=summaries,consistency=consistency,
        fastest_observed_configuration=best,matched_minilm_controls={name:summarize(d) for name,d in controls.items()},
        query_ids=['1','12','25','38','50'],unique_queries=5,timed_passes=2,
        full_evaluation_run=False,quality_metrics_calculated=False,
        latency_caution='Reranking-only, ten timed calls per configuration on five topics, not a 50-query end-to-end latency study. p95 is descriptive only. Separate serial runs do not control thermal or background-load variation.',
        memory_caution='OS peak RSS and observed MPS current/driver allocations overlap on unified memory. Do not add them or call them whole-app RAM. MPS is sampled after forward passes, not continuous peak profiling.')
    (HERE/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
