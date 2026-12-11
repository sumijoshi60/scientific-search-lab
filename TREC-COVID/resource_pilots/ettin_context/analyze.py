"""Summarize resources and coverage; no qrels or relevance metric inputs."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def percentile(values,q):
    values = sorted(values)
    p = (len(values)-1)*q
    i = int(p)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(p-i)


def main():
    protocol = json.loads((HERE/'protocol.json').read_text())
    runs = {n:json.loads((HERE/f'{n}.json').read_text()) for n in protocol['configurations']}
    fixture = json.loads((HERE/'candidate_pairs.json').read_text())['queries']
    baseline = {r['query_id']:r for r in runs['baseline512']['timings'] if r['repeat']==1}
    saved = {}
    with (ROOT/'results/ndcg_improvement/ettin32_full_v1/ettin/rankings.tsv').open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            saved.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    reference_delta = 0.
    for q,r in baseline.items():
        assert r['ranking_ids']==[doc for doc,_ in saved[q]]
        reference_delta = max(reference_delta,max(abs(r['scores'][d]-s) for d,s in saved[q]))
    assert reference_delta<1e-4
    report = {}
    for name,d in runs.items():
        times = [r['seconds'] for r in d['timings']]
        short_delta = 0.
        repeats_changed = 0
        first = {}
        for r in d['timings']:
            q = r['query_id']
            ids = {p['document_id'] for p in fixture[q]['papers']}
            assert len(r['ranking_ids'])==100 and set(r['ranking_ids'])==ids==set(r['scores'])
            if r['repeat']==1:first[q] = r
            else:repeats_changed += r['ranking_ids']!=first[q]['ranking_ids']
            for doc,v in r['scores'].items():
                if d['input_audit'][q][doc]['full_pair_tokens']<=512:
                    short_delta = max(short_delta,abs(v-baseline[q]['scores'][doc]))
            if name=='passages512':
                for paper in fixture[q]['papers']:
                    spans = r['passage_spans'][paper['document_id']]
                    cursor = 0
                    for span in spans:
                        assert 0<=span['start']<=span['end']<=len(paper['text'])
                        assert span['start']<=cursor
                        cursor = max(cursor,span['end'])
                    assert cursor==len(paper['text'])
        assert short_delta<1e-3
        cap = d['parameters']['pair_cap']
        assert d['observed_shapes']['max_padded_pair_tokens']<=cap
        report[name] = dict(median_seconds=statistics.median(times),mean_seconds=statistics.mean(times),
            p95_seconds=percentile(times,.95),maximum_seconds=max(times),timed_calls=len(times),
            calls_over_1_5_seconds=sum(t>1.5 for t in times),
            memory=d['memory'],max_observed_padded_tokens=d['observed_shapes']['max_padded_pair_tokens'],
            model_load_including_import_seconds=d['model_load_including_import_seconds'],
            model_load_plus_warmup_seconds=d['cold_ready_seconds'],
            first_pass_pairs=sum(r['pairs'] for r in first.values()),
            max_pairs_per_query=max(r['pairs'] for r in first.values()),
            max_passages_per_paper=max(r['max_passages_per_document'] for r in first.values()),
            max_score_delta_on_inputs_already_fitting512=short_delta,
            repeated_order_changes=repeats_changed,
            swap_before=d['system_swap_before'],swap_after=d['system_swap_after'])
    assert runs['whole1024']['observed_shapes']['max_padded_pair_tokens']>512
    audit = runs['baseline512']['input_audit']
    coverage = dict(candidate_pairs=500,
        pairs_longer_than512=sum(v['full_pair_tokens']>512 for row in audit.values() for v in row.values()),
        pairs_longer_than1024=sum(v['full_pair_tokens']>1024 for row in audit.values() for v in row.values()),
        passage_abstract_character_coverage_verified=True)
    mask_id = '8ko7mmu3'
    mask = dict(document_id=mask_id,full_pair_tokens=audit['18'][mask_id]['full_pair_tokens'],
        title=next(p['title'] for p in fixture['18']['papers'] if p['document_id']==mask_id),
        passage_spans=next(r for r in runs['passages512']['timings'] if r['query_id']=='18')['passage_spans'][mask_id])
    protected = json.loads((HERE/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if not Path(f).exists() or hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    assert changed==['.gitignore'],changed
    result = dict(configurations=report,coverage=coverage,mask_example=mask,
        baseline_reference_max_score_delta=reference_delta,baseline_reference_orders_match=True,
        protected_existing_files=len(protected),intentional_changes=changed,
        all_other_existing_files_unchanged=True,quality_metrics_calculated=False,full50_evaluation_run=False,
        caution='Five reused topics, two timed passes each. Reranking-only, not full search. Batch4 for1024 vs8 for512, so this compares practical configurations rather than a single-variable length ablation. No accuracy inference from resources or raw scores.')
    (HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
