"""Isolated batch-size experiment. Never edits live search settings or calls APIs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/minilm_batch_sizes_v1'
FIXTURES=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1/fixtures'


def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures():
    items={}
    for i in range(1,51):
        q=str(i);item=json.loads((FIXTURES/f'{q}.json').read_text())
        saved=item['papers'];papers=sorted(saved,key=lambda p:p['hybrid_rank'])
        if [p['hybrid_rank'] for p in papers]!=list(range(1,101)):raise ValueError('Original retrieval order missing')
        papers=[dict(document_id=p['document_id'],title=p['title'],text=p['text'],
                     rank=p['hybrid_rank'],score=p['hybrid_score']) for p in papers]
        items[q]=dict(query=item['query'],papers=papers,saved_ids=[p['document_id'] for p in saved],
                      saved_scores={p['document_id']:p['score'] for p in saved})
    return items


def worker(batch):
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    protocol=json.loads((OUT/'protocol.json').read_text());target=OUT/f'batch{batch}.json'
    if target.exists():raise FileExistsError('Configuration already measured')
    data=fixtures();state=dict(peak_rss_bytes=0,observed_mps_tensor_peak_bytes=0,observed_mps_driver_peak_bytes=0)
    rows=[];warm=[];report=dict(status='running',batch_size=batch,device='mps',precision='float32',
        candidates=100,max_pair_tokens=512,rows=rows,warmup_seconds=warm,memory=state)
    model=None
    try:
        from quality_cross_encoder import MiniLM
        tick=perf_counter();model=MiniLM(device='mps',batch_size=batch)
        model.torch.mps.synchronize();report['model_load_seconds']=perf_counter()-tick

        def memory(*unused):
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform!='darwin':rss*=1024
            state['peak_rss_bytes']=max(state['peak_rss_bytes'],rss)
            state['observed_mps_tensor_peak_bytes']=max(state['observed_mps_tensor_peak_bytes'],model.torch.mps.current_allocated_memory())
            state['observed_mps_driver_peak_bytes']=max(state['observed_mps_driver_peak_bytes'],model.torch.mps.driver_allocated_memory())
            if rss>2*2**30 or state['observed_mps_driver_peak_bytes']>3*2**30:
                raise MemoryError('Resource guard exceeded: RSS2GiB or MPS driver3GiB')

        memory()
        for q in ['1','25']:
            _,trace=model.rerank(data[q]['query'],data[q]['papers']);warm.append(trace['seconds']);memory()
        for index,q in enumerate(protocol['query_order']):
            item=data[q];model.torch.mps.synchronize();tick=perf_counter()
            ranked,trace=model.rerank(item['query'],item['papers']);model.torch.mps.synchronize()
            wall=perf_counter()-tick;memory()
            ids=[p['document_id'] for p in ranked];scores={p['document_id']:p['score'] for p in ranked}
            if len(ids)!=100 or set(ids)!=set(item['saved_ids']):raise ValueError('Candidate identity changed')
            rows.append(dict(query_id=q,seconds=wall,trace_seconds=trace['seconds'],ranking_ids=ids,scores=scores,
                same_order_as_saved=ids==item['saved_ids'],max_score_delta_vs_saved=max(abs(scores[d]-item['saved_scores'][d]) for d in scores)))
            if (index+1)%10==0:
                write(target,report);print(json.dumps(dict(batch=batch,completed=index+1,queries=50,seconds=wall,memory=state)),flush=True)
        # More frequent memory observations in a separate, untimed five-query pass.
        # Hooks run after each forward; driver memory includes allocator caching.
        hook=model.model.register_forward_hook(memory)
        try:
            for q in ['1','12','25','38','50']:model.rerank(data[q]['query'],data[q]['papers']);memory()
        finally:hook.remove()
        report.update(status='complete',timing_scope='Warm MiniLM only, including tokenization, inference, CPU score transfer and sorting. Excludes model loading and separate resource-hook pass.',
            memory_scope='Fresh process per batch. OS process peak RSS; observed MPS allocations at query boundaries and forward hooks. Unified-memory figures overlap; do not add RSS and MPS.',
            input_fixture_hash=hashlib.sha256(json.dumps({q:dict(query=v['query'],papers=v['papers']) for q,v in data.items()},sort_keys=True).encode()).hexdigest())
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:write(target,report)


def summarize():
    # Imports shared evaluator through the normal SciFact-compatible path setup.
    from quality_experiment_search import QualitySearch
    from evaluation_support import read_inputs,library_metrics
    _,judgments,_=read_inputs();reports={b:json.loads((OUT/f'batch{b}.json').read_text()) for b in [16,8,32]}
    reference={r['query_id']:r for r in reports[16]['rows']};summary={}
    for batch,report in reports.items():
        if report['status']!='complete' or len(report['rows'])!=50:raise ValueError('Incomplete configuration')
        if report['input_fixture_hash']!=reports[16]['input_fixture_hash']:raise ValueError('Input fixture changed')
        rows=report['rows'];comparisons=[]
        for row in rows:
            other=reference[row['query_id']];differences=[abs(row['scores'][d]-other['scores'][d]) for d in row['scores']]
            comparisons.append(dict(query_id=row['query_id'],scores_exactly_equal=all(d==0 for d in differences),
                max_absolute_score_delta=max(differences),all100_order_equal=row['ranking_ids']==other['ranking_ids'],
                top20_order_equal=row['ranking_ids'][:20]==other['ranking_ids'][:20],
                top20_members_equal=set(row['ranking_ids'][:20])==set(other['ranking_ids'][:20]),
                top10_order_equal=row['ranking_ids'][:10]==other['ranking_ids'][:10]))
        times=np.asarray([r['seconds'] for r in rows]);_,metrics=library_metrics(judgments,{r['query_id']:r['ranking_ids'] for r in rows})
        summary[str(batch)]=dict(mean_seconds=float(times.mean()),median_seconds=float(np.median(times)),
            p95_seconds=float(np.quantile(times,.95)),memory=report['memory'],metrics=metrics,
            saved_order_mismatches=sum(not r['same_order_as_saved'] for r in rows),
            max_score_delta_vs_saved=max(r['max_score_delta_vs_saved'] for r in rows),
            exact_score_query_matches=sum(c['scores_exactly_equal'] for c in comparisons),
            max_absolute_score_delta_vs16=max(c['max_absolute_score_delta'] for c in comparisons),
            all100_order_mismatches=sum(not c['all100_order_equal'] for c in comparisons),
            top20_order_mismatches=sum(not c['top20_order_equal'] for c in comparisons),
            top20_membership_mismatches=sum(not c['top20_members_equal'] for c in comparisons),
            top10_order_mismatches=sum(not c['top10_order_equal'] for c in comparisons))
        write(OUT/f'comparison_batch{batch}.json',comparisons)
    manifest=json.loads((OUT/'protected_before.json').read_text())
    if any(sha(Path(p))!=h for p,h in manifest.items()):raise ValueError('Protected existing file changed')
    result=dict(queries_per_batch=50,paid_calls=0,batches=summary,production_and_saved_evaluations_unchanged=True,
                streamlit_changed=False,scope='Isolated reranker on frozen original BM25 candidates; not a new live Haiku evaluation.')
    write(OUT/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,choices=[8,16,32]);parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.summarize:return summarize()
    OUT.mkdir(exist_ok=False)
    order=[str(i) for i in range(1,51)];random.Random(20261129).shuffle(order)
    protected=[ROOT/n for n in ['app.py','streamlit_haiku_engine.py','haiku_live_client.py','quality_model_worker.py',
        'quality_cross_encoder.py','quality_experiment_search.py','haiku_relevance_prompt.py']]
    protected+=list((ROOT/'results/ndcg_improvement').rglob('evaluation.json'))
    protected+=list((ROOT/'results/ndcg_improvement').rglob('rankings.tsv'))
    protected+=list(FIXTURES.glob('*.json'))
    write(OUT/'protected_before.json',{str(p):sha(p) for p in protected})
    write(OUT/'protocol.json',dict(query_order=order,batch_run_order=[16,8,32],device='mps',precision='float32',
        max_pair_tokens=512,candidates=100,initial_model_batch_size=16,paid_calls=0,
        design='Separate sequential fresh processes; same shuffled query order; no overlapping model execution. Timing hooks excluded; fresh allocator per batch.',
        score_policy='Report exact equality and absolute differences separately. No tolerance is treated as bit-identical.',
        memory_guard=dict(process_rss_bytes=2*2**30,mps_driver_bytes=3*2**30)))
    for batch in [16,8,32]:
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(Path(__file__).resolve()),'--worker',str(batch)],check=True,cwd=ROOT)
    summarize()


if __name__=='__main__':main()
