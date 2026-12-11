"""Isolated all50-query FP16/FP32 MiniLM comparison. No live code or APIs are changed."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/minilm_fp16_full_v1'
QUERIES=[str(i) for i in range(1,51)]
import random
random.Random(20261130).shuffle(QUERIES)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def inputs():
    from benchmark_minilm_batches import fixtures
    all_items=fixtures();return {q:all_items[q] for q in QUERIES}


def worker(precision):
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from quality_cross_encoder import MiniLM,HERE as MODEL_HOME

    class PrecisionMiniLM(MiniLM):
        #Same construction settings as production. Only dtype is variable;
        #the tokenizer, token limits, batching and rerank method are inherited.
        def __init__(self,dtype):
            manifest=json.loads((MODEL_HOME/'model_manifest.json').read_text())
            for n,h in manifest['files_sha256'].items():
                if sha(MODEL_HOME/'model'/n)!=h:raise ValueError('Pinned MiniLM asset changed')
            torch.set_num_threads(4);torch.manual_seed(42)
            if not torch.backends.mps.is_available():raise ValueError('MPS unavailable')
            self.torch=torch;self.device='mps';self.batch_size=8
            self.tokenizer=AutoTokenizer.from_pretrained(MODEL_HOME/'model',local_files_only=True,trust_remote_code=False)
            self.model=AutoModelForSequenceClassification.from_pretrained(MODEL_HOME/'model',local_files_only=True,
                trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa').eval().to(device=self.device,dtype=dtype)

    target=f'{precision}.json'
    if (OUT/target).exists():raise FileExistsError('Precision configuration already measured')
    items=inputs();rows=[];warm=[]
    memory=dict(peak_rss_bytes=0,observed_mps_tensor_peak_bytes=0,observed_mps_driver_peak_bytes=0)
    report=dict(status='running',precision=precision,batch_size=8,device='mps',max_pair_tokens=512,candidates=100,
        rows=rows,warmup_seconds=warm,memory=memory,versions={p:version(p) for p in ['torch','transformers','numpy']})
    try:
        dtype=torch.float16 if precision=='fp16' else torch.float32
        tick=perf_counter();model=PrecisionMiniLM(dtype);torch.mps.synchronize()
        report['model_load_seconds']=perf_counter()-tick
        assert {p.dtype for p in model.model.parameters()}=={dtype}
        report['parameter_bytes']=sum(p.numel()*p.element_size() for p in model.model.parameters())
        report['parameter_count']=sum(p.numel() for p in model.model.parameters())
        report['floating_parameter_dtype']=str(dtype)

        def observe(*unused):
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform!='darwin':rss*=1024
            memory['peak_rss_bytes']=max(memory['peak_rss_bytes'],rss)
            memory['observed_mps_tensor_peak_bytes']=max(memory['observed_mps_tensor_peak_bytes'],torch.mps.current_allocated_memory())
            memory['observed_mps_driver_peak_bytes']=max(memory['observed_mps_driver_peak_bytes'],torch.mps.driver_allocated_memory())
            if rss>2*2**30 or memory['observed_mps_driver_peak_bytes']>3*2**30:raise MemoryError('Pilot memory guard exceeded')

        observe()
        for q in ['1','25']:
            _,trace=model.rerank(items[q]['query'],items[q]['papers']);warm.append(trace['seconds']);observe()
        for repeat in range(1):
            order=QUERIES[repeat:]+QUERIES[:repeat]
            for index,q in enumerate(order,1):
                item=items[q];torch.mps.synchronize();tick=perf_counter()
                ranked,trace=model.rerank(item['query'],item['papers']);torch.mps.synchronize()
                elapsed=perf_counter()-tick;observe()
                assert len(ranked)==100 and {p['document_id'] for p in ranked}==set(item['saved_ids'])
                rows.append(dict(query_id=q,query=item['query'],repeat=repeat+1,seconds=elapsed,
                    ranking_ids=[p['document_id'] for p in ranked],scores={p['document_id']:p['score'] for p in ranked}))
                write(target,report)
                if index%10==0:print(json.dumps(dict(precision=precision,completed=index,queries=50,seconds=elapsed,memory=memory)),flush=True)
            print(json.dumps(dict(precision=precision,repeats_finished=repeat+1,queries=50,memory=memory)),flush=True)
        #Instrument memory separately so hook overhead does not affect timing.
        hook=model.model.register_forward_hook(observe)
        try:
            for q in ['1','12','25','38','50']:model.rerank(items[q]['query'],items[q]['papers']);observe()
        finally:hook.remove()
        report.update(status='complete',input_sha256=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest(),
            timing_scope='Warm reranker only: tokenization, padding, inference, CPU score transfer, sorting. Loading and resource hooks excluded.',
            memory_scope='Fresh process; OS lifetime peak RSS, observed MPS tensor/driver allocations at query boundaries and forward hooks. Unified memory overlaps; figures are not additive.')
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:write(target,report)


def summarize():
    import numpy as np
    from quality_experiment_search import QualitySearch
    from evaluation_support import read_inputs,library_metrics
    from streamlit_result_cache import asset_revision
    _,qrels,_=read_inputs();qrels={q:qrels[q] for q in QUERIES}
    reports={n:json.loads((OUT/f'{n}.json').read_text()) for n in ['fp32','fp16']}
    assert all(r['status']=='complete' and len(r['rows'])==50 for r in reports.values())
    assert reports['fp32']['input_sha256']==reports['fp16']['input_sha256']
    assert reports['fp32']['parameter_count']==reports['fp16']['parameter_count']
    reference={r['query_id']:r for r in reports['fp32']['rows'] if r['repeat']==1}
    batch8=json.loads((ROOT/'results/minilm_batch_sizes_v1/batch8.json').read_text())
    old={r['query_id']:r for r in batch8['rows'] if r['query_id'] in QUERIES}
    assert all(reference[q]['ranking_ids']==old[q]['ranking_ids'] and reference[q]['scores']==old[q]['scores'] for q in QUERIES)
    summaries={};comparisons=[]
    for name,report in reports.items():
        rows=report['rows'];times=[r['seconds'] for r in rows];first={r['query_id']:r for r in rows if r['repeat']==1}
        _,metrics=library_metrics(qrels,{q:r['ranking_ids'] for q,r in first.items()})
        summaries[name]=dict(mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),
            p95_seconds=float(np.quantile(times,.95)),memory=report['memory'],parameter_bytes=report['parameter_bytes'],metrics=metrics,
            per_query_mean_seconds={q:float(np.mean([r['seconds'] for r in rows if r['query_id']==q])) for q in QUERIES},
            repeat_order_changes=sum(r['ranking_ids']!=first[r['query_id']]['ranking_ids'] for r in rows))
    for q,base in reference.items():
        alt=next(r for r in reports['fp16']['rows'] if r['query_id']==q and r['repeat']==1)
        a,b=base['ranking_ids'],alt['ranking_ids'];common=set(a[:20])&set(b[:20])
        comparisons.append(dict(query_id=q,query=base['query'],top20_identical_order=a[:20]==b[:20],
            top20_common_papers=len(common),top20_matching_positions=sum(x==y for x,y in zip(a[:20],b[:20])),
            top10_identical_order=a[:10]==b[:10],all100_identical_order=a==b,
            entered_top20=[d for d in b[:20] if d not in a[:20]],left_top20=[d for d in a[:20] if d not in b[:20]],
            max_absolute_score_difference=max(abs(base['scores'][d]-alt['scores'][d]) for d in a),
            rank_changes=[dict(document_id=d,fp32_rank=a.index(d)+1,fp16_rank=b.index(d)+1) for d in dict.fromkeys(a[:20]+b[:20]) if a.index(d)!=b.index(d)]))
    fp32_metrics,_=library_metrics(qrels,{q:r['ranking_ids'] for q,r in reference.items()})
    fp16_rows={r['query_id']:r for r in reports['fp16']['rows']}
    fp16_metrics,_=library_metrics(qrels,{q:r['ranking_ids'] for q,r in fp16_rows.items()})
    for comparison in comparisons:
        q=comparison['query_id']
        comparison.update(fp32_metrics=fp32_metrics[q],fp16_metrics=fp16_metrics[q],
            ndcg_delta=fp16_metrics[q]['nDCG@10']-fp32_metrics[q]['nDCG@10'],
            entered_top20_judgments={d:qrels[q].get(d,'unjudged') for d in comparison['entered_top20']},
            left_top20_judgments={d:qrels[q].get(d,'unjudged') for d in comparison['left_top20']})
    write('comparisons.json',comparisons)
    protocol=json.loads((OUT/'protocol.json').read_text());manifest=json.loads((OUT/'protected_before.json').read_text())
    assert all(sha(Path(p))==h for p,h in manifest.items())
    assert asset_revision()==protocol['streamlit_cache_revision_before']
    result=dict(status='passed',queries=50,repeats_per_query=1,batch_size=8,results=summaries,comparisons=comparisons,
        fp32_control_matches_saved_current_batch8_exactly=True,streamlit_and_existing_cache_revision_unchanged=True,
        production_files_and_evaluations_unchanged=True,API_calls=0,
        scope='All50-topic warm MiniLM precision comparison, not complete search or fresh Haiku evaluation. Separate serial fresh processes; speed subject to background load and temperature.')
    result['ranking_changes']=dict(top20_order_changes=sum(not c['top20_identical_order'] for c in comparisons),
        top20_membership_changes=sum(c['top20_common_papers']!=20 for c in comparisons),
        top10_order_changes=sum(not c['top10_identical_order'] for c in comparisons),
        all100_order_changes=sum(not c['all100_identical_order'] for c in comparisons),
        minimum_top20_common_papers=min(c['top20_common_papers'] for c in comparisons),
        mean_top20_common_papers=float(np.mean([c['top20_common_papers'] for c in comparisons])))
    result['ndcg_changes']=dict(wins=sum(c['ndcg_delta']>1e-12 for c in comparisons),
        ties=sum(abs(c['ndcg_delta'])<=1e-12 for c in comparisons),
        losses=sum(c['ndcg_delta']< -1e-12 for c in comparisons))
    write('summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['fp32','fp16']);parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.summarize:return summarize()
    from streamlit_result_cache import asset_revision
    OUT.mkdir(exist_ok=False)
    protected=[ROOT/n for n in ['app.py','streamlit_result_cache.py','streamlit_haiku_engine.py','quality_cross_encoder.py',
        'quality_model_worker.py','quality_experiment_search.py','haiku_live_client.py','haiku_relevance_prompt.py']]
    protected+=list((ROOT/'results/ndcg_improvement').rglob('evaluation.json'))+list((ROOT/'results/ndcg_improvement').rglob('rankings.tsv'))
    write('protected_before.json',{str(p):sha(p) for p in protected})
    write('protocol.json',dict(query_ids=QUERIES,repeats=1,batch_size=8,max_pair_tokens=512,candidates=100,
        device='mps',only_variable='FP32 vs FP16 floating-point model dtype',run_order=['fp32','fp16'],
        warmup_queries=['1','25'],resource_guard=dict(process_rss_bytes=2*2**30,mps_driver_bytes=3*2**30),
        streamlit_cache_revision_before=asset_revision(),API_calls=0))
    for name in ['fp32','fp16']:
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(Path(__file__).resolve()),'--worker',name],check=True,cwd=ROOT)
    summarize()


if __name__=='__main__':main()
