"""Isolated FP32 score-readback pilot. No production code or API calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from quality_cross_encoder import MiniLM
from tinybert_reranker import rank_from_scores

OUT=ROOT/'results/minilm_score_transfers_v1'
QUERIES=['1','12','25','38','50']
MODES=['per_batch','deferred']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name,value):
    path=OUT/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


class DeferredReadMiniLM(MiniLM):
    """Identical model passes; one final CPU score read instead of one per pass."""
    def rerank(self,query,documents):
        if not query.strip():raise ValueError('A query is required')
        tick=perf_counter()
        texts=[d['title']+'\n'+d['text'] for d in documents]
        unique=list(dict.fromkeys(texts))
        if not unique:return [],dict(seconds=0.,candidates=0,unique_texts=0,device=self.device,batch_size=self.batch_size,score_readbacks=0,model_passes=0)
        tokens=self.tokenizer([query]*len(unique),unique,max_length=512,truncation='only_second',padding=False)
        order=sorted(range(len(unique)),key=lambda i:(-len(tokens['input_ids'][i]),i))
        unique_scores=np.zeros(len(unique),dtype=np.float64)
        parts=[]
        for start in range(0,len(order),self.batch_size):
            indices=order[start:start+self.batch_size]
            batch=[{key:values[i] for key,values in tokens.items()} for i in indices]
            encoded=self.tokenizer.pad(batch,padding=True,return_tensors='pt').to(self.device)
            with self.torch.inference_mode():values=self.model(**encoded).logits.detach().reshape(-1)
            if values.numel()!=len(indices):raise ValueError('Invalid reranker score count')
            parts.append(values)
        with self.torch.inference_mode():values=self.torch.cat(parts).cpu().numpy().reshape(-1)
        if len(values)!=len(unique) or not np.all(np.isfinite(values)):raise ValueError('Invalid reranker scores')
        unique_scores[order]=values
        lookup=dict(zip(unique,unique_scores));scores=[lookup[text] for text in texts]
        rows=rank_from_scores(documents,scores)
        return rows,dict(seconds=perf_counter()-tick,candidates=len(documents),unique_texts=len(unique),
            device=self.device,batch_size=self.batch_size,score_readbacks=1,model_passes=len(parts))


def inputs():
    from benchmark_minilm_batches import fixtures
    items=fixtures();return {q:items[q] for q in QUERIES}


def run(model,mode,item):
    model.torch.mps.synchronize();tick=perf_counter()
    method=MiniLM.rerank if mode=='per_batch' else DeferredReadMiniLM.rerank
    ranked,trace=method(model,item['query'],item['papers'])
    model.torch.mps.synchronize();elapsed=perf_counter()-tick
    if mode=='per_batch':
        count=(trace['unique_texts']+model.batch_size-1)//model.batch_size
        trace.update(score_readbacks=count,model_passes=count)
    assert len(ranked)==100 and {r['document_id'] for r in ranked}==set(item['saved_ids'])
    return dict(seconds=elapsed,ranking_ids=[r['document_id'] for r in ranked],
        scores={r['document_id']:r['score'] for r in ranked},trace=trace)


def worker(kind):
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    if (OUT/f'{kind}.json').exists():raise FileExistsError('Worker already measured')
    items=inputs();tick=perf_counter();model=MiniLM(device='mps',batch_size=8)
    model.torch.mps.synchronize();load=perf_counter()-tick
    assert {p.dtype for p in model.model.parameters()}=={model.torch.float32}
    state=dict(peak_rss_bytes=0,observed_mps_tensor_peak_bytes=0,observed_mps_driver_peak_bytes=0)
    def observe(*unused):
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform!='darwin':rss*=1024
        state['peak_rss_bytes']=max(state['peak_rss_bytes'],rss)
        state['observed_mps_tensor_peak_bytes']=max(state['observed_mps_tensor_peak_bytes'],model.torch.mps.current_allocated_memory())
        state['observed_mps_driver_peak_bytes']=max(state['observed_mps_driver_peak_bytes'],model.torch.mps.driver_allocated_memory())
        if rss>2*2**30 or state['observed_mps_driver_peak_bytes']>3*2**30:raise MemoryError('Resource guard exceeded')
    observe();rows=[];warm=[]
    modes=MODES if kind=='paired' else [kind]
    for mode in modes:
        for q in ['1','25']:warm.append(dict(mode=mode,query_id=q,seconds=run(model,mode,items[q])['seconds']));observe()
    report=dict(status='running',kind=kind,rows=rows,memory=state,warmup=warm,model_load_seconds=load,
        input_sha256=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest(),
        settings=dict(precision='float32',batch_size=8,device='mps',candidates=100,max_pair_tokens=512),API_calls=0)
    try:
        for repeat in range(2 if kind=='paired' else 1):
            for index,q in enumerate(QUERIES):
                order=(MODES if (repeat+index)%2==0 else list(reversed(MODES))) if kind=='paired' else modes
                for mode in order:
                    value=run(model,mode,items[q]);observe()
                    rows.append(dict(query_id=q,mode=mode,repeat=repeat+1,**value))
                    write(f'{kind}.json',report)
                print(json.dumps(dict(worker=kind,query=q,repeat=repeat+1)),flush=True)
        if kind!='paired':
            hook=model.model.register_forward_hook(observe)
            try:
                for q in QUERIES:run(model,kind,items[q]);observe()
            finally:hook.remove()
        report.update(status='complete',timing_scope='Warm MiniLM only; includes tokenization, all model passes, CPU score read, checks and sorting. Excludes loading, warm-up and memory-hook pass.',
            memory_scope='Isolated process per mode for comparison. OS peak RSS plus observed MPS allocations at query boundaries and after forwards. Paired process memory not compared; figures overlap on unified memory.')
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:write(f'{kind}.json',report)


def summarize():
    from quality_experiment_search import QualitySearch
    from evaluation_support import read_inputs,library_metrics
    from streamlit_result_cache import asset_revision
    reports={n:json.loads((OUT/f'{n}.json').read_text()) for n in [*MODES,'paired']}
    assert all(r['status']=='complete' for r in reports.values())
    assert len({r['input_sha256'] for r in reports.values()})==1
    control={r['query_id']:r for r in reports['per_batch']['rows']}
    old={r['query_id']:r for r in json.loads((ROOT/'results/minilm_batch_sizes_v1/batch8.json').read_text())['rows']}
    assert all(control[q]['ranking_ids']==old[q]['ranking_ids'] and control[q]['scores']==old[q]['scores'] for q in QUERIES)
    comparisons=[]
    for kind,report in reports.items():
        for r in report['rows']:
            reference=control[r['query_id']]
            comparisons.append(dict(worker=kind,query_id=r['query_id'],mode=r['mode'],repeat=r['repeat'],
                all100_ranks_identical=r['ranking_ids']==reference['ranking_ids'],
                top20_identical=r['ranking_ids'][:20]==reference['ranking_ids'][:20],
                scores_exactly_equal=r['scores']==reference['scores'],
                max_absolute_score_difference=max(abs(v-reference['scores'][d]) for d,v in r['scores'].items()),
                model_passes=r['trace']['model_passes'],explicit_score_readbacks=r['trace']['score_readbacks']))
    _,qrels,_=read_inputs();qrels={q:qrels[q] for q in QUERIES};summary={}
    for mode in MODES:
        isolated=reports[mode];timings=[r['seconds'] for r in isolated['rows']]
        paired=[r for r in reports['paired']['rows'] if r['mode']==mode]
        first={r['query_id']:r for r in isolated['rows']}
        _,metrics=library_metrics(qrels,{q:r['ranking_ids'] for q,r in first.items()})
        summary[mode]=dict(isolated_mean_seconds=float(np.mean(timings)),isolated_median_seconds=float(np.median(timings)),
            paired_mean_seconds=float(np.mean([r['seconds'] for r in paired])),
            paired_median_seconds=float(np.median([r['seconds'] for r in paired])),memory=isolated['memory'],metrics=metrics)
    manifest=json.loads((OUT/'protected_before.json').read_text());assert all(sha(Path(p))==h for p,h in manifest.items())
    protocol=json.loads((OUT/'protocol.json').read_text());assert protocol['streamlit_cache_revision_before']==asset_revision()
    result=dict(status='complete',queries=5,batch_size=8,precision='float32',results=summary,comparisons=comparisons,
        all_scores_exact=all(c['scores_exactly_equal'] for c in comparisons),all_ranks_identical=all(c['all100_ranks_identical'] for c in comparisons),
        maximum_score_difference=max(c['max_absolute_score_difference'] for c in comparisons),
        control_matches_current_saved_batch8_exactly=True,Streamlit_and_cache_revision_unchanged=True,
        production_and_saved_evaluations_unchanged=True,API_calls=0)
    write('summary.json',result);print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=[*MODES,'paired']);parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.summarize:return summarize()
    from streamlit_result_cache import asset_revision
    OUT.mkdir(exist_ok=False)
    files=[ROOT/n for n in ['app.py','streamlit_result_cache.py','streamlit_haiku_engine.py','quality_cross_encoder.py',
        'quality_model_worker.py','quality_experiment_search.py','haiku_live_client.py','haiku_relevance_prompt.py']]
    files+=list((ROOT/'results/ndcg_improvement').rglob('evaluation.json'))+list((ROOT/'results/ndcg_improvement').rglob('rankings.tsv'))
    write('protected_before.json',{str(p):sha(p) for p in files})
    write('protocol.json',dict(query_ids=QUERIES,precision='float32',batch_size=8,candidates=100,max_pair_tokens=512,
        workers=[*MODES,'paired'],timing_design='Isolated modes: five queries once. Primary paired timings: two repetitions, alternating mode order on one unchanged model.',
        score_reads='Per-batch baseline vs one deferred torch.cat/CPU read. Same model passes and per-batch input transfers.',
        memory_guard=dict(process_rss_bytes=2*2**30,mps_driver_bytes=3*2**30),API_calls=0,
        streamlit_cache_revision_before=asset_revision()))
    for mode in [*MODES,'paired']:
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(Path(__file__).resolve()),'--worker',mode],cwd=ROOT,check=True)
    summarize()


if __name__=='__main__':main()
