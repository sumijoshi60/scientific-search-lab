"""Counterbalanced diagnostic of the three largest FP16 timing outliers."""
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from quality_cross_encoder import MiniLM
from benchmark_minilm_batches import fixtures

OUT=ROOT/'results/minilm_fp16_full_v1'


def main():
    target=OUT/'timing_recheck.json'
    if target.exists():raise FileExistsError('Timing diagnostic already recorded')
    import torch
    import numpy as np
    data=fixtures();full={p:json.loads((OUT/f'{p}.json').read_text()) for p in ['fp32','fp16']}
    expected={p:{r['query_id']:r for r in full[p]['rows']} for p in full}
    queries=[r['query_id'] for r in sorted(full['fp16']['rows'],key=lambda r:-r['seconds'])[:3]]
    #Two independent copies keep the FP32 weights intact. This phase measures
    #timing only; isolated-process memory remains in the original measurements.
    models={p:MiniLM(device='mps',batch_size=8) for p in ['fp32','fp16']}
    models['fp16'].model.to(dtype=torch.float16)
    for p,model in models.items():
        for q in ['1','25']:model.rerank(data[q]['query'],data[q]['papers'])
    rows=[]
    for repeat in range(2):
        for index,q in enumerate(queries):
            order=['fp32','fp16'] if (repeat+index)%2==0 else ['fp16','fp32']
            for precision in order:
                model=models[precision];torch.mps.synchronize();tick=perf_counter()
                ranked,_=model.rerank(data[q]['query'],data[q]['papers']);torch.mps.synchronize()
                elapsed=perf_counter()-tick;reference=expected[precision][q]
                assert [p['document_id'] for p in ranked]==reference['ranking_ids']
                delta=max(abs(p['score']-reference['scores'][p['document_id']]) for p in ranked)
                assert delta==0,'Recheck precision output differs from full run'
                rows.append(dict(query_id=q,repeat=repeat+1,precision=precision,seconds=elapsed,original_seconds=reference['seconds']))
            print(json.dumps(dict(recheck_query=q,repeat=repeat+1)),flush=True)
    report=dict(status='passed',queries=queries,repeats=2,rows=rows,
        mean_seconds={p:float(np.mean([r['seconds'] for r in rows if r['precision']==p])) for p in models},
        per_query_means={q:{p:float(np.mean([r['seconds'] for r in rows if r['precision']==p and r['query_id']==q])) for p in models} for q in queries},
        original_scores_and_orders_reproduced_exactly=True,API_calls=0,
        scope='Selected three slowest FP16 topics, alternating precision order. Diagnostic only; original50-query observations retained. Both models loaded together; no new memory comparison.')
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
