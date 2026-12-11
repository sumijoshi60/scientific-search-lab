"""Counterbalanced warm timing confirmation; no changes to the live engine."""
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_minilm_batches import OUT,fixtures,write,sha
from quality_cross_encoder import MiniLM


def main():
    target=OUT/'counterbalanced_confirmation.json'
    if target.exists():raise FileExistsError('Confirmation already measured')
    data=fixtures();model=MiniLM(device='mps',batch_size=16);rows=[]
    protocol=json.loads((OUT/'protocol.json').read_text())
    if any(not (OUT/f'batch{b}.json').exists() for b in [8,16,32]):raise ValueError('Main benchmark incomplete')
    for b in [8,16,32]:
        model.batch_size=b
        for q in ['1','25']:model.rerank(data[q]['query'],data[q]['papers'])
    queries=['1','12','25','38','50','17'];orders=list(itertools.permutations([8,16,32]))
    for repeat in range(2):
        for index,q in enumerate(queries):
            order=orders[(index+repeat*3)%6]
            for batch in order:
                model.batch_size=batch;model.torch.mps.synchronize();tick=perf_counter()
                ranked,_=model.rerank(data[q]['query'],data[q]['papers']);model.torch.mps.synchronize()
                rows.append(dict(repeat=repeat+1,query_id=q,batch_size=batch,order=list(order),
                    seconds=perf_counter()-tick,ranking_ids=[p['document_id'] for p in ranked],
                    scores={p['document_id']:p['score'] for p in ranked}))
            write(target,dict(status='running',rows=rows))
            print(json.dumps(dict(confirmation_group=len(rows)//3,total_groups=12,query=q,repeat=repeat+1)),flush=True)
    summary={}
    for batch in [8,16,32]:
        selected=[r for r in rows if r['batch_size']==batch];times=np.asarray([r['seconds'] for r in selected]);changes=0;delta=0.
        for r in selected:
            ref=next(a for a in rows if a['batch_size']==16 and a['query_id']==r['query_id'] and a['repeat']==r['repeat'])
            changes+=r['ranking_ids']!=ref['ranking_ids']
            delta=max(delta,max(abs(v-ref['scores'][d]) for d,v in r['scores'].items()))
        summary[str(batch)]=dict(mean_seconds=float(times.mean()),median_seconds=float(np.median(times)),
            order_mismatches_vs16=changes,max_score_delta_vs16=delta,measured_requests=len(selected))
    manifest=json.loads((OUT/'protected_before.json').read_text())
    assert all(sha(Path(p))==h for p,h in manifest.items())
    result=dict(status='complete',queries=6,repeats=2,rows=rows,summary=summary,paid_calls=0,
        design='All six size orders, each used twice. Single warmed model; batch_size attribute only. Each size appears equally often in each order position. Separate from fresh-process memory measurements.',
        production_unchanged=True)
    write(target,result);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
