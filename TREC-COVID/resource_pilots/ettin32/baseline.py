"""Matched five-input control using the existing unmodified MiniLM route."""
import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from worker import system_memory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','mps'],required=True)
    args = parser.parse_args()
    target = HERE/f'minilm_control_{args.device}.json'
    if target.exists():
        raise FileExistsError('Matched control already measured')
    fixture = json.loads((HERE/'candidate_pairs.json').read_text())['queries']
    before = system_memory()
    tick = perf_counter()
    from quality_cross_encoder import MiniLM
    from importlib.metadata import version
    if version('transformers') != '4.57.6':
        raise ValueError('Original neural environment unexpectedly changed')
    model = MiniLM(args.device,batch_size=16)
    load = perf_counter()-tick
    state = dict(peak_rss_bytes=0,observed_mps_current_peak_bytes=0,observed_mps_driver_peak_bytes=0)

    def memory(*unused):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != 'darwin':
            rss *= 1024
        state['peak_rss_bytes'] = max(state['peak_rss_bytes'],rss)
        if args.device == 'mps':
            state['observed_mps_current_peak_bytes'] = max(state['observed_mps_current_peak_bytes'],model.torch.mps.current_allocated_memory())
            state['observed_mps_driver_peak_bytes'] = max(state['observed_mps_driver_peak_bytes'],model.torch.mps.driver_allocated_memory())
        if max(state['peak_rss_bytes'],state['observed_mps_driver_peak_bytes']) > 2*2**30:
            raise MemoryError('Control exceeded resource budget')

    hook = model.model.register_forward_hook(memory)
    memory()
    warmup = []
    for _ in range(2):
        _,trace = model.rerank('scientific research on coronavirus',fixture['1']['papers'])
        warmup.append(trace['seconds'])
    timings = []
    for repeat in range(2):
        for q,item in fixture.items():
            rows,trace = model.rerank(item['query'],item['papers'])
            if len(rows)!=100 or len({r['document_id'] for r in rows})!=100:
                raise ValueError('Incomplete control candidates')
            timings.append(dict(query_id=q,repeat=repeat+1,seconds=trace['seconds'],
                scores={r['document_id']:r['score'] for r in rows},ranking_ids=[r['document_id'] for r in rows]))
            memory()
            print('MiniLM control',args.device,q,repeat+1,round(trace['seconds'],3),flush=True)
    hook.remove()
    target.write_text(json.dumps(dict(status='ok',model='Existing MiniLM-L6-v2',device=args.device,
        batch_size=16,precision='float32',max_pair_tokens=512,load_including_import_seconds=load,
        warmup_seconds=warmup,timings=timings,memory=state,system_before=before,
        system_after=system_memory(),transformers_version=version('transformers'),
        timing_scope='Existing optimized reranking-only route on same five 100-paper inputs, including tokenization, host conversion and sorting. Separate serial run; current production batch16 and exact-text dedup preserved.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
