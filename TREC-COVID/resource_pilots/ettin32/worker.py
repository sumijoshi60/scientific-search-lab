"""One isolated resource measurement; no qrels or search-quality evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


def system_memory():
    output = subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True)
    raw = output.stdout.strip()
    match = re.search(r'used = ([\d.]+)([KMG])',raw)
    used = float(match[1])*{'K':2**10,'M':2**20,'G':2**30}[match[2]] if match else None
    return dict(swap_raw=raw,swap_used_bytes=used)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','mps'],required=True)
    parser.add_argument('--batch',type=int,choices=[1,4,8],required=True)
    args = parser.parse_args()
    target = HERE/f'{args.device}_batch{args.batch}.json'
    if target.exists():
        raise FileExistsError('Configuration already measured')
    start = perf_counter()
    before = system_memory()
    protocol = json.loads((HERE/'protocol.json').read_text())
    fixture = json.loads((HERE/'candidate_pairs.json').read_text())['queries']
    if list(fixture) != protocol['query_ids']:
        raise ValueError('Only five fixed queries allowed')
    manifest = json.loads((HERE/'model_manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        if hashlib.sha256((HERE/'model'/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Pinned model changed: '+name)
    import torch
    from sentence_transformers import CrossEncoder
    import transformers
    from importlib.metadata import version
    torch.set_num_threads(4)
    torch.manual_seed(42)
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS unavailable')
    if '.venv-ettin32/' not in transformers.__file__:
        raise ValueError('Compatible Transformers must come from isolated overlay')
    import_seconds = perf_counter()-start
    state = dict(peak_rss_bytes=0,observed_mps_current_peak_bytes=0,
                 observed_mps_driver_peak_bytes=0,forward_calls=0)

    def memory(*unused):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != 'darwin':
            rss *= 1024
        state['peak_rss_bytes'] = max(state['peak_rss_bytes'],rss)
        if args.device == 'mps':
            state['observed_mps_current_peak_bytes'] = max(state['observed_mps_current_peak_bytes'],torch.mps.current_allocated_memory())
            state['observed_mps_driver_peak_bytes'] = max(state['observed_mps_driver_peak_bytes'],torch.mps.driver_allocated_memory())
        if rss > protocol['stop_limits']['process_rss_bytes']:
            raise MemoryError('Process memory exceeded pilot budget')
        if state['observed_mps_driver_peak_bytes'] > protocol['stop_limits']['observed_mps_driver_bytes']:
            raise MemoryError('MPS driver allocation exceeded pilot budget')

    tick = perf_counter()
    model = CrossEncoder(str(HERE/'model'),device=args.device,local_files_only=True,
        trust_remote_code=False,activation_fn=torch.nn.Identity(),
        model_kwargs=dict(dtype=torch.float32,attn_implementation='sdpa',use_safetensors=True))
    model.max_seq_length = protocol['max_pair_tokens']
    model.eval()
    if args.device == 'mps':
        torch.mps.synchronize()
    load_seconds = perf_counter()-tick
    memory()

    def after_forward(*unused):
        state['forward_calls'] += 1
        memory()

    hook = model.register_forward_hook(after_forward)

    def predict(query,papers):
        pairs = [(query,p['title']+'\n'+p['text']) for p in papers]
        if args.device == 'mps':
            torch.mps.synchronize()
        tick = perf_counter()
        with torch.inference_mode():
            scores = model.predict(pairs,batch_size=args.batch,show_progress_bar=False,
                                   convert_to_numpy=True,activation_fn=torch.nn.Identity())
        if args.device == 'mps':
            torch.mps.synchronize()
        # Include host conversion, completeness validation and final rank sorting.
        values = [float(v) for v in scores.reshape(-1)]
        import math
        if len(values) != 100 or not all(math.isfinite(v) for v in values):
            raise ValueError('Need 100 finite scores')
        ids = [p['document_id'] for p in papers]
        if len(set(ids)) != 100:
            raise ValueError('Duplicate candidate ID')
        mapping = dict(zip(ids,values))
        ordered = sorted(ids,key=lambda d:(-mapping[d],d))
        seconds = perf_counter()-tick
        memory()
        return dict(seconds=seconds,scores=mapping,ranking_ids=ordered)

    # Two complete warmups; no real query answers are cached or reused.
    warmup = []
    for _ in range(2):
        warmup.append(predict('scientific research on coronavirus',fixture['1']['papers'])['seconds'])
    measurements = []
    for repeat in range(protocol['timed_passes']):
        for q in protocol['query_ids']:
            row = predict(fixture[q]['query'],fixture[q]['papers'])
            row.update(query_id=q,repeat=repeat+1)
            measurements.append(row)
            print(args.device,args.batch,q,repeat+1,round(row['seconds'],3),'seconds',flush=True)
    hook.remove()
    memory()
    result = dict(status='ok',device=args.device,batch_size=args.batch,
        precision='float32',attention='sdpa',max_pair_tokens=model.max_seq_length,
        import_and_verification_seconds=import_seconds,model_load_seconds=load_seconds,
        cold_start_to_ready_seconds=import_seconds+load_seconds+sum(warmup),
        warmup_seconds=warmup,timings=measurements,memory=state,
        system_before=before,system_after=system_memory(),wall_seconds=perf_counter()-start,
        packages={name:version(name) for name in ['torch','transformers','sentence-transformers','huggingface-hub','tokenizers']},
        model_parameters=sum(p.numel() for p in model.parameters()),
        memory_scope='RSS is OS process peak. MPS peaks are observed after forward passes/load, not continuous device high-water marks; driver includes allocator caches. Do not sum RSS and MPS as independent memory.',
        timing_scope='Reranking 100 cached PostgreSQL-sourced title/abstract pairs, tokenization, compute, host conversion and sorting. Excludes BM25 retrieval, database lookup, rank fusion, IPC and browser rendering. No qrels used.')
    target.write_text(json.dumps(result,indent=2)+'\n')
    print('SAVED',target.name,'memory',state,flush=True)


if __name__ == '__main__':
    main()
