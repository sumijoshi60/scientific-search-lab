"""One fixed longer-context resource trial; never reads relevance judgments."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from passages import split_abstract,pair_length,aggregate


def swap():
    result = subprocess.run(['sysctl','-n','vm.swapusage'],capture_output=True,text=True)
    raw = result.stdout.strip()
    m = re.search(r'used = ([\d.]+)([KMG])',raw)
    return dict(raw=raw,used_bytes=float(m[1])*{'K':2**10,'M':2**20,'G':2**30}[m[2]] if m else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration',choices=['baseline512','whole1024','passages512'],required=True)
    args = parser.parse_args()
    target = HERE/f'{args.configuration}.json'
    if target.exists():raise FileExistsError('Configuration already measured')
    protocol = json.loads((HERE/'protocol.json').read_text())
    config = protocol['configurations'][args.configuration]
    fixture = json.loads((HERE/'candidate_pairs.json').read_text())['queries']
    if list(fixture)!=protocol['query_ids']:raise ValueError('Wrong fixed query set')
    before = swap()
    tick = perf_counter()
    from ettin_reranker import EttinReranker
    ranker = EttinReranker()
    model = ranker.model
    model.max_seq_length = config['pair_cap']
    load_seconds = perf_counter()-tick
    tokenizer = model.tokenizer
    shapes = dict(max_padded_pair_tokens=0,forward_calls=0)

    def observe(module,inputs):
        features = inputs[0]
        width = int(features['input_ids'].shape[-1])
        if width>config['pair_cap']:raise ValueError('Unexpected forward length')
        shapes['max_padded_pair_tokens'] = max(shapes['max_padded_pair_tokens'],width)
        shapes['forward_calls'] += 1

    hook = model.register_forward_pre_hook(observe)
    audit = {}
    for q,item in fixture.items():
        audit[q] = {p['document_id']:dict(full_pair_tokens=pair_length(tokenizer,item['query'],p['title']+'\n'+p['text']))
                    for p in item['papers']}

    def score(query,papers):
        ranker.torch.mps.synchronize()
        tick = perf_counter()
        ids = [p['document_id'] for p in papers]
        pairs = []
        owners = []
        plans = {}
        for paper in papers:
            if config['mode']=='passages':
                chunks = split_abstract(tokenizer,query,paper['title'],paper['text'],
                    cap=config['pair_cap'],overlap=config['overlap_abstract_tokens'],
                    margin=config['token_budget_margin'])
            else:
                chunks = [dict(text=paper['title']+'\n'+paper['text'],start=0,end=len(paper['text']))]
            plans[paper['document_id']] = [dict(start=c['start'],end=c['end']) for c in chunks]
            for chunk in chunks:
                pairs.append((query,chunk['text']))
                owners.append(paper['document_id'])
        if len(pairs)>protocol['common']['max_pairs_per_query']:
            raise ValueError('Passage workload exceeds pilot budget; no papers skipped')
        with ranker.torch.inference_mode():
            values = model.predict(pairs,batch_size=config['batch_size'],show_progress_bar=False,
                convert_to_numpy=True,activation_fn=ranker.torch.nn.Identity()).reshape(-1)
        ranker.torch.mps.synchronize()
        ordered,scores = aggregate(ids,owners,values)
        seconds = perf_counter()-tick
        ranker._memory()
        return dict(seconds=seconds,ranking_ids=ordered,scores=scores,pairs=len(pairs),
                    documents_with_multiple_passages=sum(len(c)>1 for c in plans.values()),
                    max_passages_per_document=max(map(len,plans.values())),passage_spans=plans)

    warmup = [score('scientific research on coronavirus',fixture['1']['papers'])['seconds']
              for _ in range(protocol['common']['warmup_passes'])]
    measurements = []
    for repeat in range(protocol['common']['timed_passes']):
        for q,item in fixture.items():
            result = score(item['query'],item['papers'])
            result.update(query_id=q,repeat=repeat+1)
            measurements.append(result)
            print(args.configuration,q,repeat+1,round(result['seconds'],3),'seconds',result['pairs'],'pairs',flush=True)
    hook.remove()
    report = dict(configuration=args.configuration,parameters=config,queries=protocol['query_ids'],
        model_load_including_import_seconds=load_seconds,warmup_seconds=warmup,
        cold_ready_seconds=load_seconds+sum(warmup),timings=measurements,
        memory=ranker.memory,observed_shapes=shapes,input_audit=audit,
        system_swap_before=before,system_swap_after=swap(),
        quality_metrics_calculated=False,full_evaluation_run=False,
        timing_scope=protocol['latency_scope'])
    target.write_text(json.dumps(report,indent=2)+'\n')
    print('SAVED',args.configuration,ranker.memory,shapes,flush=True)


if __name__=='__main__':main()
