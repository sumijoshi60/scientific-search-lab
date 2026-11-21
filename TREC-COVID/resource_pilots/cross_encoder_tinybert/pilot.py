"""Resource-only cross-encoder pilot: no qrels, sorting, metrics or saved logits."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from datetime import datetime, timezone
from importlib.metadata import version

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODEL_ID='cross-encoder/ms-marco-TinyBERT-L2-v2'
MODEL=HERE/'model'
QUERY_IDS=['1','25','50']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2)+'\n')


def prepare():
    if (HERE/'plan.json').exists(): raise FileExistsError('Refusing to overwrite pilot')
    protected={}
    # Verify and protect all evaluated runs and current UI/source snapshots.
    for folder,manifest in [(ROOT/'results/rocchio','artifact_manifest.json'),
        (ROOT/'results/rocchio_filtered','artifact_manifest.json'),
        (ROOT/'results/bm25_rocchio','artifact_manifest.json'),
        (ROOT/'results/semantic_hybrid','artifact_manifest.json'),
        (ROOT,'results/interface_semantic_hybrid_manifest.json')]:
        for name,h in json.loads((folder/manifest).read_text()).items():
            path=folder/name
            assert sha(path)==h,str(path)
            protected[str(path.relative_to(ROOT.parent))]=h
        protected[str((folder/manifest).relative_to(ROOT.parent))]=sha(folder/manifest)
    # The earlier fixed experiments/SciFact are covered by their established audit.
    sources=['app.py','streamlit_engine.py','semantic_core.py','semantic_encoder.py','bm25_rocchio.py',
             'rocchio.py','rocchio_filtered.py','tfidf_pipeline.py','evaluation_support.py']
    for n in sources: protected['TREC-COVID/'+n]=sha(ROOT/n)
    qs={q['_id']:q['text'] for q in json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())}
    with (ROOT/'results/semantic_hybrid/hybrid/rankings.tsv').open() as f:
        ranks=list(csv.DictReader(f,delimiter='\t'))
    assert len(ranks)==5000
    wanted={r['document_id'] for r in ranks}
    papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        p=json.loads(line)
        if p['_id'] in wanted: papers[p['_id']]=p
    pairs=[dict(query_id=r['query_id'],document_id=r['document_id'],candidate_rank=int(r['rank']),
                query=qs[r['query_id']],paper=(papers[r['document_id']].get('title') or '')+'\n'+(papers[r['document_id']].get('text') or '')) for r in ranks]
    save(HERE/'candidate_pairs.json',pairs)
    save(HERE/'plan.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User requested small cross-encoder selection and runtime/memory check before implementing reranking',
        model_id=MODEL_ID,query_ids=QUERY_IDS,candidates_per_query=100,
        selection='Three query IDs predetermined and spaced across query list; plus 100 longest tokenized pairs among all5000 saved hybrid candidates. No qrels or quality scores used.',
        batch_sizes=[16,32],devices=['cpu','mps if available'],precision='float32',max_pair_tokens=512,
        truncation='only_second: preserve entire query, truncate paper text',
        repeats=3,warmup='Synthetic query/passage, one full batch per worker',
        timing='Per100 pairs includes tokenization, device transfer, forward pass and logits transfer/synchronization; excludes imports, model loading, sample-token statistics and saving.',
        scope='Pilot inference only. Logits discarded after finite/shape checks. No reranked runs, relevance evaluation, new search code or Streamlit changes.',
        protected_sha256=protected,pilot_source_sha256=sha(Path(__file__)),
        candidate_pairs_sha256=sha(HERE/'candidate_pairs.json'),
        raw_inputs_sha256={n:sha(ROOT/n) for n in ['data/raw/corpus.jsonl','data/raw/queries.jsonl']},
        versions={n:version(n) for n in ['torch','transformers','sentence-transformers','numpy','tokenizers','safetensors']}))
    print('Prepared resource-only pilot; prior artifacts verified',flush=True)


def download():
    if MODEL.exists(): raise FileExistsError('Model already downloaded')
    os.environ['HF_HUB_DISABLE_XET']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi().model_info(MODEL_ID)
    assert any(s.rfilename=='model.safetensors' for s in info.siblings)
    snapshot_download(MODEL_ID,revision=info.sha,local_dir=MODEL,
        cache_dir=HERE/'download_cache',allow_patterns=['model.safetensors','config.json','tokenizer.json',
        'tokenizer_config.json','special_tokens_map.json','vocab.txt','README.md'])
    files={p.name:sha(p) for p in sorted(MODEL.iterdir()) if p.is_file()}
    save(HERE/'model_manifest.json',dict(model_id=MODEL_ID,revision=info.sha,files_sha256=files,
        total_file_bytes=sum((MODEL/n).stat().st_size for n in files)))
    print((HERE/'model_manifest.json').read_text(),flush=True)


def bench(device,batch_size):
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    import numpy as np
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    torch.set_num_threads(4);torch.manual_seed(42)
    if device=='mps' and not torch.backends.mps.is_available():
        save(HERE/f'{device}_{batch_size}.json',dict(status='UNAVAILABLE',device=device)); return
    plan=json.loads((HERE/'plan.json').read_text())
    assert sha(Path(__file__))==plan['pilot_source_sha256']
    assert sha(HERE/'candidate_pairs.json')==plan['candidate_pairs_sha256']
    manifest=json.loads((HERE/'model_manifest.json').read_text())
    assert all(sha(MODEL/n)==h for n,h in manifest['files_sha256'].items())
    pairs=json.loads((HERE/'candidate_pairs.json').read_text())
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,attn_implementation='sdpa').eval().to(device)
    if device=='mps': torch.mps.synchronize()
    load_seconds=perf_counter()-start
    # Statistics are outside measured inference; no judgment file is read.
    lengths=[]
    for i in range(0,len(pairs),256):
        group=pairs[i:i+256]
        raw=tokenizer([p['query'] for p in group],[p['paper'] for p in group],
                       truncation=False,return_length=True,verbose=False)
        lengths.extend(raw['length'])
    for p,n in zip(pairs,lengths): p['raw_pair_tokens']=int(n)
    groups={qid:[p for p in pairs if p['query_id']==qid] for qid in QUERY_IDS}
    groups['longest100']=sorted(pairs,key=lambda p:(-p['raw_pair_tokens'],p['query_id'],p['candidate_rank']))[:100]
    assert all(len(g)==100 for g in groups.values())

    def infer(group):
        outputs=[]
        for i in range(0,len(group),batch_size):
            part=group[i:i+batch_size]
            encoded=tokenizer([p['query'] for p in part],[p['paper'] for p in part],
                max_length=512,truncation='only_second',padding=True,return_tensors='pt').to(device)
            with torch.inference_mode():
                result=model(**encoded).logits.detach().cpu().numpy().reshape(-1)
            assert len(result)==len(part) and np.all(np.isfinite(result))
            outputs.extend(result)
        if device=='mps': torch.mps.synchronize()
        assert len(outputs)==len(group)
        # Deliberately discard logits: no ranking, labels or quality evaluation.

    infer([dict(query='What is scientific retrieval?',paper='Scientific retrieval searches publications.')]*batch_size)
    records=[]
    for repeat in range(3):
        names=list(groups)
        names=names[repeat%len(names):]+names[:repeat%len(names)]
        for name in names:
            tick=perf_counter();infer(groups[name]);seconds=perf_counter()-tick
            records.append(dict(group=name,repeat=repeat+1,pairs=100,seconds=seconds))
    normal=[r['seconds'] for r in records if r['group']!='longest100']
    stress=[r['seconds'] for r in records if r['group']=='longest100']
    result=dict(status='PASS',device=device,batch_size=batch_size,precision='float32',
        query_ids=QUERY_IDS,measured_pairs=1200,repeats=3,max_pair_tokens=512,model_load_seconds=load_seconds,
        model_parameters=sum(p.numel() for p in model.parameters()),
        mean_seconds_per100=float(np.mean(normal)),median_seconds_per100=float(np.median(normal)),
        p95_seconds_per100=float(np.quantile(normal,.95)),stress_mean_seconds_per100=float(np.mean(stress)),
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        input_stats=dict(all_pairs=5000,truncated_pairs=sum(n>512 for n in lengths),
            truncation_fraction=float(np.mean(np.array(lengths)>512)),max_raw_pair_tokens=max(lengths),
            selected_pairs=300,selected_truncated_pairs=sum(p['raw_pair_tokens']>512 for q in QUERY_IDS for p in groups[q]),
            raw_pair_token_p50=float(np.median(lengths)),raw_pair_token_p95=float(np.quantile(lengths,.95))),
        all_outputs_finite=True,no_scores_or_rankings_saved=True,records=records)
    if device=='mps':
        result['gpu_tensor_MiB']=torch.mps.current_allocated_memory()/2**20
        result['gpu_driver_MiB']=torch.mps.driver_allocated_memory()/2**20
    save(HERE/f'{device}_{batch_size}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)


def run_all():
    for device in ['cpu','mps']:
        for batch in [16,32]:
            print(f'BENCHMARK {device}, batch{batch}',flush=True)
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--phase','bench','--device',device,'--batch',str(batch)],check=True)
    plan=json.loads((HERE/'plan.json').read_text())
    assert all(sha(ROOT.parent/n)==h for n,h in plan['protected_sha256'].items())
    assert all(sha(ROOT/n)==h for n,h in plan['raw_inputs_sha256'].items())
    assert sha(Path(__file__))==plan['pilot_source_sha256']
    results=[json.loads((HERE/f'{d}_{b}.json').read_text()) for d in ['cpu','mps'] for b in [16,32]]
    save(HERE/'comparison.json',dict(status='COMPLETE',results=results,
        protected_files_unchanged=len(plan['protected_sha256']),resource_check_only=True,
        relevance_evaluation_performed=False,rankings_or_app_changed=False))
    print('COMPLETE: resource pilot only; existing files verified unchanged',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','download','bench','run'],required=True)
    parser.add_argument('--device',choices=['cpu','mps'],default='cpu')
    parser.add_argument('--batch',type=int,choices=[16,32],default=16)
    args=parser.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='download':download()
    elif args.phase=='bench':bench(args.device,args.batch)
    else:run_all()
