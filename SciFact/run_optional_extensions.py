"""Frozen development-only SciFact extension comparison; no fitting on judgments."""
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from extension_methods import ROOT,WORKSPACE,TREC,OUT,load_lexical,bm25_feedback,rows_from_pairs,verify_sources
from semantic_core import sha,dense_rank,rrf

def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')

def queries():
    return [json.loads(s) for s in (OUT/'queries.jsonl').read_text().splitlines()]

def snapshot():
    found={}
    for base in [ROOT,TREC,WORKSPACE/'Country Search']:
        if not base.exists():continue
        for folder,dirs,files in os.walk(base):
            dirs[:]=[d for d in dirs if not d.startswith(('.venv','.git','.cache','__pycache__')) and Path(folder)/d!=OUT]
            for name in files:
                path=Path(folder)/name
                if name=='.DS_Store' or path.is_symlink():continue
                found[str(path.relative_to(WORKSPACE))]=sha(path)
    return found

def initialize():
    if OUT.exists():raise ValueError('Refuse to overwrite an extension experiment')
    import pyarrow.parquet as pq
    protected=snapshot()
    qs=[json.loads(s) for s in (ROOT/'results/runs/scifact_tfidf_baseline_dev/queries.jsonl').read_text().splitlines()]
    split=json.loads((ROOT/'results/draft_split/split_ids.json').read_text())
    ids={q['query_id'] for q in qs}
    assert len(qs)==len(ids)==619 and ids==set(split['development'])
    assert not ids.intersection(split['final']+split['set_aside'])
    # Use the original saved-model input digests, without opening reserved query text.
    spec=json.loads((ROOT/'results/experiments/baseline_control/summary.json').read_text())
    paths=dict(corpus=ROOT/'data/raw/corpus.parquet',queries=ROOT/'results/runs/scifact_tfidf_baseline_dev/queries.jsonl',development_qrels=ROOT/'data/raw/qrels/train.tsv',split=ROOT/'results/draft_split/split_ids.json')
    for key,value in spec['source_hashes'].items():
        assert sha(paths[key])==value,(key,'input changed')
    corpus=pq.read_table(ROOT/'data/raw/corpus.parquet',columns=['_id','title','text']).to_pylist()
    assert len(corpus)==len({d['_id'] for d in corpus})==5183
    assert all(isinstance(d[k],str) and d[k] for d in corpus for k in ['_id','title','text'])
    OUT.mkdir()
    save(OUT/'preserved_before.json',protected)
    (OUT/'queries.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in qs))
    (OUT/'corpus.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in corpus))
    save(OUT/'document_ids.json',[d['_id'] for d in corpus])
    (OUT/'stop_words.json').write_bytes((TREC/'results/bm25_rocchio/stop_words.json').read_bytes())
    sources=[ROOT/n for n in ['extension_methods.py','search_extensions.py','run_optional_extensions.py','test_optional_extensions.py','experiment_models.py','evaluate.py']]
    sources += [TREC/n for n in ['bm25_rocchio.py','semantic_core.py','semantic_encoder.py','tinybert_reranker.py','exploratory_models.py','tfidf_pipeline.py']]
    save(OUT/'protocol.json',dict(query_count=619,corpus_count=5183,split='development only',
        reserved_queries_scored=0,feedback=dict(top_papers=5,new_terms=20,beta=.2),
        hybrid=dict(lexical='original BM25',semantic='static-retrieval-mrl-en-v1',candidates_each=1000,rrf_k=60,output=100),
        reranker=dict(model='ms-marco-TinyBERT-L-2-v2',candidates=100,batch_size=16,device='cpu',max_pair_tokens=512),
        source_sha256={str(p.relative_to(WORKSPACE)):sha(p) for p in sources},
        input_sha256={str(p.relative_to(WORKSPACE)):sha(p) for p in [ROOT/'data/raw/corpus.parquet',ROOT/'data/raw/qrels/train.tsv',ROOT/'results/draft_split/split_ids.json',OUT/'queries.jsonl',OUT/'corpus.jsonl',OUT/'stop_words.json']},
        limitation='Exploratory development comparison. These queries were already used in earlier experiments. Pretrained checkpoint exposure cannot be excluded. No final/set-aside query scoring or new hyperparameter sweep.'))
    print('Frozen protocol and preservation snapshot:',len(protected),'files',flush=True)

def write_run(name,runs,times,traces=None):
    folder=OUT/name;folder.mkdir(exist_ok=True)
    with (folder/'rankings.tsv').open('w') as f:
        writer=csv.writer(f,delimiter='\t');writer.writerow(['query_id','document_id','rank','score'])
        for q in queries():
            qid=q['query_id'];pairs=runs[qid]
            assert len(pairs)<=100 and len({d for d,s in pairs})==len(pairs)
            for rank,(doc,score) in enumerate(pairs,1):
                assert math.isfinite(score)
                writer.writerow([qid,doc,rank,repr(float(score))])
    save(folder/'timings_ms.json',times)
    if traces is not None:save(folder/'traces.json',traces)
    assert read_run(name)=={q:[(d,float(s)) for d,s in pairs] for q,pairs in runs.items()}

def read_run(name):
    result={q['query_id']:[] for q in queries()}
    with (OUT/name/'rankings.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            assert int(row['rank'])==len(result[row['query_id']])+1
            result[row['query_id']].append((row['document_id'],float(row['score'])))
    return result

def lexical():
    qs=queries();base=load_lexical('baseline_control');bm=load_lexical('bm25');improved=load_lexical('tfidf_log_stemming')
    models={'baseline_control':base,'tfidf_log_stemming':improved,'bm25':bm}
    runs={n:{} for n in [*models,'bm25_feedback']};times={n:{} for n in runs};traces={};candidates={};candidate_times={}
    for i,q in enumerate(qs):
        qid=q['query_id'];text=q['text']
        for name in list(models)[i%3:]+list(models)[:i%3]:
            start=perf_counter();rows=models[name].search(text,100);times[name][qid]=(perf_counter()-start)*1000
            runs[name][qid]=[(r['document_id'],r['score']) for r in rows]
        start=perf_counter();rows,trace=bm25_feedback(bm,base,text);times['bm25_feedback'][qid]=(perf_counter()-start)*1000
        runs['bm25_feedback'][qid]=[(r['document_id'],r['score']) for r in rows];traces[qid]=trace
        start=perf_counter();rows=bm.search(text,1000);candidate_times[qid]=(perf_counter()-start)*1000
        candidates[qid]=[(r['document_id'],r['score']) for r in rows]
        if (i+1)%100==0:print('Lexical',i+1,'/619',flush=True)
    for name in models:
        original={q['query_id']:[] for q in qs}
        with (ROOT/'results/experiments'/name/'rankings.tsv').open() as f:
            for row in csv.DictReader(f,delimiter='\t'):original[row['query_id']].append((row['document_id'],float(row['score'])))
        assert original.keys()==runs[name].keys()
        for qid in original:
            assert [d for d,s in original[qid]]==[d for d,s in runs[name][qid]],(name,qid)
            assert np.allclose([s for d,s in original[qid]],[s for d,s in runs[name][qid]],rtol=1e-12,atol=1e-12)
    del base,bm,improved,models;gc.collect()
    base=load_lexical('baseline_control');bm=load_lexical('bm25')
    for q in qs:
        rows,_=bm25_feedback(bm,base,q['text'])
        assert [(r['document_id'],r['score']) for r in rows]==runs['bm25_feedback'][q['query_id']]
    for name in runs:write_run(name,runs[name],times[name],traces if name=='bm25_feedback' else None)
    save(OUT/'bm25_candidates.json',candidates);save(OUT/'bm25_candidate_times.json',candidate_times)
    print('Controls reproduce historical rankings; all 619 feedback rankings reproduce after reload.',flush=True)

def dense():
    from semantic_encoder import Encoder
    encoder=Encoder();docs=[json.loads(s) for s in (OUT/'corpus.jsonl').read_text().splitlines()]
    start=perf_counter();matrix,lengths=encoder.encode([d['title']+'\n'+d['text'] for d in docs]);build=perf_counter()-start
    norms=np.linalg.norm(matrix,axis=1);assert np.allclose(norms,1,atol=2e-5)
    np.save(OUT/'document_embeddings.npy',matrix)
    check,_=encoder.encode([d['title']+'\n'+d['text'] for d in docs[:64]])
    assert np.allclose(check,matrix[:64],atol=1e-6)
    save(OUT/'dense_index.json',dict(shape=list(matrix.shape),bytes=matrix.nbytes,build_seconds=build,
         artifact_sha256={n:sha(OUT/n) for n in ['document_embeddings.npy','document_ids.json','corpus.jsonl']},
         model_manifest=json.loads((TREC/'data/semantic_static_retrieval/manifest.json').read_text()),max_document_tokens=max(lengths)))
    ids=[d['_id'] for d in docs];runs={};times={};candidates={}
    for i,q in enumerate(queries()):
        start=perf_counter();v,_=encoder.encode([q['text']],query=True);pairs=dense_rank(matrix,v[0],ids,1000)
        times[q['query_id']]=(perf_counter()-start)*1000;candidates[q['query_id']]=pairs;runs[q['query_id']]=pairs[:100]
        if (i+1)%100==0:print('Semantic',i+1,'/619',flush=True)
    del encoder,matrix;gc.collect();encoder=Encoder();matrix=np.load(OUT/'document_embeddings.npy',mmap_mode='r')
    for q in queries():
        v,_=encoder.encode([q['text']],query=True)
        assert dense_rank(matrix,v[0],ids,1000)==candidates[q['query_id']]
    write_run('semantic',runs,times);save(OUT/'semantic_candidates.json',candidates)
    print('Dense corpus and all 619 query rankings reproduce after reload.',flush=True)

def fusion():
    bm=json.loads((OUT/'bm25_candidates.json').read_text());sem=json.loads((OUT/'semantic_candidates.json').read_text())
    bt=json.loads((OUT/'bm25_candidate_times.json').read_text());st=json.loads((OUT/'semantic/timings_ms.json').read_text())
    runs={};times={}
    for q in queries():
        qid=q['query_id'];start=perf_counter()
        runs[qid]=rrf([[d for d,s in bm[qid]],[d for d,s in sem[qid]]],k=60,top_k=100)
        times[qid]=bt[qid]+st[qid]+(perf_counter()-start)*1000
    write_run('hybrid',runs,times)

def neural():
    from tinybert_reranker import TinyBERTReranker
    reranker=TinyBERTReranker();hybrid=read_run('hybrid');papers={d['_id']:d for d in map(json.loads,(OUT/'corpus.jsonl').read_text().splitlines())}
    ht=json.loads((OUT/'hybrid/timings_ms.json').read_text());runs={};times={};traces={}
    for i,q in enumerate(queries()):
        qid=q['query_id'];rows,trace=reranker.rerank(q['text'],rows_from_pairs(hybrid[qid],papers))
        runs[qid]=[(r['document_id'],r['score']) for r in rows];traces[qid]=trace;times[qid]=ht[qid]+trace['latency_ms']
        assert {d for d,s in runs[qid]}=={d for d,s in hybrid[qid]}
        if (i+1)%25==0:print('TinyBERT',i+1,'/619',flush=True)
    write_run('tinybert',runs,times,traces)
    del reranker;gc.collect();reranker=TinyBERTReranker()
    for i,q in enumerate(queries()):
        qid=q['query_id'];rows,_=reranker.rerank(q['text'],rows_from_pairs(hybrid[qid],papers))
        assert [(r['document_id'],r['score']) for r in rows]==runs[qid]
        if (i+1)%100==0:print('TinyBERT reload verification',i+1,'/619',flush=True)
    save(OUT/'reproducibility.json',dict(queries=619,controls_match_historical=True,feedback_reload_exact=True,dense_reload_exact=True,tinybert_reload_exact=True,candidate_set_preserved=True))

def evaluate():
    from collections import defaultdict
    from evaluate import library_metrics
    from run_experiments import judgment_clusters,bootstrap_intervals
    qs=queries();qids=[q['query_id'] for q in qs];judgments=defaultdict(dict)
    with (ROOT/'data/raw/qrels/train.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if row['query-id'] in qids:judgments[row['query-id']][row['corpus-id']]=int(row['score'])
    assert set(judgments)==set(qids)
    names=['baseline_control','tfidf_log_stemming','bm25','bm25_feedback','semantic','hybrid','tinybert']
    allmetrics={};summary={}
    valid=set(json.loads((OUT/'document_ids.json').read_text()))
    for name in names:
        run=read_run(name);assert all(d in valid for pairs in run.values() for d,s in pairs)
        metrics,means=library_metrics(judgments,{q:[d for d,s in pairs] for q,pairs in run.items()});allmetrics[name]=metrics
        times=list(json.loads((OUT/name/'timings_ms.json').read_text()).values())
        summary[name]=dict(metrics={('MRR@10' if k=='RR@10' else k):v for k,v in means.items()},latency_ms=dict(mean=float(np.mean(times)),median=float(np.median(times)),p95=float(np.quantile(times,.95))))
        save(OUT/name/'per_query.json',metrics);save(OUT/name/'summary.json',summary[name])
        if name in names[:3]:
            old=json.loads((ROOT/'results/experiments'/name/'summary.json').read_text())['metrics']
            assert all(math.isclose(v,old[k],abs_tol=1e-12) for k,v in summary[name]['metrics'].items())
    assert all(allmetrics['tinybert'][q]['Recall@100']==allmetrics['hybrid'][q]['Recall@100'] for q in qids)
    groups=judgment_clusters(qs,judgments);comparisons={}
    pairs=[('bm25_feedback','bm25'),('hybrid','bm25'),('tinybert','hybrid')]+[(n,'tfidf_log_stemming') for n in ['bm25_feedback','hybrid','tinybert']]
    for new,old in pairs:
        result={}
        for label in ['nDCG@10','Recall@100','RR@10']:
            delta=np.array([allmetrics[new][q][label]-allmetrics[old][q][label] for q in qids])
            result[label]=dict(mean_delta=float(delta.mean()),wins=int((delta>1e-12).sum()),ties=int((np.abs(delta)<=1e-12).sum()),regressions=int((delta< -1e-12).sum()),**bootstrap_intervals(delta,groups))
        comparisons[new+'_vs_'+old]=result
    examples={}
    for new,old in [('bm25_feedback','bm25'),('hybrid','bm25'),('tinybert','hybrid')]:
        delta={q:allmetrics[new][q]['nDCG@10']-allmetrics[old][q]['nDCG@10'] for q in qids}
        chosen=[max(qids,key=delta.get),min(qids,key=delta.get)]
        runs={n:read_run(n) for n in [new,old]};texts={q['query_id']:q['text'] for q in qs}
        examples[new]=[dict(query_id=q,text=texts[q],nDCG_delta=delta[q],relevant=judgments[q],rankings={n:[dict(document_id=d,rank=i,relevance=judgments[q].get(d,0)) for i,(d,s) in enumerate(runs[n][q][:10],1)] for n in [old,new]},relevant_positions={n:{d:next((i for i,(key,s) in enumerate(runs[n][q],1) if key==d),None) for d in judgments[q]} for n in [old,new]}) for q in chosen]
    save(OUT/'summary.json',summary);save(OUT/'comparisons.json',comparisons);save(OUT/'examples.json',examples)
    before=json.loads((OUT/'preserved_before.json').read_text())
    changed=[n for n,h in before.items() if not (WORKSPACE/n).is_file() or sha(WORKSPACE/n)!=h]
    assert not changed,changed
    save(OUT/'preservation_check.json',dict(existing_files_checked=len(before),changed_existing_files=changed,reserved_queries_scored=0))
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=['init','lexical','dense','fusion','neural','evaluate','query']);p.add_argument('--query');p.add_argument('--output');a=p.parse_args()
    if a.phase=='init':initialize();return
    verify_sources()
    if a.phase=='query':
        from extension_methods import semantic_live
        save(Path(a.output),dict(rankings=semantic_live(a.query)));return
    globals()[a.phase]()

if __name__=='__main__':main()
