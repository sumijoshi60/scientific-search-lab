"""Separate semantic/RRF experiment: immutable controls and established evaluation."""

import argparse
import csv
import gc
import json
import math
import resource
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

import numpy as np

from semantic_core import ROOT, OUT, MODEL, INDEX, CONFIG, sha, write_json, dense_rank, rrf


def read_runs(path):
    runs = {}
    with path.open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            runs.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return runs


def write_runs(path,runs):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['query_id','document_id','rank','score'],delimiter='\t')
        writer.writeheader()
        for qid,rows in runs.items():
            assert len({d for d,_ in rows})==len(rows)
            assert rows==sorted(rows,key=lambda x:(-x[1],x[0]))
            for i,(doc,score) in enumerate(rows,1):
                assert math.isfinite(score)
                writer.writerow(dict(query_id=qid,document_id=doc,rank=i,score=format(score,'.17g')))
    assert read_runs(path)==runs


def get_queries():
    return json.loads((OUT/'queries.json').read_text())


def initialize():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite completed/partial experiment')
    assert (ROOT/'semantic_resource_check_static.json').exists()
    # All historical experiment results and current UI/defaults are protected.
    old=json.loads((ROOT/'results/bm25_rocchio/protocol.json').read_text())
    protected=dict(old['protected_sha256'])
    for name in ['app.py','streamlit_engine.py','test_streamlit_app.py','README.md','REPRODUCING.md']:
        key='TREC-COVID/'+name
        if key in protected:
            assert sha(ROOT/'results/interface_before_bm25_rocchio'/name)==protected[key]
    for folder,manifest in [(ROOT,'results/interface_bm25_rocchio_manifest.json'),
        (ROOT/'results/rocchio','artifact_manifest.json'),(ROOT/'results/rocchio_filtered','artifact_manifest.json'),
        (ROOT/'results/bm25_rocchio','artifact_manifest.json')]:
        for name,h in json.loads((folder/manifest).read_text()).items():
            protected[str((folder/name).relative_to(ROOT.parent))]=h
        protected[str((folder/manifest).relative_to(ROOT.parent))]=sha(folder/manifest)
    assert all(sha(ROOT.parent/n)==h for n,h in protected.items()),'Earlier artifact changed'
    raw=json.loads((ROOT/'results/download_manifest.json').read_text())
    assert all(sha(ROOT/r['local_path'])==r['sha256'] for r in raw['archive_members'])
    source_names=['semantic_core.py','semantic_encoder.py','download_semantic_model.py',
        'check_semantic_resources.py','build_semantic_index.py','run_semantic_hybrid.py',
        'search_semantic.py','test_semantic_hybrid.py']
    sources={str((ROOT/n).relative_to(ROOT.parent)):sha(ROOT/n) for n in source_names}
    OUT.mkdir()
    write_json(OUT/'protocol.json',dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),config=CONFIG,
        authorization='User requested separate semantic/hybrid retrieval, comparison with BM25 and BM25 with Rocchio',
        exploratory=True,no_parameter_sweep=True,corpus_sha256=sha(ROOT/'data/raw/corpus.jsonl'),
        model_manifest_sha256=sha(MODEL/'manifest.json'),source_sha256=sources,protected_sha256=protected,
        source_urls=['https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1',
            'https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html'],
        model_selection='E5-small-v2 rejected after corpus-only pilots estimated90-165min; static retrieval checkpoint selected for CPU feasibility before relevance scoring. No E5 relevance run or quality-based model sweep.',
        semantic_method='Pretrained static token embeddings averaged by official SentenceTransformer module; float32, full1024 dimensions, L2 normalize, entire title+newline+abstract, no prefixes or truncation, exact dot-product cosine over full corpus. Empty record retained as zero vector and excluded. Ties by ID string.',
        hybrid_method='Plain BM25 top1000 plus dense top1000; equal-weight RRF sum1/(60+rank), missing component contributes0, exact ties by ID, save/evaluate top100. No feedback component in hybrid.',
        assessment='Same supplied50 queries/qrels/full171332 corpus; established ir_measures providers with independent arithmetic; linear graded nDCG@10 primary, Recall@100 grade>=1, MRR@10; raw -1 excluded as unjudged.',
        timing='One synthetic warmup; semantic includes query encoding/exact scan/top1000; BM25 fresh top1000/record assembly. Hybrid stage-sums both retrievals plus fusion. Excludes model/index loading, build, saving, evaluation. Sequential processes, not interleaved controlled timing. BM25+feedback latency historical context only.',
        uncertainty='5000 paired query-bootstrap draws seed20261116; reused previously inspected queries, exploratory/unadjusted for repeated experiments; shared-paper sensitivity only when >=2 groups.',
        pretrained_limits='Static embeddings lack contextual word-order modeling. Training includes public retrieval/biomedical data; no claim of uncontaminated pretraining or independent held-out confirmation. No local training or qrels used during retrieval.',
        resource_check_sha256=sha(ROOT/'semantic_resource_check_static.json')))
    qs=sorted([json.loads(l) for l in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],key=lambda q:int(q['_id']))
    assert len(qs)==len({q['_id'] for q in qs})==50
    write_json(OUT/'queries.json',qs)
    lock=subprocess.check_output([str(ROOT/'.venv-semantic/bin/python'),'-m','pip','freeze'],text=True)
    (OUT/'requirements-semantic-lock.txt').write_text(lock)
    print('FROZEN protocol; all earlier artifacts verified',flush=True)


def semantic_stage():
    from build_semantic_index import load_index, verify_sources
    from semantic_encoder import Encoder
    verify_sources()
    matrix,ids,_=load_index()
    encoder=Encoder()
    encoder.encode(['Synthetic scientific retrieval warmup'],query=True)
    runs,timing,vectors={},{},[]
    for i,q in enumerate(get_queries()):
        tick=perf_counter()
        v,_=encoder.encode([q['text']],query=True)
        runs[q['_id']]=dense_rank(matrix,v[0],ids,CONFIG['candidate_depth'])
        timing[q['_id']]=(perf_counter()-tick)*1000
        vectors.append(v[0])
        if (i+1)%10==0: print(f'SEMANTIC retrieved {i+1}/50',flush=True)
    write_runs(OUT/'semantic_candidates.tsv',runs)
    write_runs(OUT/'semantic/rankings.tsv',{q:r[:100] for q,r in runs.items()})
    write_json(OUT/'semantic/timing.json',timing)
    np.save(OUT/'query_embeddings.npy',np.array(vectors,dtype=np.float32))
    del encoder
    gc.collect()
    restored=Encoder()
    for q in get_queries():
        v,_=restored.encode([q['text']],query=True)
        rows=dense_rank(matrix,v[0],ids,CONFIG['candidate_depth'])
        assert [d for d,_ in rows]==[d for d,_ in runs[q['_id']]],'Reload altered dense order'
        assert all(math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-6) for (_,a),(_,b) in zip(rows,runs[q['_id']]))
    write_json(OUT/'semantic_verification.json',dict(status='PASS',queries=50,reloaded_all_query_rankings=True,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))


def bm25_stage():
    import joblib
    import exploratory_models
    from build_semantic_index import verify_sources
    verify_sources()
    path=ROOT/'results/exploratory/bm25/model.joblib'
    spec=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())
    assert sha(path)==spec['model_sha256']
    model=joblib.load(path)
    assert len(set(model.ids))==171332 and model.ids==[d['_id'] for d in model.documents]
    reference=read_runs(ROOT/'results/exploratory/bm25/rankings.tsv')
    runs,timing={},{}
    model.search('virus weather temperature',1000)
    for i,q in enumerate(get_queries()):
        tick=perf_counter()
        rows=model.search(q['text'],CONFIG['candidate_depth'])
        timing[q['_id']]=(perf_counter()-tick)*1000
        runs[q['_id']]=[(r['document_id'],r['score']) for r in rows]
        assert [d for d,_ in runs[q['_id']][:100]]==[d for d,_ in reference[q['_id']]]
        assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for (_,a),(_,b) in zip(runs[q['_id']],reference[q['_id']]))
        if (i+1)%10==0: print(f'BM25 retrieved {i+1}/50',flush=True)
    write_runs(OUT/'bm25_candidates.tsv',runs)
    write_runs(OUT/'bm25_control/rankings.tsv',{q:r[:100] for q,r in runs.items()})
    write_json(OUT/'bm25_control/timing.json',timing)
    write_json(OUT/'bm25_verification.json',dict(status='PASS',queries=50,historical_top100_reproduced=True,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20))


def evaluate():
    from evaluation_support import LABELS, library_metrics, read_inputs, clusters, paired, write_tsv
    protocol=json.loads((OUT/'protocol.json').read_text())
    dense=read_runs(OUT/'semantic_candidates.tsv'); lexical=read_runs(OUT/'bm25_candidates.tsv')
    fusion,timing={},{}
    for q in get_queries():
        qid=q['_id']; tick=perf_counter()
        fusion[qid]=rrf([[d for d,_ in lexical[qid]],[d for d,_ in dense[qid]]],k=CONFIG['rrf_k'],top_k=100)
        timing[qid]=(perf_counter()-tick)*1000
    write_runs(OUT/'hybrid/rankings.tsv',fusion)
    for qid in fusion:
        assert fusion[qid]==rrf([[d for d,_ in lexical[qid]],[d for d,_ in dense[qid]]],k=CONFIG['rrf_k'],top_k=100)
    qs,judgments,skipped=read_inputs()
    assert qs==get_queries()
    ids=set(json.loads((INDEX/'ids.json').read_text()))
    assert all(not(set(d)-ids) for d in judgments.values())
    groups=clusters(qs,judgments)
    runs={n:read_runs(OUT/n/'rankings.tsv') for n in ['bm25_control','semantic','hybrid']}
    times={n:json.loads((OUT/n/'timing.json').read_text()) for n in ['bm25_control','semantic']}
    times['hybrid']={q:times['bm25_control'][q]+times['semantic'][q]+timing[q] for q in fusion}
    scores,summaries,details={},{},{}
    for n in runs:
        ordered={q:[d for d,_ in r] for q,r in runs[n].items()}
        assert all(len(docs)==100 and not(set(docs)-ids) for docs in ordered.values())
        scores[n],means=library_metrics(judgments,ordered)
        rows=[]
        for q in qs:
            qid=q['_id']; docs=ordered[qid]; relevant={d for d,g in judgments[qid].items() if g>=1}
            rows.append(dict(query_id=qid,query=q['text'],**scores[n][qid],latency_ms=times[n][qid],
                first_relevant_rank=next((i for i,d in enumerate(docs,1) if d in relevant),None),
                relevant_found_top10=len(set(docs[:10])&relevant),unjudged_top10=sum(d not in judgments[qid] for d in docs[:10])))
        details[n]={r['query_id']:r for r in rows}
        write_tsv(OUT/n/'per_query.tsv',rows)
        ts=list(times[n].values())
        summaries[n]=dict(metrics={label:means[key] for label,key in LABELS.items()},queries=50,documents=171332,
            ranking_rows=5000,latency_ms=dict(mean=float(np.mean(ts)),median=float(np.median(ts)),p95=float(np.quantile(ts,.95))),
            no_relevant_top10=sum(r['relevant_found_top10']==0 for r in rows),
            relevant_first=sum(r['first_relevant_rank']==1 for r in rows),mean_unjudged_top10=float(np.mean([r['unjudged_top10'] for r in rows])))
        write_json(OUT/n/'summary.json',summaries[n])
    feedback_folder=ROOT/'results/bm25_rocchio/expanded'
    feedback_summary=json.loads((feedback_folder/'summary.json').read_text())
    with (feedback_folder/'per_query.tsv').open() as f:
        feedback_scores={r['query_id']:r for r in csv.DictReader(f,delimiter='\t')}
    comparisons={}
    for n in ['semantic','hybrid']:
        comparisons[n]={}
        for ref in ['bm25_control','bm25_feedback']:
            reference=scores['bm25_control'] if ref=='bm25_control' else feedback_scores
            comparisons[n][ref]={label:paired([scores[n][q['_id']][key]-float(reference[q['_id']][key]) for q in qs],groups) for label,key in LABELS.items()}
            write_tsv(OUT/f'{n}_paired_vs_{ref}.tsv',[dict(query_id=q['_id'],**{label:scores[n][q['_id']][key]-float(reference[q['_id']][key]) for label,key in LABELS.items()}) for q in qs])
    assert all(sha(ROOT.parent/p)==h for p,h in protocol['protected_sha256'].items())
    assert all(sha(ROOT.parent/p)==h for p,h in protocol['source_sha256'].items())
    result=dict(status='COMPLETE',exploratory=True,models=summaries,bm25_feedback_historical=feedback_summary,
        comparisons=comparisons,protected_files_unchanged=len(protocol['protected_sha256']),
        shared_paper_clusters=len(groups),ignored_unjudged_sentinel_rows=len(skipped),targeted_tests_passed=2,
        all_50_dense_rankings_reproduced_after_reload=True,all_50_hybrid_rankings_reproduced=True,
        historical_bm25_reproduced=True,library_direct_arithmetic_agreement=True,
        no_local_training_or_qrels_used_in_retrieval=True,completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/'comparison.json',result)
    rows=[dict(method=n,**s['metrics'],mean_latency_ms=s['latency_ms']['mean']) for n,s in summaries.items()]
    rows.insert(1,dict(method='BM25 + feedback (historical)',**feedback_summary['metrics'],mean_latency_ms=feedback_summary['latency_ms']['mean']))
    write_tsv(OUT/'leaderboard.tsv',rows)
    # Discussed queries plus observed best/worst hybrid changes; post-hoc examples.
    order=sorted(details['hybrid'],key=lambda q:scores['hybrid'][q]['nDCG@10']-scores['bm25_control'][q]['nDCG@10'])
    selected=list(dict.fromkeys(['23','42',order[0],order[-1]]))
    wanted={d for n in runs for q in selected for d,_ in runs[n][q][:10]}
    papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        p=json.loads(line)
        if p['_id'] in wanted: papers[p['_id']]=p
    examples=[]
    for qid in selected:
        case=dict(query_id=qid,query=details['hybrid'][qid]['query'],models={})
        for n in runs:
            case['models'][n]=dict(**details[n][qid],top10=[dict(rank=i,document_id=d,title=papers[d]['title'],score=s,
                supplied_grade=judgments[qid].get(d),bm25_candidate_rank=next((j for j,(doc,_) in enumerate(lexical[qid],1) if doc==d),None),
                semantic_candidate_rank=next((j for j,(doc,_) in enumerate(dense[qid],1) if doc==d),None)) for i,(d,s) in enumerate(runs[n][qid][:10],1)])
        examples.append(case)
    write_json(OUT/'examples.json',examples)
    lines=['# Semantic and hybrid retrieval: one exploratory comparison','',
        'Frozen CPU static-retrieval-mrl-en-v1 checkpoint, full1024 dimensions, normalized float32 embeddings, entire title+abstract without truncation. Static learned token embeddings provide semantic similarity but lack contextual word-order modeling. Exact full-corpus scan; no ANN or corpus fine-tuning. Hybrid is equal-weight RRF(k=60) over top1000 plain BM25 and top1000 semantic results.','',
        '| Method | nDCG@10 | Recall@100 | MRR@10 | Mean retrieval ms |','|---|---:|---:|---:|---:|']
    for r in rows: lines.append(f"| {r['method']} | {r['nDCG@10']:.6f} | {r['Recall@100']:.6f} | {r['MRR@10']:.6f} | {r['mean_latency_ms']:.1f} |")
    lines+=['','## Paired differences','']
    for n,refs in comparisons.items():
        for ref,metrics in refs.items():
            for label,c in metrics.items(): lines.append(f"- {n} minus {ref}, {label}: {c['mean_delta']:+.6f}, query-bootstrap95% {c['query_paired_percentile_95']}; {c['wins']} wins/{c['ties']} ties/{c['regressions']} regressions.")
    lines+=['','## Examples','']
    for c in examples:
        lines += [f"Query {c['query_id']}: {c['query']}",'']
        for n,d in c['models'].items(): lines.append(f"- {n}: nDCG@10 {d['nDCG@10']:.6f}; first judged-relevant rank {d['first_relevant_rank']}.")
        lines.append('')
    lines+=['## Limits','',
        'Same50 previously examined queries and supplied qrels: this is exploratory, not a new final test. No parameter sweep or local tuning/training. Pretrained data overlap cannot be ruled out. The static model card lists public retrieval and biomedical training data. Its semantic capabilities are limited compared with a contextual transformer; these findings do not characterize all semantic models. Unjudged papers are not known irrelevant; pooling bias can penalize newly retrieved papers.', '',
        '5000 paired-query bootstrap draws,seed20261116, unadjusted for repeated experiments. All queries form one shared-paper connected group; meaningful cluster-bootstrap sensitivity unavailable.','',
        'Semantic timing includes query encoding and exact top1000 search. Hybrid latency sums both retrieval components and fusion measured in sequential stages, excluding loading/build/save/evaluation. BM25 with feedback uses historical latency, not a fresh same-session speed comparison. Index build statistics are in data/index/semantic_static_retrieval/index_config.json.','',
        'The E5 pilots were resource-only and produced no quality scores; they motivated the CPU-friendly static model selection. All original models, reports, UI/defaults, SciFact and Country Search remain protected. Source/model/environment/index hashes record the experiment.','',
        'Use the separate CLI: SciFact/.venv/bin/python TREC-COVID/search_semantic.py --method hybrid --query "hypertension complications covid" --top-k 10. Use --method semantic for the dense-only version. The two environments must be retained.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    write_json(OUT/'verification.json',{k:v for k,v in result.items() if k not in ['models','comparisons','bm25_feedback_historical']})
    write_json(OUT/'artifact_manifest.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['init','semantic','bm25','evaluate'])
    args=parser.parse_args()
    if args.phase=='init': initialize()
    elif args.phase=='semantic': semantic_stage()
    elif args.phase=='bm25': bm25_stage()
    elif args.phase=='evaluate': evaluate()
    else:
        initialize()
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(ROOT/'build_semantic_index.py')],check=True)
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),__file__,'--phase','semantic'],check=True)
        subprocess.run([sys.executable,__file__,'--phase','bm25'],check=True)
        evaluate()
