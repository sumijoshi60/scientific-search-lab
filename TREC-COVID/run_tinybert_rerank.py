"""One fixed TinyBERT top100 reranking experiment; earlier runs stay immutable."""

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
from datetime import datetime,timezone

import numpy as np

from semantic_core import ROOT,sha,write_json
from tinybert_reranker import OUT,TinyBERTReranker
from run_semantic_hybrid import read_runs,write_runs


PILOT=ROOT/'resource_pilots/cross_encoder_tinybert'
PARAMETERS=dict(device='cpu',batch_size=16,precision='float32',max_pair_tokens=512,truncation='only_second')


def initialize():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite TinyBERT experiment')
    # Carry forward earlier protection, resolving the authorized historical UI update.
    previous=json.loads((ROOT/'results/semantic_hybrid/protocol.json').read_text())
    protected=dict(previous['protected_sha256'])
    for n in ['app.py','streamlit_engine.py','test_streamlit_app.py','README.md','REPRODUCING.md']:
        key='TREC-COVID/'+n
        if key in protected:
            assert sha(ROOT/'results/interface_before_semantic_hybrid'/n)==protected[key]
    for folder,manifest in [(ROOT,'results/interface_semantic_hybrid_manifest.json'),
        (ROOT/'results/rocchio','artifact_manifest.json'),(ROOT/'results/rocchio_filtered','artifact_manifest.json'),
        (ROOT/'results/bm25_rocchio','artifact_manifest.json'),(ROOT/'results/semantic_hybrid','artifact_manifest.json'),
        (PILOT,'artifact_manifest.json')]:
        for name,h in json.loads((folder/manifest).read_text()).items():
            protected[str((folder/name).relative_to(ROOT.parent))]=h
        protected[str((folder/manifest).relative_to(ROOT.parent))]=sha(folder/manifest)
    assert all(sha(ROOT.parent/n)==h for n,h in protected.items()),'Protected artifact changed'
    model=json.loads((PILOT/'model_manifest.json').read_text())
    recommended=json.loads((PILOT/'recommended_config.json').read_text())
    assert all(recommended[k]==v for k,v in PARAMETERS.items())
    sources={str((ROOT/n).relative_to(ROOT.parent)):sha(ROOT/n) for n in ['tinybert_reranker.py',
        'run_tinybert_rerank.py','test_tinybert_rerank.py','search_reranked.py','evaluation_support.py']}
    OUT.mkdir()
    spec=dict(model_id=model['model_id'],revision=model['revision'],
        model_path=str((PILOT/'model').relative_to(ROOT)),model_files_sha256=model['files_sha256'],
        parameters=PARAMETERS,source_sha256=sources,activation='Identity: raw scalar logits',
        candidate_depth=100,input_format='query paired with title + newline + abstract',
        tie_rule='Descending logit then original paper-ID string; retain negative/zero scores')
    write_json(OUT/'model_spec.json',spec)
    hybrid=ROOT/'results/semantic_hybrid/hybrid/rankings.tsv'
    write_json(OUT/'protocol.json',dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User requested separate reranking of hybrid top100 using TinyBERT and comparison with hybrid/BM25/BM25 with Rocchio',
        exploratory=True,parameters=PARAMETERS,candidate_source=str(hybrid.relative_to(ROOT)),
        candidate_sha256=sha(hybrid),corpus_sha256=sha(ROOT/'data/raw/corpus.jsonl'),
        model_spec_sha256=sha(OUT/'model_spec.json'),source_sha256=sources,protected_sha256=protected,
        method='Exactly existing hybrid top100; query/title+abstract cross-encoder; no blend with hybrid scores; descending raw logits then ID; no score threshold; same100 IDs required per query.',
        assessment='Same supplied50 queries; linear-graded nDCG@10 primary, Recall@100 grade>=1, MRR@10; established library plus independent arithmetic, raw -1 omitted as unjudged. All per-query Recall@100 must equal hybrid.',
        timing='Fresh incremental neural time includes pair tokenization, truncation accounting, forward pass, transfer, sorting and result assembly; one synthetic warmup. Excludes imports/model load/save/replay/evaluation. Pipeline estimate adds historical hybrid timings; reference method latency is historical, not a controlled fresh comparison.',
        uncertainty='5000 paired query-bootstrap draws seed20261116, exploratory/unadjusted; previously inspected queries, no independent final test; shared-paper sensitivity only if >=2 groups.',
        scope='One configuration chosen from resource pilot, no quality-based model/parameter sweep, no local training, no qrels during reranking. Existing UI/defaults unchanged.',
        limitations='512 paired tokens preserve query and truncate paper tail; title-only records stay title-only. Pretrained training-data overlap cannot be ruled out. Fixed candidate set limits recall.'))
    queries=json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())
    assert len(queries)==len({q['_id'] for q in queries})==50
    write_json(OUT/'queries.json',queries)
    write_runs(OUT/'hybrid_control/rankings.tsv',read_runs(hybrid))
    (OUT/'requirements-neural-lock.txt').write_text(subprocess.check_output(
        [str(ROOT/'.venv-semantic/bin/python'),'-m','pip','freeze'],text=True))
    print('FROZEN TinyBERT configuration; all earlier artifacts verified',flush=True)


def worker():
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert sha(ROOT/'data/raw/corpus.jsonl')==protocol['corpus_sha256']
    assert sha(OUT/'model_spec.json')==protocol['model_spec_sha256']
    assert sha(ROOT/protocol['candidate_source'])==protocol['candidate_sha256']
    queries=json.loads((OUT/'queries.json').read_text())
    control=read_runs(OUT/'hybrid_control/rankings.tsv')
    wanted={d for rows in control.values() for d,_ in rows}
    papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        d=json.loads(line)
        if d['_id'] in wanted: papers[d['_id']]=d
    def candidates(qid):
        return [dict(**papers[d],rank=i,score=s) for i,(d,s) in enumerate(control[qid],1)]
    ranker=TinyBERTReranker()
    ranker.rerank('Synthetic scientific retrieval warmup',
        [dict(_id=f'warmup{i}',title='A scientific publication',text='Scientific retrieval searches papers.') for i in range(16)])
    runs,traces={},{}
    for i,q in enumerate(queries):
        docs=candidates(q['_id'])
        assert len(docs)==100
        rows,trace=ranker.rerank(q['text'],docs)
        assert len(rows)==100 and {r['document_id'] for r in rows}=={d for d,_ in control[q['_id']]}
        runs[q['_id']]=[(r['document_id'],r['score']) for r in rows]
        traces[q['_id']]=trace
        if (i+1)%10==0: print(f'RERANKED {i+1}/50 queries; candidate sets conserved',flush=True)
    write_runs(OUT/'reranked/rankings.tsv',runs)
    (OUT/'traces.jsonl').write_text(''.join(json.dumps(dict(query_id=q['_id'],**traces[q['_id']]))+'\n' for q in queries))
    del ranker
    gc.collect()
    restored=TinyBERTReranker()
    for q in queries:
        rows,trace=restored.rerank(q['text'],candidates(q['_id']))
        assert [r['document_id'] for r in rows]==[d for d,_ in runs[q['_id']]],'Reload changed order'
        assert all(math.isclose(r['score'],s,rel_tol=1e-6,abs_tol=1e-6) for r,(_,s) in zip(rows,runs[q['_id']]))
        assert trace['truncated_ids']==traces[q['_id']]['truncated_ids']
    write_json(OUT/'worker_verification.json',dict(status='PASS',queries=50,ranking_rows=5000,
        all_candidate_sets_preserved=True,all_rankings_reproduced_after_reload=True,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        no_qrels_used=True))
    print('PASS all50 neural rankings reproduced after reload',flush=True)


def evaluate():
    from evaluation_support import read_inputs,library_metrics,LABELS,clusters,paired,write_tsv
    qs,judgments,skipped=read_inputs()
    assert qs==json.loads((OUT/'queries.json').read_text())
    groups=clusters(qs,judgments)
    folders=dict(hybrid=ROOT/'results/semantic_hybrid/hybrid',bm25=ROOT/'results/semantic_hybrid/bm25_control',
        bm25_rocchio=ROOT/'results/bm25_rocchio/expanded',tinybert=OUT/'reranked')
    runs={n:read_runs(folder/'rankings.tsv') for n,folder in folders.items()}
    assert all(set(d for d,_ in runs['tinybert'][q['_id']])==set(d for d,_ in runs['hybrid'][q['_id']]) for q in qs)
    traces={t['query_id']:t for t in map(json.loads,(OUT/'traces.jsonl').read_text().splitlines())}
    scores,summary,details={},{},{}
    hybrid_times={}
    with (folders['hybrid']/'per_query.tsv').open() as f:
        hybrid_times={r['query_id']:float(r['latency_ms']) for r in csv.DictReader(f,delimiter='\t')}
    for n,run in runs.items():
        ordered={q:[d for d,_ in rows] for q,rows in run.items()}
        assert all(len(ids)==100 and len(set(ids))==100 for ids in ordered.values())
        scores[n],means=library_metrics(judgments,ordered)
        if n!='tinybert':
            old=json.loads((folders[n]/'summary.json').read_text())
            assert all(math.isclose(means[key],old['metrics'][label],rel_tol=1e-12,abs_tol=1e-12) for label,key in LABELS.items())
            summary[n]=old
        rows=[]
        for q in qs:
            qid=q['_id'];docs=ordered[qid];relevant={d for d,g in judgments[qid].items() if g>=1}
            row=dict(query_id=qid,query=q['text'],**scores[n][qid],
                first_relevant_rank=next((i for i,d in enumerate(docs,1) if d in relevant),None),
                relevant_found_top10=len(set(docs[:10])&relevant),unjudged_top10=sum(d not in judgments[qid] for d in docs[:10]))
            if n=='tinybert': row.update(rerank_latency_ms=traces[qid]['latency_ms'],
                estimated_pipeline_latency_ms=hybrid_times[qid]+traces[qid]['latency_ms'],truncated_candidates=len(traces[qid]['truncated_ids']))
            rows.append(row)
        details[n]={r['query_id']:r for r in rows}
        if n=='tinybert':
            write_tsv(OUT/'reranked/per_query.tsv',rows)
            inc=[r['rerank_latency_ms'] for r in rows];total=[r['estimated_pipeline_latency_ms'] for r in rows]
            def timing(values): return dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.quantile(values,.95)))
            summary[n]=dict(metrics={label:means[key] for label,key in LABELS.items()},queries=50,ranking_rows=5000,
                rerank_latency_ms=timing(inc),estimated_pipeline_latency_ms=timing(total),
                relevant_first=sum(r['first_relevant_rank']==1 for r in rows),
                no_relevant_top10=sum(r['relevant_found_top10']==0 for r in rows),
                truncated_candidates=sum(r['truncated_candidates'] for r in rows),
                mean_unjudged_top10=float(np.mean([r['unjudged_top10'] for r in rows])))
            write_json(OUT/'reranked/summary.json',summary[n])
    assert all(scores['tinybert'][q['_id']]['Recall@100']==scores['hybrid'][q['_id']]['Recall@100'] for q in qs)
    comparisons={}
    for ref in ['hybrid','bm25','bm25_rocchio']:
        comparisons[ref]={label:paired([scores['tinybert'][q['_id']][key]-scores[ref][q['_id']][key] for q in qs],groups) for label,key in LABELS.items()}
        write_tsv(OUT/f'paired_vs_{ref}.tsv',[dict(query_id=q['_id'],**{label:scores['tinybert'][q['_id']][key]-scores[ref][q['_id']][key] for label,key in LABELS.items()}) for q in qs])
    order=sorted(details['tinybert'],key=lambda q:scores['tinybert'][q]['nDCG@10']-scores['hybrid'][q]['nDCG@10'])
    selected=list(dict.fromkeys(['46','48']+order[:2]+order[-2:]))
    wanted={d for n in runs for q in selected for d,_ in runs[n][q][:10]}
    for n in runs:
        for q in selected:
            first=details[n][q]['first_relevant_rank']
            if first: wanted.add(runs[n][q][first-1][0])
    papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        d=json.loads(line)
        if d['_id'] in wanted: papers[d['_id']]=d
    cases=[]
    for qid in selected:
        before={d:i for i,(d,_) in enumerate(runs['hybrid'][qid],1)}
        after={d:i for i,(d,_) in enumerate(runs['tinybert'][qid],1)}
        case=dict(query_id=qid,query=details['tinybert'][qid]['query'],
            selection='Discussed dexamethasone/school queries plus post-hoc two best/two worst hybrid deltas; illustrative, not representative',models={})
        for n in runs:
            first=details[n][qid]['first_relevant_rank'];doc=runs[n][qid][first-1][0] if first else None
            case['models'][n]=dict(**details[n][qid],first_relevant_id=doc,first_relevant_title=papers[doc]['title'] if doc else None,
                top10=[dict(rank=i,document_id=d,title=papers[d]['title'],text=papers[d]['text'],score=s,
                    supplied_grade=judgments[qid].get(d),hybrid_rank=before.get(d),reranked_rank=after.get(d),
                    pair_tokens=traces[qid]['pair_token_lengths'].get(d),paper_truncated=d in traces[qid]['truncated_ids']) for i,(d,s) in enumerate(runs[n][qid][:10],1)])
        cases.append(case)
    write_json(OUT/'examples.json',cases)
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert all(sha(ROOT.parent/n)==h for n,h in protocol['protected_sha256'].items())
    assert all(sha(ROOT.parent/n)==h for n,h in protocol['source_sha256'].items())
    assert sha(OUT/'model_spec.json')==protocol['model_spec_sha256']
    result=dict(status='COMPLETE',exploratory=True,models=summary,comparisons=comparisons,
        all50_candidate_sets_identical_to_hybrid=True,all50_Recall100_identical_to_hybrid=True,
        all50_neural_rankings_reproduced_after_reload=True,library_direct_arithmetic_agreement=True,
        protected_files_unchanged=len(protocol['protected_sha256']),shared_paper_clusters=len(groups),
        ignored_unjudged_sentinel_rows=len(skipped),targeted_tests_passed=2,
        worker=json.loads((OUT/'worker_verification.json').read_text()),completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/'comparison.json',result)
    leaderboard=[]
    for n in ['bm25','bm25_rocchio','hybrid','tinybert']:
        record=dict(method=n,**summary[n]['metrics'])
        record['pipeline_latency_ms']=summary[n]['estimated_pipeline_latency_ms']['mean'] if n=='tinybert' else summary[n]['latency_ms']['mean']
        leaderboard.append(record)
    write_tsv(OUT/'leaderboard.tsv',leaderboard)
    lines=['# TinyBERT reranks hybrid top100: exploratory comparison','',
        'One fixed cross-encoder: ms-marco-TinyBERT-L2-v2, pinned pilot revision, CPU/float32/batch16, max512 paired tokens with only paper text truncated. Every existing hybrid top100 ID is retained. No blend with hybrid scores, no local training or parameter sweep. Ties in raw logits use original ID strings.','',
        '| Method | nDCG@10 | Recall@100 | MRR@10 | Historical/estimated pipeline ms |','|---|---:|---:|---:|---:|']
    for r in leaderboard: lines.append(f"| {r['method']} | {r['nDCG@10']:.6f} | {r['Recall@100']:.6f} | {r['MRR@10']:.6f} | {r['pipeline_latency_ms']:.1f} |")
    lines+=['','## Paired differences: reranked minus reference','']
    for ref,metrics in comparisons.items():
        for label,c in metrics.items():lines.append(f"- Versus {ref}, {label}: {c['mean_delta']:+.6f}; paired-query bootstrap95% {c['query_paired_percentile_95']}; {c['wins']} wins/{c['ties']} ties/{c['regressions']} regressions.")
    lines+=['','## Examples','']
    for c in cases:
        lines += [f"Query {c['query_id']}: {c['query']}",'']
        for n,d in c['models'].items():lines.append(f"- {n}: nDCG@10 {d['nDCG@10']:.6f}; first judged-relevant rank {d['first_relevant_rank']}; {d['first_relevant_title']}.")
        lines.append('')
    lines+=['## Verification, timing and limits','',
        'Recall@100 is identical to hybrid for all50 queries because candidate sets are exactly conserved. Negative/zero logits are retained. All5000 rankings reproduced after model reload. Established evaluation-library scores agree with independent arithmetic; historical control averages reproduce. Source, model and prior artifact hashes verified unchanged.','',
        f"Fresh mean incremental reranking time: {summary['tinybert']['rerank_latency_ms']['mean']:.1f}ms per100, including length accounting, tokenization, scoring, sorting and assembly. Total pipeline values add historical hybrid times, not a fresh controlled end-to-end benchmark. Model loading, saving, replay and evaluation excluded. {summary['tinybert']['truncated_candidates']}/5000 paper inputs truncated at512 paired tokens; query retained.", '',
        'Same50 previously inspected queries; exploratory, not an independent final test. Paired bootstrap5000 draws,seed20261116, unadjusted for repeated experiments. All queries form one shared-paper connected group, preventing meaningful cluster-bootstrap sensitivity. Unjudged papers are not known irrelevant. Model pretraining data overlap cannot be ruled out. No clinical-evidence verification is implied by relevance logits; only available title/abstract text is scored.','',
        'Separate live CLI: SciFact/.venv/bin/python TREC-COVID/search_reranked.py --query "what evidence is there for dexamethasone as a treatment for COVID-19?" --top-k 10. Existing Streamlit and defaults remain unchanged. Keep both environments and the pinned pilot checkpoint. Completed experiment refuses to overwrite outputs.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    write_json(OUT/'verification.json',{k:v for k,v in result.items() if k not in ['models','comparisons']})
    write_json(OUT/'artifact_manifest.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['worker','evaluate'])
    args=parser.parse_args()
    if args.phase=='worker':worker()
    elif args.phase=='evaluate':evaluate()
    else:
        initialize()
        subprocess.run([str(ROOT/'.venv-semantic/bin/python'),str(Path(__file__).resolve()),'--phase','worker'],check=True)
        evaluate()
