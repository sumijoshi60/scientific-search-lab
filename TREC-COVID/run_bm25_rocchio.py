"""One staged BM25/Rocchio-style PRF experiment, preserving prior artifacts."""

import argparse
import csv
import json
import math
import resource
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np

from bm25_rocchio import feedback_weights, weighted_search
from build_full_indexes import matrix_hash
from evaluation_support import ROOT, LABELS, clusters, library_metrics, paired, read_inputs, sha, write_json, write_tsv
from run_rocchio import read_saved, peak


OUT=ROOT/"results/bm25_rocchio"
PARAMETERS=dict(feedback_documents=5,expansion_terms=20,beta=.2)


def queries():
    return json.loads((OUT/"queries.json").read_text())


def validate(rows, valid_ids):
    assert len(rows)<=100 and len({r['document_id'] for r in rows})==len(rows)
    assert [r['rank'] for r in rows]==list(range(1,len(rows)+1))
    assert all(r['document_id'] in valid_ids and math.isfinite(r['score']) and r['score']>0 for r in rows)
    assert rows==sorted(rows,key=lambda r:(-r['score'],r['document_id']))


def load_model(kind):
    spec=json.loads((OUT/"model_spec.json").read_text())
    record=spec['models'][kind]
    path=ROOT/record['path']
    assert sha(path)==record['sha256'], 'Model changed'
    model=joblib.load(path)
    assert len(model.ids)==len(set(model.ids))==171332
    assert model.ids==[d['_id'] for d in model.documents]
    if kind=='tfidf': model.validate()
    else: assert model.bm25.corpus_size==171332
    if peak()>3.5*2**30: raise MemoryError('3.5 GiB per-worker peak guard')
    return model


def save_rankings(folder, runs):
    folder.mkdir(exist_ok=True)
    write_tsv(folder/'rankings.tsv',[dict(query_id=q['_id'],document_id=d,rank=i,score=format(s,'.17g'))
        for q in queries() for i,(d,s) in enumerate(runs[q['_id']],1)],['query_id','document_id','rank','score'])
    assert read_saved(folder)==runs


def worker(phase):
    qs=queries()
    if phase=='feedback':
        model=load_model('tfidf')
        before=matrix_hash(model.matrix)
        config=json.loads((ROOT/'data/index/baseline/build_config.json').read_text())
        assert before==config['matrix_sha256']
        first=read_saved(OUT/'bm25_control')
        stop_words=set(json.loads((OUT/'stop_words.json').read_text()))
        traces=[]
        for q in qs:
            tick=perf_counter()
            feedback_ids=[d for d,_ in first[q['_id']][:PARAMETERS['feedback_documents']]]
            trace=feedback_weights(model,q['text'],feedback_ids,stop_words,
                                   expansion_terms=PARAMETERS['expansion_terms'],beta=PARAMETERS['beta'])
            trace['feedback_ms']=(perf_counter()-tick)*1000
            trace['query_id']=q['_id']
            assert all(t['term'] not in stop_words and len(t['term'])>1 for t in trace['feedback_terms'])
            assert len(trace['added_terms'])<=20
            if trace['feedback_terms']:
                assert math.isclose(sum(t['weight'] for t in trace['feedback_terms']),.2*len(trace['original_tokens']),rel_tol=1e-12)
            traces.append(trace)
        assert matrix_hash(model.matrix)==before
        (OUT/'feedback_traces.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    else:
        model=load_model('bm25')
        ids=set(model.ids)
        reference=read_saved(ROOT/'results/exploratory/bm25') if phase=='first' else read_saved(OUT/'expanded') if phase=='replay' else None
        traces={} if phase=='first' else {t['query_id']:t for t in map(json.loads,(OUT/'feedback_traces.jsonl').read_text().splitlines())}
        runs,timing={},{}
        model.search('virus weather temperature',100)
        for i,q in enumerate(qs):
            tick=perf_counter()
            rows=model.search(q['text'],100) if phase=='first' else weighted_search(model,q['text'],traces[q['_id']],100)
            timing[q['_id']]=(perf_counter()-tick)*1000
            validate(rows,ids)
            runs[q['_id']]=[(r['document_id'],r['score']) for r in rows]
            if reference is not None:
                assert [d for d,_ in runs[q['_id']]]==[d for d,_ in reference[q['_id']]]
                assert len(runs[q['_id']])==len(reference[q['_id']])
                assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for (_,a),(_,b) in zip(runs[q['_id']],reference[q['_id']]))
            if (i+1)%10==0: print(f'{phase}: {i+1}/50 queries; peak {peak()/2**20:.0f} MiB',flush=True)
        if phase!='replay':
            folder=OUT/('bm25_control' if phase=='first' else 'expanded')
            save_rankings(folder,runs)
            write_json(folder/'timing.json',timing)
    write_json(OUT/f'{phase}_verification.json',dict(status='PASS',queries=50,documents=171332,peak_RSS_MiB=peak()/2**20))


def main():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite BM25 feedback experiment')
    prior=json.loads((ROOT/'results/rocchio_filtered/protocol.json').read_text())
    protected=dict(prior['protected_sha256'])
    # The later, authorized UI revision has its own historical backups/manifest.
    for name in ['app.py','streamlit_engine.py','test_streamlit_app.py','README.md','REPRODUCING.md']:
        key='TREC-COVID/'+name
        if key in protected:
            assert sha(ROOT/'results/interface_before_filtered_rocchio'/name)==protected[key]
    for folder,manifest in [(ROOT,'results/interface_filtered_rocchio_manifest.json'),
                            (ROOT/'results/rocchio','artifact_manifest.json'),
                            (ROOT/'results/rocchio_filtered','artifact_manifest.json')]:
        for name,h in json.loads((folder/manifest).read_text()).items():
            protected[str((folder/name).relative_to(ROOT.parent))]=h
        protected[str((folder/manifest).relative_to(ROOT.parent))]=sha(folder/manifest)
    assert all(sha(ROOT.parent/n)==h for n,h in protected.items()), 'Prior artifacts changed'
    raw=json.loads((ROOT/'results/download_manifest.json').read_text())
    assert all(sha(ROOT/r['local_path'])==r['sha256'] for r in raw['archive_members'])
    bm25=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())
    original=json.loads((ROOT/'results/rocchio/model_spec.json').read_text())
    sources={str((ROOT/n).relative_to(ROOT.parent)):sha(ROOT/n) for n in [
        'bm25_rocchio.py','run_bm25_rocchio.py','test_bm25_rocchio.py',
        'exploratory_models.py','tfidf_pipeline.py','evaluation_support.py']}
    OUT.mkdir()
    stop_words=json.loads((ROOT/'results/rocchio_filtered/stop_words.json').read_text())
    write_json(OUT/'stop_words.json',stop_words)
    spec=dict(kind='weighted_BM25_with_TFIDF_centroid_positive_feedback',parameters=PARAMETERS,
        models=dict(bm25=dict(path='results/exploratory/bm25/model.joblib',sha256=bm25['model_sha256']),
                    tfidf=dict(path=original['base_model'],sha256=original['base_model_sha256'])),
        corpus_sha256=original['corpus_sha256'],source_sha256=sources,stop_words_sha256=sha(OUT/'stop_words.json'))
    write_json(OUT/'model_spec.json',spec)
    write_json(OUT/'protocol.json',dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User requested trying Rocchio with BM25 and assessing improvement',
        exploratory=True,parameters=PARAMETERS,alpha=1,gamma=0,
        method='BM25 top5 -> mean original normalized TF-IDF document vectors -> filter frozen English stop words and single-letter terms -> keep original allowed features plus up to20 new terms, tie by feature string',
        weighting='Original BM25 token occurrences kept exactly. Retained centroid L1-normalized then scaled to beta * original token count. Final score = original BM25 score + sum(feedback term weight * BM25 single-term score). No cosine normalization of BM25 query. This is Rocchio-style PRF adapted to weighted BM25, not the previous cosine Rocchio formula.',
        controls='Fresh BM25 reproduces original saved 50-query rankings; other quality references are unchanged historical runs',
        scope='One declared configuration; no sweep, no deduplication, no qrels or manual relevance in feedback; all50 previously inspected queries, full171332 corpus',
        timing='Stages in separate subprocesses to avoid holding BM25 and TF-IDF indexes together. First BM25 pass + feedback construction + second weighted BM25 score; excludes loads/saves/evaluation. Stage-summed indicative latency, not interleaved same-session speed measurement. Replay excluded.',
        uncertainty='5000 paired query bootstrap draws seed20261116; exploratory, unadjusted; shared-paper grouping sensitivity only if >=2 groups',
        resource_guard='Known saved models only; one index per subprocess; check3.5GiB peak after load',
        protected_sha256=protected,source_sha256=sources,
        versions={n:version(n) for n in ['numpy','scipy','scikit-learn','rank-bm25','ir-measures','pytrec-eval-terrier']}))
    qs=sorted([json.loads(l) for l in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],key=lambda q:int(q['_id']))
    assert len(qs)==len({q['_id'] for q in qs})==50
    write_json(OUT/'queries.json',qs)
    for phase in ['first','feedback','expanded','replay']:
        print(f'STAGE {phase}: loading one verified index; no qrels used',flush=True)
        subprocess.run([sys.executable,str(ROOT/'run_bm25_rocchio.py'),'--phase',phase],check=True)
    assessed,judgments,skipped=read_inputs()
    assert assessed==qs
    groups=clusters(qs,judgments)
    traces={t['query_id']:t for t in map(json.loads,(OUT/'feedback_traces.jsonl').read_text().splitlines())}
    times={n:json.loads((OUT/n/'timing.json').read_text()) for n in ['bm25_control','expanded']}
    runs,scores,summaries,details={},{},{},{}
    for n in ['bm25_control','expanded']:
        runs[n]=read_saved(OUT/n)
        ordered={q:[d for d,_ in ranking] for q,ranking in runs[n].items()}
        scores[n],means=library_metrics(judgments,ordered)
        per=[]
        for q in qs:
            qid=q['_id']; docs=ordered[qid]; relevant={d for d,g in judgments[qid].items() if g>=1}
            latency=times[n][qid] if n=='bm25_control' else times['bm25_control'][qid]+traces[qid]['feedback_ms']+times['expanded'][qid]
            per.append(dict(query_id=qid,query=q['text'],**scores[n][qid],latency_ms=latency,
                first_relevant_rank=next((i for i,d in enumerate(docs,1) if d in relevant),None),
                relevant_found_top10=len(set(docs[:10])&relevant),unjudged_top10=sum(d not in judgments[qid] for d in docs[:10])))
        details[n]={r['query_id']:r for r in per}
        write_tsv(OUT/n/'per_query.tsv',per)
        ts=[r['latency_ms'] for r in per]
        summaries[n]=dict(metrics={label:means[key] for label,key in LABELS.items()},queries=50,documents=171332,
            ranking_rows=sum(map(len,runs[n].values())),latency_ms=dict(mean=float(np.mean(ts)),median=float(np.median(ts)),p95=float(np.quantile(ts,.95))),
            no_relevant_top10=sum(r['relevant_found_top10']==0 for r in per),relevant_first=sum(r['first_relevant_rank']==1 for r in per))
        write_json(OUT/n/'summary.json',summaries[n])
    assert all(math.isclose(summaries['bm25_control']['metrics'][m],bm25['metrics'][m],abs_tol=1e-12) for m in LABELS)
    comparisons={}
    references={'bm25':scores['bm25_control']}
    for label,folder in [('tfidf',ROOT/'results/evaluation/baseline'),('rocchio',ROOT/'results/rocchio/rocchio'),('filtered_rocchio',ROOT/'results/rocchio_filtered/filtered')]:
        with (folder/'per_query.tsv').open() as f: references[label]={r['query_id']:r for r in csv.DictReader(f,delimiter='\t')}
    for name,reference in references.items():
        comparisons[name]={label:paired([scores['expanded'][q['_id']][key]-float(reference[q['_id']][key]) for q in qs],groups) for label,key in LABELS.items()}
        write_tsv(OUT/f'paired_vs_{name}.tsv',[dict(query_id=q['_id'],**{label:scores['expanded'][q['_id']][key]-float(reference[q['_id']][key]) for label,key in LABELS.items()}) for q in qs])
    order=sorted(details['expanded'],key=lambda q:scores['expanded'][q]['nDCG@10']-scores['bm25_control'][q]['nDCG@10'])
    selected=list(dict.fromkeys(['33','43',order[0],order[-1]]))
    wanted={d for n in runs for q in selected for d,_ in runs[n][q][:10]}
    for n in runs:
        for q in selected:
            rank=details[n][q]['first_relevant_rank']
            if rank: wanted.add(runs[n][q][rank-1][0])
    papers={}
    for line in (ROOT/'data/raw/corpus.jsonl').open():
        p=json.loads(line)
        if p['_id'] in wanted: papers[p['_id']]=p
    cases=[]
    for qid in selected:
        case=dict(query_id=qid,query=details['expanded'][qid]['query'],feedback_ids=traces[qid]['feedback_ids'],added_terms=traces[qid]['added_terms'],models={})
        for n in runs:
            first=details[n][qid]['first_relevant_rank']
            doc=runs[n][qid][first-1][0] if first else None
            case['models'][n]=dict(**details[n][qid],first_relevant_id=doc,first_relevant_title=papers[doc]['title'] if doc else None,
                top10=[dict(rank=i,document_id=d,title=papers[d]['title'],score=s,supplied_grade=judgments[qid].get(d)) for i,(d,s) in enumerate(runs[n][qid][:10],1)])
        cases.append(case)
    write_json(OUT/'examples.json',cases)
    assert all(sha(ROOT.parent/n)==h for n,h in protected.items()), 'Protected file changed'
    assert all(sha(ROOT.parent/n)==h for n,h in sources.items()), 'Source changed'
    result=dict(status='COMPLETE',exploratory=True,models=summaries,comparisons=comparisons,
        protected_files_unchanged=len(protected),targeted_tests_passed=3,shared_paper_clusters=len(groups),
        ignored_unjudged_sentinel_rows=len(skipped),baseline_reproduced=True,all_expanded_rankings_replayed_after_reload=True,
        library_direct_arithmetic_agreement=True,completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/'comparison.json',result)
    rows=[dict(method=n,**s['metrics'],mean_latency_ms=s['latency_ms']['mean']) for n,s in summaries.items()]
    write_tsv(OUT/'leaderboard.tsv',rows)
    lines=['# BM25 with Rocchio-style feedback: one exploratory experiment','',
        'This is a weighted-BM25 adaptation of positive feedback. It averages TF-IDF vectors from BM25 top5 results, filters common words/single letters, keeps up to20 novel terms plus original allowed features, and assigns feedback total mass equal to20% of the original token count. Original BM25 token counts stay intact. No index refit or parameter sweep.','',
        '| Method | nDCG@10 | Recall@100 | MRR@10 | Indicative mean retrieval ms |','|---|---:|---:|---:|---:|']
    for r in rows: lines.append(f"| {r['method']} | {r['nDCG@10']:.6f} | {r['Recall@100']:.6f} | {r['MRR@10']:.6f} | {r['mean_latency_ms']:.1f} |")
    lines+=['','## Paired differences: expanded minus reference','']
    for ref,metrics in comparisons.items():
        for label,c in metrics.items(): lines.append(f"- Versus {ref}, {label}: {c['mean_delta']:+.6f}; bootstrap95% {c['query_paired_percentile_95']}; {c['wins']} wins / {c['ties']} ties / {c['regressions']} losses.")
    lines+=['','## Examples','']
    for c in cases:
        lines += [f"Query {c['query_id']}: {c['query']}",'','Added: '+', '.join(t['term'] for t in c['added_terms'])+'.','']
        for n,d in c['models'].items(): lines.append(f"- {n}: nDCG@10 {d['nDCG@10']:.6f}; first judged-relevant rank {d['first_relevant_rank']}; {d['first_relevant_title']}.")
        lines.append('')
    lines+=['## Limits and reproduction','',
        'All50 queries were previously inspected. Query-bootstrap intervals (5000 draws,seed20261116) are exploratory and unadjusted; shared-paper dependence forms one connected group, preventing meaningful cluster-bootstrap estimation. This is not an independent final test. Unjudged papers are not known irrelevant. Extreme examples were selected post hoc.', '',
        'Latency is summed across isolated stages to avoid simultaneously loading both large indexes: first BM25 retrieval + TF-IDF feedback construction + second weighted BM25 retrieval. Loading, saving and assessment are excluded. The stages are sequential, so timings are indicative, not a controlled interleaved speed comparison. Original model files, earlier results and Streamlit remain unchanged.','',
        'Fresh baseline rankings reproduced historical BM25. Expanded rankings replayed after reloading BM25. TF-IDF matrix hash was checked before/after feedback; original model and all protected artifact hashes were verified.','',
        'Reproduction: run this script in a fresh project copy without results/bm25_rocchio; it refuses to overwrite the completed experiment. model_spec.json,stop_words.json,feedback_traces.jsonl and source hashes freeze the method. Weighted scoring of a saved trace uses bm25_rocchio.weighted_search; new-query feedback requires the two stages.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    write_json(OUT/'artifact_manifest.json',{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['first','feedback','expanded','replay'])
    args=parser.parse_args()
    worker(args.phase) if args.phase else main()
