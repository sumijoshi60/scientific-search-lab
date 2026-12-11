"""Four fixed BM25 variants, database corpus, saved rankings and library metrics."""
import csv
import gc
import json
from pathlib import Path
import resource
from time import perf_counter

import joblib
import numpy as np
from postgres_corpus_client import CorpusClient
from postgres_dataset import ROOT,identity
from quality_lexical import fit_counts,Field,FieldSearch
from evaluation_support import read_inputs,library_metrics,LABELS

OUT=ROOT/'results/ndcg_improvement'


def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    if (OUT/'lexical_summary.json').exists():raise FileExistsError('Lexical results already exist')
    plan=json.loads((OUT/'protocol.json').read_text());queries,judgments,_=read_inputs()
    reader=CorpusClient(timeout=60);titles=[];abstracts=[];ids=[];tick=perf_counter()
    try:
        with reader.snapshot() as version:
            for batch in reader.batches(version):
                for d in batch:ids.append(d['_id']);titles.append(d['title']);abstracts.append(d['text'])
    finally:reader.close()
    print('Loaded PostgreSQL papers:',len(ids),flush=True)
    results={};best=-1;best_name=None
    # Flat and separate fields are constructed separately to bound peak memory.
    for family in ['flat','multifield']:
        start=perf_counter()
        if family=='flat':counts=[fit_counts((t+'\n'+a for t,a in zip(titles,abstracts)))]
        else:counts=[fit_counts(titles),fit_counts(abstracts)]
        print('Tokenized',family,'in',round(perf_counter()-start,2),'seconds',flush=True)
        specs=[s for s in plan['lexical_variants'] if ('multifield' if 'flat' not in s['name'] else 'flat')==family]
        for spec in specs:
            name=spec['name'];start=perf_counter()
            fields=[Field(*c,spec['k1'],spec['b']) for c in counts]
            weights=[1.] if family=='flat' else ([2.,1.] if name=='positive_titleboost' else [1.,1.])
            model=FieldSearch(ids,list(zip(weights,fields)))
            rows={};timings=[]
            model.search('scientific coronavirus treatment',1000)
            for q in queries:
                before=perf_counter();rows[q['_id']]=model.search(q['text'],1000);timings.append((perf_counter()-before)*1000)
            per,means=library_metrics(judgments,{q:[d for d,s in r[:100]] for q,r in rows.items()})
            metrics={n:means[k] for n,k in LABELS.items()}
            folder=OUT/name;folder.mkdir()
            save(folder/'candidates.json',rows)
            with (folder/'rankings.tsv').open('w') as f:
                w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','score'])
                for q in queries:
                    for rank,(d,s) in enumerate(rows[q['_id']][:100],1):w.writerow([q['_id'],d,rank,s])
            summary=dict(spec=spec,dataset=identity(version),metrics=metrics,queries=50,documents=len(ids),
                latency_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95)),maximum=max(timings)),
                build_and_eval_seconds=perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            save(folder/'summary.json',summary);save(folder/'per_query.json',per);results[name]=summary
            if metrics['nDCG@10']>best:
                best=metrics['nDCG@10'];best_name=name
                # This is explicitly global, exploratory model selection on reused topics.
                joblib.dump(model,OUT/'selected_lexical.joblib',compress=0)
            print(name,metrics,'median_ms',round(np.median(timings),2),flush=True)
            del model,fields;gc.collect()
        del counts;gc.collect()
    save(OUT/'lexical_summary.json',dict(methods=results,selected=best_name,total_seconds=perf_counter()-tick,
        warning='Global exploratory selection on reused queries, not held-out generalization'))
    print('Selected exploratory lexical model:',best_name,flush=True)


if __name__=='__main__':main()
