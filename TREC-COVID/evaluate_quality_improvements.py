"""Report every completed trial against the unchanged current combined pipeline."""
import csv
import json

import numpy as np
from evaluation_support import ROOT,read_inputs,library_metrics,LABELS,paired,clusters

OUT=ROOT/'results/ndcg_improvement'


def read(path):
    rows={}
    for r in csv.DictReader(path.open(),delimiter='\t'):
        rows.setdefault(r['query_id'],[]).append(r['document_id'])
    return rows


def main():
    queries,judgments,_=read_inputs();groups=clusters(queries,judgments)
    reference=read(ROOT/'results/tinybert_rerank/reranked/rankings.tsv')
    ref_per,ref_means=library_metrics(judgments,reference)
    results={}
    lexical=json.loads((OUT/'lexical_summary.json').read_text())
    folders=[OUT/n for n in lexical['methods']]
    folders.extend(p for p in sorted(OUT.glob('minilm_*')) if p.is_dir() and (p/'rankings.tsv').exists() and (p/'retrieval.json').exists())
    folders.extend(p for p in sorted(OUT.glob('fusion_*')) if p.is_dir() and (p/'rankings.tsv').exists())
    folders.extend(p for p in sorted(OUT.glob('tinybert_*')) if p.is_dir() and (p/'rankings.tsv').exists())
    for folder in folders:
        rows=read(folder/'rankings.tsv')
        if set(rows)!=set(judgments):raise ValueError('Incomplete query coverage')
        per,means=library_metrics(judgments,{q:r[:100] for q,r in rows.items()})
        metrics={n:means[k] for n,k in LABELS.items()}
        deltas=[per[q['_id']]['nDCG@10']-ref_per[q['_id']]['nDCG@10'] for q in queries]
        neural=folder.name.startswith(('minilm_','fusion_','tinybert_'))
        timing=json.loads((folder/('retrieval.json' if neural else 'summary.json')).read_text())
        results[folder.name]=dict(metrics=metrics,delta_ndcg_vs_current=metrics['nDCG@10']-ref_means['nDCG@10'],
            paired_exploratory=paired(deltas,groups),latency_ms=timing['latency_ms'],
            timing_scope=(timing.get('timing') if folder.name == 'fusion_threeway' else
                          'Reranking stage (fusion cost additional if present)' if neural else
                          'Lexical scoring/top-1000 selection only'),
            peak_rss_bytes=timing['peak_rss_bytes'])
        (folder/'evaluation.json').write_text(json.dumps(dict(metrics=metrics,per_query=per),indent=2)+'\n')
        print(folder.name,metrics,'median ms',round(timing['latency_ms']['median'],1),flush=True)
    selected=max(results,key=lambda n:results[n]['metrics']['nDCG@10'])
    report=dict(reference_metrics={n:ref_means[k] for n,k in LABELS.items()},methods=results,selected=selected,
        target=.90,target_reached=results[selected]['metrics']['nDCG@10']>.90,
        warning='All comparisons and global winner selection reuse the same 50 topics. Exploratory; not independent confirmation. Timing scopes differ and are explicit.')
    (OUT/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Best completed trial:',selected,'target reached:',report['target_reached'],flush=True)


if __name__=='__main__':main()
