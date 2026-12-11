"""Fixed candidate pools for cross-encoder comparisons; paper text from PostgreSQL."""
import csv
import json
from collections import defaultdict

from postgres_corpus_client import CorpusClient
from postgres_dataset import ROOT,identity
from semantic_core import rrf,sha
from evaluation_support import read_inputs,library_metrics,LABELS

OUT=ROOT/'results/ndcg_improvement'


def read(path):
    rows=defaultdict(list)
    for r in csv.DictReader(path.open(),delimiter='\t'):rows[r['query_id']].append((r['document_id'],float(r['score'])))
    return dict(rows)


def main():
    if (OUT/'candidate_pools.json').exists():raise FileExistsError('Candidate pools already prepared')
    protected=json.loads((OUT/'protected_before.json').read_text())
    control=ROOT/'results/semantic_hybrid'
    for n in ['hybrid/rankings.tsv','semantic_candidates.tsv']:
        path=control/n
        if sha(path)!=protected[str(path.relative_to(ROOT.parent))]:raise ValueError('Control rankings changed')
    lexical=json.loads((OUT/'lexical_summary.json').read_text());selected=lexical['selected']
    selected_version=lexical['methods'][selected]['dataset']
    new=json.loads((OUT/selected/'candidates.json').read_text())
    dense=read(control/'semantic_candidates.tsv');old=read(control/'hybrid/rankings.tsv')
    queries,judgments,_=read_inputs()
    hybrid={q:rrf([[d for d,s in new[q]],[d for d,s in dense[q]]],k=60,top_k=200) for q in new}
    pools={'current_hybrid100':old,'new_lexical100':{q:r[:100] for q,r in new.items()},
           'new_hybrid100':{q:r[:100] for q,r in hybrid.items()},'new_lexical200':{q:r[:200] for q,r in new.items()}}
    metrics={};ceilings={}
    for name,rows in pools.items():
        _,means=library_metrics(judgments,{q:[d for d,s in r[:100]] for q,r in rows.items()})
        metrics[name]={n:means[k] for n,k in LABELS.items()}
        # Evaluation-only upper bound: these labels are never passed to the reranker.
        oracle={q:sorted([d for d,s in r],key=lambda d:(-judgments[q].get(d,0),d)) for q,r in rows.items()}
        _,means=library_metrics(judgments,{q:r[:100] for q,r in oracle.items()})
        ceilings[name]=means['nDCG@10']
    needed=sorted({d for rows in pools.values() for r in rows.values() for d,s in r})
    client=CorpusClient(timeout=60);papers={}
    try:
        with client.snapshot() as version:
            if identity(version)!=selected_version:raise ValueError('Database changed since lexical fitting')
            for start in range(0,len(needed),1000):
                for d in client.request('fetch',ids=needed[start:start+1000]):
                    papers[d['document_id']]={k:d[k] for k in ['title','text']}
    finally:client.close()
    payload=dict(queries={q['_id']:q['text'] for q in queries},pools=pools,papers=papers,dataset=selected_version)
    (OUT/'candidate_pools.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
    (OUT/'candidate_analysis.json').write_text(json.dumps(dict(selected_lexical=selected,base_metrics=metrics,
        oracle_ndcg_at10=ceilings,oracle_warning='Judgment-based candidate ceiling only, not an implemented model score'),indent=2)+'\n')
    print(json.dumps(dict(papers=len(papers),base_metrics=metrics,oracle_ndcg_at10=ceilings)),flush=True)


if __name__=='__main__':main()
