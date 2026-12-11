"""Evaluate the three predeclared weights, preserving all existing saved runs."""
import csv
import hashlib
import json
from pathlib import Path

from evaluation_support import ROOT,read_inputs,library_metrics,LABELS,paired,clusters
from ettin_rank_fusion import PERCENTAGES
from weighted_quality_fusion import weighted_rrf

BASE = ROOT/'results/ndcg_improvement'
OUT = BASE/'ettin_fusion_v1'


def read(path):
    result = {}
    for row in csv.DictReader(path.open(),delimiter='\t'):
        result.setdefault(row['query_id'],[]).append((row['document_id'],float(row['score'])))
    return result


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Completed comparison already exists')
    protocol = json.loads((OUT/'protocol.json').read_text())
    if protocol['ettin_percentages']!=list(PERCENTAGES):
        raise ValueError('Protocol mismatch')
    for name,checksum in json.loads((OUT/'protected_before.json').read_text()).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=checksum:
            raise ValueError('Protected input changed: '+name)
    queries,judgments,_ = read_inputs()
    groups = clusters(queries,judgments)
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    source = read(BASE/'ettin32_full_v1/ettin/rankings.tsv')
    controls = {'ettin_alone':source,'best_minilm_fusion':read(BASE/'fusion_weights_v1/minilm_60/rankings.tsv')}
    control_per = {}
    control_metrics = {}
    for name,rows in controls.items():
        control_per[name],means = library_metrics(judgments,{q:[d for d,_ in r] for q,r in rows.items()})
        control_metrics[name] = {n:means[k] for n,k in LABELS.items()}
    methods = {}
    for percent in PERCENTAGES:
        folder = OUT/f'ettin_{percent}'
        folder.mkdir(exist_ok=False)
        runs = {}
        with (folder/'rankings.tsv').open('w') as stream:
            writer = csv.writer(stream,delimiter='\t')
            writer.writerow(['query_id','document_id','rank','score'])
            for query in queries:
                q = query['_id']
                rows = weighted_rrf([d for d,_ in payload['pools']['new_lexical100'][q]],
                                    [d for d,_ in source[q]],percent)
                runs[q] = [d for d,_ in rows]
                for rank,(d,score) in enumerate(rows,1):writer.writerow([q,d,rank,score])
        per,means = library_metrics(judgments,runs)
        result = dict(ettin_percent=percent,bm25_percent=100-percent,
            metrics={n:means[k] for n,k in LABELS.items()},
            versus={name:paired([per[q['_id']]['nDCG@10']-old[q['_id']]['nDCG@10']
                                for q in queries],groups) for name,old in control_per.items()})
        methods[str(percent)] = result
        (folder/'evaluation.json').write_text(json.dumps(dict(**result,per_query=per),indent=2)+'\n')
        print(percent,result['metrics'],flush=True)
    selected = int(max(methods,key=lambda key:methods[key]['metrics']['nDCG@10']))
    report = dict(controls=control_metrics,methods=methods,selected_ettin_percent=selected,
        warning='Observed winner selected on same50 reused topics; exploratory. Paired intervals unadjusted for selection and dependence.')
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Best declared fusion:',selected,flush=True)


if __name__=='__main__':
    main()
