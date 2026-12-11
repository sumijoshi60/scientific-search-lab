"""Evaluate only the predeclared global weights using unchanged saved rankings."""
import csv
import hashlib
import json
from pathlib import Path

from evaluation_support import ROOT, read_inputs, library_metrics, LABELS, paired, clusters
from weighted_quality_fusion import weighted_rrf, PERCENTAGES

RUN = ROOT/'results/ndcg_improvement'
OUT = RUN/'fusion_weights_v1'


def read(path):
    result = {}
    for row in csv.DictReader(path.open(), delimiter='\t'):
        result.setdefault(row['query_id'], []).append((row['document_id'], float(row['score'])))
    return result


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Comparison already saved')
    protocol = json.loads((OUT/'protocol.json').read_text())
    if protocol['minilm_percentages'] != list(PERCENTAGES):
        raise ValueError('Declared protocol differs')
    for name, checksum in json.loads((OUT/'protected_before.json').read_text()).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != checksum:
            raise ValueError('Protected input changed: '+name)
    queries, judgments, _ = read_inputs()
    payload = json.loads((RUN/'candidate_pools.json').read_text())
    neural = read(RUN/'minilm_new_lexical100_mps/rankings.tsv')
    control = read(RUN/'fusion_new_lexical_minilm/rankings.tsv')
    control_per, control_means = library_metrics(judgments, {q:[d for d,_ in rows] for q,rows in control.items()})
    groups = clusters(queries, judgments)
    report = {}
    for percent in PERCENTAGES:
        folder = OUT/f'minilm_{percent}'
        folder.mkdir(exist_ok=False)
        rankings = {}
        with (folder/'rankings.tsv').open('w') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['query_id', 'document_id', 'rank', 'score'])
            for query in queries:
                q = query['_id']
                bm25_ids = [d for d,_ in payload['pools']['new_lexical100'][q]]
                rows = weighted_rrf(bm25_ids, [d for d,_ in neural[q]], percent)
                if percent == 50 and rows != control[q]:
                    raise ValueError('50/50 control IDs, order or scores changed')
                rankings[q] = [d for d,_ in rows]
                for i,(doc,score) in enumerate(rows, 1):
                    writer.writerow([q, doc, i, score])
        per, means = library_metrics(judgments, rankings)
        metrics = {label: means[key] for label,key in LABELS.items()}
        deltas = [per[q['_id']]['nDCG@10']-control_per[q['_id']]['nDCG@10'] for q in queries]
        result = dict(minilm_percent=percent, bm25_percent=100-percent, metrics=metrics,
                      delta_ndcg_vs_equal=metrics['nDCG@10']-control_means['nDCG@10'],
                      paired_exploratory=paired(deltas, groups), per_query=per)
        (folder/'evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
        report[str(percent)] = {k:v for k,v in result.items() if k!='per_query'}
        print(percent, metrics, result['paired_exploratory']['wins'], 'wins',
              result['paired_exploratory']['regressions'], 'regressions', flush=True)
    best = max(report, key=lambda key: report[key]['metrics']['nDCG@10'])
    result = dict(methods=report, selected_minilm_percent=int(best),
                  control_reproduced_exactly=True,
                  warning='All 50 topics reused for global comparison and winner selection. Exploratory, not independent confirmation; bootstrap is unadjusted for selection and topic dependence.')
    (OUT/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Best declared weight:', best, flush=True)


if __name__ == '__main__':
    main()
