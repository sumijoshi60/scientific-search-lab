"""Read-only diagnosis of saved rankings; no retrieval or model changes."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results/ndcg_improvement'
OUT = RUN / 'error_inspection'


def ranking(path):
    result = {}
    for row in csv.DictReader(path.open(), delimiter='\t'):
        result.setdefault(row['query_id'], []).append(row['document_id'])
    return result


def dcg(ids, grades):
    return math.fsum(grades.get(doc, 0) / math.log2(i + 2)
                     for i, doc in enumerate(ids[:10]))


def main():
    OUT.mkdir(exist_ok=True)
    payload = json.loads((RUN / 'candidate_pools.json').read_text())
    qrels = {q: {} for q in payload['queries']}
    for row in csv.DictReader((ROOT / 'data/raw/qrels/test.tsv').open(), delimiter='\t'):
        if int(row['score']) >= 0:
            qrels[row['query-id']][row['corpus-id']] = int(row['score'])
    runs = {
        'lexical': ranking(RUN / 'positive_multifield/rankings.tsv'),
        'minilm': ranking(RUN / 'minilm_new_lexical100_mps/rankings.tsv'),
        'fusion': ranking(RUN / 'fusion_new_lexical_minilm/rankings.tsv'),
        'previous': ranking(ROOT / 'results/tinybert_rerank/reranked/rankings.tsv'),
    }
    summaries = {}
    for q in payload['queries']:
        grades = qrels[q]
        pool = [d for d, _ in payload['pools']['new_lexical100'][q]]
        assert set(pool) == set(runs['minilm'][q]) == set(runs['fusion'][q])
        ideal_ids = sorted(grades, key=lambda d: (-grades[d], d))
        ideal = dcg(ideal_ids, grades)
        oracle = sorted(pool, key=lambda d: (-grades.get(d, 0), d))
        metrics = {name: dcg(rr[q], grades) / ideal for name, rr in runs.items()}
        ceiling = dcg(oracle, grades) / ideal
        summaries[q] = dict(
            query=payload['queries'][q], ndcg=metrics, candidate_ceiling=ceiling,
            candidate_missing_gap=1-ceiling, ordering_gap=ceiling-metrics['fusion'],
            delta_vs_previous=metrics['fusion']-metrics['previous'],
            grade2_in_corpus=sum(g == 2 for g in grades.values()),
            grade2_in_candidates=sum(grades.get(d, 0) == 2 for d in pool),
            grade2_at10=sum(grades.get(d, 0) == 2 for d in runs['fusion'][q][:10]),
            top10_grades=[grades.get(d, 'unjudged') for d in runs['fusion'][q][:10]],
        )
    weakest = sorted(summaries, key=lambda q: summaries[q]['ndcg']['fusion'])[:8]
    regressions = sorted(summaries, key=lambda q: summaries[q]['delta_vs_previous'])[:5]
    selected = list(dict.fromkeys(weakest + regressions))
    details = {}
    for q in selected:
        pool = [d for d, _ in payload['pools']['new_lexical100'][q]]
        ranks = {name: {d: i+1 for i, d in enumerate(rr[q])}
                 for name, rr in runs.items()}
        # All 100 candidates plus old top ten expose missing/reordered examples.
        ids = list(dict.fromkeys(runs['fusion'][q] + runs['previous'][q][:10]))
        details[q] = [dict(paper_id=d, judgment=qrels[q].get(d, 'unjudged'),
                           title=payload['papers'].get(d, {}).get('title'),
                           text=payload['papers'].get(d, {}).get('text'),
                           in_candidates=d in pool,
                           ranks={name: rr.get(d) for name, rr in ranks.items()})
                      for d in ids]
    summary = dict(
        scope='Post-hoc diagnosis only; qrels never used to modify search',
        weakest_queries=weakest, biggest_regressions=regressions,
        selected_queries=selected, queries=summaries,
        aggregate=dict(
            queries=len(summaries),
            actual_ndcg=math.fsum(s['ndcg']['fusion'] for s in summaries.values())/50,
            candidate_ceiling=math.fsum(s['candidate_ceiling'] for s in summaries.values())/50,
            candidate_missing_gap=math.fsum(s['candidate_missing_gap'] for s in summaries.values())/50,
            ordering_gap=math.fsum(s['ordering_gap'] for s in summaries.values())/50,
            queries_with_perfect_candidate_ceiling=sum(s['candidate_ceiling'] > 1-1e-12 for s in summaries.values()),
        ),
        diagnostic_note='Ceilings use qrels and are NOT achievable model measurements. Gap decomposition is relative to the supplied judgments.',
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (OUT / 'selected_papers.json').write_text(json.dumps(details, indent=2)+'\n')
    sources = [ROOT/'quality_cross_encoder.py', ROOT/'quality_lexical.py', ROOT/'fuse_quality_ranks.py',
               RUN/'evaluation.json', RUN/'candidate_pools.json']
    sources += [RUN/n/'rankings.tsv' for n in ['positive_multifield', 'minilm_new_lexical100_mps', 'fusion_new_lexical_minilm']]
    (OUT/'inputs_sha256.json').write_text(json.dumps({str(f.relative_to(ROOT.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}, indent=2)+'\n')
    print(json.dumps(summary['aggregate'], indent=2))
    for q in selected:
        s = summaries[q]
        print(q, s['query'], {k: round(v, 3) for k, v in s['ndcg'].items()}, 'ceiling', round(s['candidate_ceiling'], 3))


if __name__ == '__main__':
    main()
