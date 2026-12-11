"""Verify candidate identity, pilot equivalence, short-input scores and coverage."""
import hashlib
import json
import math
from pathlib import Path

from run_ettin_context_full import ROOT,BASE,OUT,read


def main():
    if (OUT/'verification.json').exists():raise FileExistsError('Verification already saved')
    measurements = json.loads((OUT/'measurements.json').read_text())
    preflight = json.loads((OUT/'preflight.json').read_text())
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    scores = {name:{q:dict(rows) for q,rows in read(OUT/name/'rankings.tsv').items()}
              for name in measurements}
    baseline = scores['ettin512']
    checked = 0
    for name,queries in scores.items():
        if len(queries)!=50:raise ValueError('Missing queries')
        for q,values in queries.items():
            assert len(values)==100 and set(values)=={d for d,_ in payload['pools']['new_lexical100'][q]}
            assert all(math.isfinite(v) for v in values.values())
            checked += 1
    validation = {}
    for name in ['whole1024','passages512']:
        unchanged = []
        for q,p in preflight['queries'].items():
            for doc,info in p['papers'].items():
                if info['full_pair_tokens']<=512:
                    unchanged.append(abs(scores[name][q][doc]-baseline[q][doc]))
        assert len(unchanged)==5000-preflight['longer_than512']
        assert max(unchanged)<1e-3
        prior = json.loads((ROOT/f'resource_pilots/ettin_context/{name}.json').read_text())
        max_delta = 0.
        pilot_rank_changes = 0
        actual = read(OUT/name/'rankings.tsv')
        for row in prior['timings']:
            q = row['query_id']
            max_delta = max(max_delta,max(abs(v-scores[name][q][doc]) for doc,v in row['scores'].items()))
            pilot_rank_changes += [d for d,_ in actual[q]]!=row['ranking_ids']
        assert max_delta<1e-3
        validation[name] = dict(short_input_pairs_checked=len(unchanged),max_short_input_score_delta=max(unchanged),
            max_pilot_score_delta=max_delta,pilot_top100_order_changes=pilot_rank_changes)
    span_papers = 0
    total_pairs = 0
    for row in measurements['passages512']['timings']:
        q = row['query_id']
        total_pairs += row['trace']['pairs']
        for doc,spans in row['trace']['passage_spans'].items():
            cursor = 0
            text = payload['papers'][doc]['text']
            for span in spans:
                assert 0<=span['start']<=span['end']<=len(text)
                assert span['start']<=cursor
                cursor = max(cursor,span['end'])
            assert cursor==len(text)
            span_papers += 1
    assert total_pairs==preflight['total_passage_pairs'] and span_papers==5000
    for name in ['ettin512','ettin_fusion75']:
        assert measurements[name]['control_matches_saved']
        assert measurements[name]['max_control_score_delta']==0
    assert max(row['trace']['max_observed_padded_tokens'] for row in measurements['whole1024']['timings'])==1024
    assert max(row['trace']['max_observed_padded_tokens'] for row in measurements['passages512']['timings'])<=512
    protected = json.loads((OUT/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if not Path(f).exists() or hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    result = dict(live_rankings_checked=checked,unique_queries=50,score_rows_checked=20000,
        candidate_membership_and_finite_scores_verified=True,context_checks=validation,
        abstracts_with_complete_passage_coverage=span_papers,passage_pairs_scored=total_pairs,
        old_controls_ids_order_scores_exact=True,existing_files_checked=len(protected),
        changed_existing_files=changed,live_streamlit_and_saved_versions_preserved=True)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
