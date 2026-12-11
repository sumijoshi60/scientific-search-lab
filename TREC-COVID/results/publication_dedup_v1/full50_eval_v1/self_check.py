"""Small in-memory checks for full-run scope and evidence-refinement guards."""
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest

import evaluate_full50 as f


def fixture():
    questions={r['query_id']:r['text'] for r in f.read(f.ROOT/'results/new_questions_stage_eval_v1/protocol.json')['questions']}
    rows=[]
    for qid in f.IDS:
        ranking=[f'p{i}'for i in range(100)]
        rows.append(dict(query_id=qid,query=questions[qid],
            reference_rankings={s:list(ranking)for s in f.STAGES},
            deduplicated_rankings={s:list(ranking)for s in f.STAGES},
            reference_measurements=dict(request_latency_seconds=1.,api_generations=1,api_cost_usd='0.001',retried=False,fallback=False),
            deduplicated_measurements=dict(request_latency_seconds=1.,api_generations=1,api_cost_usd='0.001',retried=False,fallback=False)))
    return rows


class Full50Guards(unittest.TestCase):
    def test_complete_scope_and_frozen_questions(self):
        rows=fixture();f.validate_run(dict(queries=rows))
        with self.assertRaises(ValueError):f.validate_run(dict(queries=rows[:-1]))
        changed=deepcopy(rows);changed[0]['query']='Reworded question'
        with self.assertRaises(ValueError):f.validate_run(dict(queries=changed))

    def test_candidate_identity_tail_and_measurement_coverage(self):
        rows=fixture();rows[0]['deduplicated_rankings']['haiku'][21:23]=reversed(rows[0]['deduplicated_rankings']['haiku'][21:23])
        with self.assertRaises(ValueError):f.validate_run(dict(queries=rows))
        rows=fixture();rows[0]['reference_measurements'].pop('fallback')
        with self.assertRaises(ValueError):f.validate_run(dict(queries=rows))

    def test_existing_known_dictionary_is_immutable(self):
        before=[dict(query_id='DRAFT-01',paper_id='p0',grade=2,rationale='Frozen'),
                dict(query_id='DRAFT-01',paper_id='p1',grade=None)]
        after=deepcopy(before);after[1].update(grade=1,rationale='New evidence')
        self.assertEqual(f.label_extension(before,after)['previous_unknown_pairs_resolved'],1)
        after[0]['rationale']='Metadata edit to known label'
        with self.assertRaises(ValueError):f.label_extension(before,after)

    def test_pool_refinement_and_new_conflict_guard(self):
        rows=fixture();before=[dict(query_id=q,paper_id='p0',grade=2)for q in f.IDS]
        after=deepcopy(before)+[dict(query_id='DRAFT-01',paper_id='p1',grade=1)]
        f.check_refinement(rows,before,after,lambda d:d)
        unrelated=after+[dict(query_id='DRAFT-01',paper_id='not_returned',grade=2)]
        with self.assertRaises(ValueError):f.check_refinement(rows,before,unrelated,lambda d:d)
        conflict=deepcopy(before)+[dict(query_id='DRAFT-01',paper_id='p1',grade=0)]
        with self.assertRaises(ValueError):f.check_refinement(rows,before,conflict,lambda d:'same'if d in {'p0','p1'}else d)

    def test_latency_quantile_and_missing_cost_is_unknown(self):
        rows=fixture()
        for i,row in enumerate(rows):row['reference_measurements']['request_latency_seconds']=float(i)
        rows[0]['deduplicated_measurements']['api_cost_usd']=None
        summary=f.measurements(rows)
        self.assertAlmostEqual(summary['reference']['request_latency_seconds']['p95'],46.55)
        self.assertEqual(summary['deduplicated']['api_cost_usd']['unknown_query_ids'],['DRAFT-01'])
        self.assertFalse(summary['deduplicated']['api_cost_usd']['all_queries_have_known_cost'])

    def test_decisions_never_select_midpoint(self):
        base=dict(queries=[])
        for i in range(50):
            delta=dict(available=True,ndcg_min=-.1,ndcg_max=.8,mrr_min=0.,mrr_max=0.)
            base['queries'].append(dict(query_id=f.IDS[i],stages={s:dict(paired_delta=dict(delta))for s in f.STAGES}))
        decisions=f.decisions(base)
        self.assertEqual(decisions['haiku']['ndcg']['counts'],{'uncertain':50})
        self.assertEqual(decisions['haiku']['mrr']['counts'],{'definite_tie':50})

    def test_secondary_duplicate_gain_zero_at_original_position(self):
        row=dict(query_id='Q',reference_rankings={s:['a','alias','b']for s in f.STAGES},
                 deduplicated_rankings={s:['a','b','zero']for s in f.STAGES})
        group=lambda d:'same'if d in {'a','alias'}else d
        pool={'Q':{'same':0,'b':2,'zero':0}}
        result=f.actual_display_metrics([row],pool,group)
        self.assertAlmostEqual(result['stages']['haiku']['reference']['mrr_min'],1/3)
        self.assertAlmostEqual(result['stages']['haiku']['deduplicated']['mrr_min'],1/2)
        self.assertAlmostEqual(result['stages']['haiku']['reference']['ndcg_min'],.5)
        self.assertFalse(result['synthetic_zero_slots_written_to_qrels'])


if __name__=='__main__':
    output=io.StringIO();result=unittest.TextTestRunner(stream=output).run(unittest.defaultTestLoader.loadTestsFromTestCase(Full50Guards))
    print(output.getvalue())
    if not result.wasSuccessful():raise SystemExit(1)
