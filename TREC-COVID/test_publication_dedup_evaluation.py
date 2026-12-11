"""Meaningful publication credit, conflicting-label and unknown-pool fixtures."""
import copy
import unittest

from evaluate_publication_dedup import collapse_ranking, publication_labels, evaluate_queries


class PublicationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.groups={'a':'A','a-copy':'A','b':'B','c':'C','new':'N'}
        self.group_for=self.groups.__getitem__

    def test_duplicate_gets_one_publication_position(self):
        result=collapse_ranking(['a','a-copy','b'],self.group_for)
        self.assertEqual(result['ranking'],['A','B'])
        self.assertEqual(result['duplicate_slots_in_raw_top10'],1)

    def test_conflicts_remain_unknown_without_optimistic_max(self):
        labels,conflicts,_=publication_labels([
            {'paper_id':'a','grade':0},{'paper_id':'a-copy','grade':2}],self.group_for)
        self.assertIsNone(labels['A'])
        self.assertEqual(len(conflicts),1)

    def test_agreeing_known_alias_can_supply_ungraded_copy(self):
        labels,conflicts,propagated=publication_labels([
            {'paper_id':'a','grade':1},{'paper_id':'a-copy','grade':None}],self.group_for)
        self.assertEqual(labels['A'],1)
        self.assertFalse(conflicts)
        self.assertEqual(len(propagated),1)

    def fixture(self):
        rows=[dict(query_id='Q',query='example',reference_rankings={'haiku':['a','a-copy','b']},
                   deduplicated_rankings={'haiku':['a','new','b']})]
        labels=[dict(query_id='Q',paper_id='a',grade=2),dict(query_id='Q',paper_id='a-copy',grade=2),
                dict(query_id='Q',paper_id='b',grade=0)]
        return rows,labels

    def test_shared_new_unknown_pool_and_inputs_immutable(self):
        rows,labels=self.fixture();before=copy.deepcopy((rows,labels))
        result=evaluate_queries(rows,labels,self.group_for)
        self.assertEqual((rows,labels),before)
        self.assertEqual(result['queries'][0]['returned_groups_added_as_unknown'],['N'])
        self.assertEqual(result['queries'][0]['pool_unknown'],1)
        self.assertTrue(result['stages']['haiku']['paired_delta']['available'])

    def test_new_duplicates_rejected(self):
        rows,labels=self.fixture();rows[0]['deduplicated_rankings']['haiku']=['a','a-copy','b']
        with self.assertRaisesRegex(ValueError,'still repeats publications'):
            evaluate_queries(rows,labels,self.group_for)

    def test_exact_pair_guard_does_not_fake_delta(self):
        rows,labels=self.fixture()
        result=evaluate_queries(rows,labels,self.group_for,max_unknown_union=0)
        self.assertFalse(result['stages']['haiku']['paired_delta']['available'])
        self.assertEqual(result['stages']['haiku']['paired_delta']['unavailable_query_ids'],['Q'])

    def test_equal_unique_order_has_zero_paired_delta(self):
        rows,labels=self.fixture();rows[0]['deduplicated_rankings']['haiku']=['a','b']
        result=evaluate_queries(rows,labels,self.group_for)
        pair=result['stages']['haiku']['paired_delta']
        self.assertEqual(pair['ndcg_min'],0)
        self.assertEqual(pair['ndcg_max'],0)


if __name__=='__main__':unittest.main()
