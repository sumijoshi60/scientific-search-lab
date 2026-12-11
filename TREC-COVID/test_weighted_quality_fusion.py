"""Check weighted rank arithmetic, candidate protection and live provenance."""
import unittest
from weighted_quality_fusion import weighted_rrf, apply_weight


class WeightedFusionChecks(unittest.TestCase):
    def test_equal_tie_and_minilm_influence(self):
        bm25 = ['a', 'b']
        neural = ['b', 'a']
        equal = weighted_rrf(bm25, neural, 50)
        self.assertEqual([doc for doc,_ in equal], ['a', 'b'])
        self.assertEqual(equal[0][1], 1/61+1/62)
        stronger = weighted_rrf(bm25, neural, 75)
        self.assertEqual(stronger[0][0], 'b')
        self.assertEqual(stronger[0][1], .5/62+1.5/61)

    def test_invalid_candidates_and_parameters(self):
        for first,second in [(['a'], ['b']), (['a','a'], ['a'])]:
            with self.assertRaises(ValueError):
                weighted_rrf(first, second)
        with self.assertRaises(ValueError):
            weighted_rrf(['a'], ['a'], 101)

    def test_live_provenance_and_input_unchanged(self):
        source = dict(query='example', candidates=2, results=[
            dict(document_id='b', rank=1, hybrid_rank=2, score=7),
            dict(document_id='a', rank=2, hybrid_rank=1, score=2)])
        result = apply_weight(source, 75, 1)
        self.assertEqual(result['ranking_ids'], ['b','a'])
        self.assertEqual(len(result['results']), 1)
        self.assertEqual(result['results'][0]['minilm_score'], 7)
        self.assertEqual(source['results'][0]['score'], 7)
        with self.assertRaises(ValueError):
            apply_weight(dict(query='bad', candidates=2, results=source['results'][:1]))


if __name__ == '__main__':
    unittest.main()
