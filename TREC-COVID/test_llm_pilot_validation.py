"""Validate untrusted model permutations offline; no API calls or secrets."""
import json
import unittest
from run_gemma_top20_pilot import validate_order


class RankingValidation(unittest.TestCase):
    def test_valid_permutation(self):
        ids = [f'D{i:03}' for i in range(20)]
        data = {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'ranking':ids[::-1]})}}]}
        self.assertEqual(validate_order(data,ids),ids[::-1])

    def test_missing_duplicate_unknown_and_truncated(self):
        ids = [f'D{i:03}' for i in range(20)]
        for bad in [ids[:-1],ids[:-1]+[ids[0]],ids[:-1]+['NEW'],ids+[ids[0]]]:
            data = {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'ranking':bad})}}]}
            with self.assertRaises(ValueError):validate_order(data,ids)
        data = {'choices':[{'finish_reason':'length','message':{'content':json.dumps({'ranking':ids})}}]}
        with self.assertRaises(ValueError):validate_order(data,ids)


if __name__=='__main__':
    unittest.main()
