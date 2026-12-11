"""Offline failure injection verifies retry limits, fallback and fusion arithmetic."""
from fractions import Fraction
import json
from pathlib import Path
import unittest

from llm_consensus import validate,validated_order,fuse_pair,response_format


def response(ids):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'ranking':ids})}}]}


class ConsensusChecks(unittest.TestCase):
    def setUp(self):
        self.ids = [f'D{i:03}' for i in range(1,21)]
        self.original = self.ids+[f'T{i}' for i in range(80)]

    def test_valid_first_response_has_no_retry(self):
        calls = []
        def send(messages,attempt):
            calls.append(attempt)
            return response(self.ids[::-1])
        result = validated_order([{'role':'user','content':'Original papers'}],self.ids,send)
        self.assertEqual(calls,[1]);self.assertTrue(result['valid']);self.assertFalse(result['retried'])

    def test_real_prior_duplicate_gets_one_corrective_retry(self):
        prior = Path(__file__).parent/'resource_pilots/llm_nemotron_top20_v1/responses/12_reversed.json'
        invalid = json.loads(prior.read_text())
        calls = []
        def send(messages,attempt):
            calls.append((attempt,messages))
            return invalid if attempt==1 else response(self.ids)
        result = validated_order([{'role':'user','content':'Original papers'}],self.ids,send)
        self.assertEqual(len(calls),2);self.assertTrue(result['valid']);self.assertTrue(result['retried'])
        self.assertEqual(calls[1][1][-1]['role'],'user')
        self.assertIn('exactly once',calls[1][1][-1]['content'])

    def test_persistent_failure_falls_back_whole_query_without_partial_fusion(self):
        calls = []
        def send(messages,attempt):
            calls.append(attempt)
            return response(self.ids[:-1]+[self.ids[0]])
        failed = validated_order([],self.ids,send)
        self.assertEqual(calls,[1,2]);self.assertFalse(failed['valid'])
        valid = {'valid':True,'ranking':self.ids[::-1]}
        result = fuse_pair(valid,failed,self.original)
        self.assertTrue(result['fallback']);self.assertEqual(result['ranking'],self.original)
        self.assertIsNot(result['ranking'],self.original)

    def test_fusion_symmetry_tail_and_independent_arithmetic(self):
        a,b=self.ids,self.ids[7:]+self.ids[:7]
        result=fuse_pair({'valid':True,'ranking':a},{'valid':True,'ranking':b},self.original)
        self.assertEqual(result,fuse_pair({'valid':True,'ranking':b},{'valid':True,'ranking':a},self.original))
        expected={d:float(Fraction(1,2)/(61+a.index(d))+Fraction(1,2)/(61+b.index(d))) for d in a}
        for d,v in expected.items():self.assertAlmostEqual(result['rrf_scores'][d],v,places=15)
        self.assertEqual(result['ranking'][20:],self.original[20:]);self.assertFalse(result['fallback'])
        #A rank tie is resolved by the original ranking, independent of input-list order.
        tied=fuse_pair({'valid':True,'ranking':a},{'valid':True,'ranking':a[::-1]},self.original)
        self.assertLess(tied['ranking'].index(a[0]),tied['ranking'].index(a[-1]))

    def test_schema_and_malformed_response_guard(self):
        fmt=response_format(self.ids)
        self.assertEqual(fmt['type'],'json_schema')
        self.assertEqual(fmt['json_schema']['schema']['properties']['ranking']['items']['enum'],self.ids)
        for data in [[],{},None,{'choices':3},{'choices':[{'finish_reason':'stop','message':7}]}]:
            with self.assertRaises(ValueError):validate(data,self.ids)
            result=validated_order([],self.ids,lambda *_:data)
            self.assertFalse(result['valid']);self.assertEqual(len(result['attempts']),2)


if __name__=='__main__':
    unittest.main()
