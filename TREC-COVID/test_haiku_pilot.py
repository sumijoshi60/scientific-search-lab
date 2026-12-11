"""Offline cost and output checks; no generation or credentials used."""
from decimal import Decimal
import json
import unittest

from haiku_pilot_support import PilotBudget,usage_cost,schema,as_permutation_response
from llm_consensus import validated_order


class HaikuPilotChecks(unittest.TestCase):
    def test_budget_reserves_output_and_retry_calls_before_spending(self):
        b=PilotBudget()
        for _ in range(10):b.authorize(8000)
        self.assertLessEqual(b.reserved,Decimal('.10'))
        with self.assertRaises(ValueError):b.authorize(8000)
        with self.assertRaises(ValueError):PilotBudget('.001').authorize(8000)
        with self.assertRaises(ValueError):PilotBudget().authorize(40001)
        self.assertEqual(usage_cost({'input_tokens':10000,'output_tokens':200}),Decimal('.0011'))
        with self.assertRaises(ValueError):usage_cost({'input_tokens':50001,'output_tokens':200})
        with self.assertRaises(ValueError):usage_cost({'input_tokens':1000,'output_tokens':100,'cache_read_input_tokens':1})

    def test_claude_response_retry_and_permutation_guard(self):
        ids=[f'D{i:03}' for i in range(20)];calls=[]
        def send(messages,attempt):
            calls.append(attempt);rank=ids[:-1]+[ids[0]] if attempt==1 else ids[::-1]
            raw={'stop_reason':'end_turn','content':[{'type':'text','text':json.dumps({'ranking':rank})}]}
            return as_permutation_response(raw)
        r=validated_order([],ids,send)
        self.assertTrue(r['valid']);self.assertTrue(r['retried']);self.assertEqual(calls,[1,2])
        r=validated_order([],ids,lambda *_:as_permutation_response({'stop_reason':'max_tokens','content':[]}))
        self.assertFalse(r['valid']);self.assertEqual(len(r['attempts']),2)
        s=schema(ids)
        self.assertNotIn('minItems',s['properties']['ranking'])
        self.assertFalse(s['additionalProperties'])


if __name__=='__main__':unittest.main()
