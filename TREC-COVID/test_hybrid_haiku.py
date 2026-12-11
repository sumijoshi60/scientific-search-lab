import json
import unittest
from hybrid_haiku_support import Budget,CAP,usage_cost,validated_order,schema


class HybridHaikuChecks(unittest.TestCase):
    def test_budget_and_short_prompt_tier(self):
        b=Budget()
        for _ in range(10):b.authorize(60000)
        self.assertLessEqual(b.reserved,CAP)
        with self.assertRaises(ValueError):b.authorize(60000)
        with self.assertRaises(ValueError):Budget().authorize(80001)
        with self.assertRaises(ValueError):usage_cost({'input_tokens':95001,'output_tokens':500})

    def test_exact100_retry_and_fallback(self):
        ids=[f'D{i:03}' for i in range(100)]
        def send(messages,attempt):
            order=ids[:-1]+[ids[0]] if attempt==1 else ids[::-1]
            return dict(stop_reason='end_turn',content=[dict(type='text',text=json.dumps({'ranking':order}))])
        result=validated_order([],ids,send)
        self.assertTrue(result['valid']);self.assertTrue(result['retried']);self.assertEqual(result['ranking'],ids[::-1])
        result=validated_order([],ids,lambda *_:dict(stop_reason='max_tokens',content=[]))
        self.assertFalse(result['valid']);self.assertEqual(len(result['attempts']),2)
        with self.assertRaises(ValueError):schema(ids[:20])


if __name__=='__main__':unittest.main()
