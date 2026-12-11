import json
import random
import unittest
from haiku_top30_support import SYSTEM,TOP20_SYSTEM,labels_for,schema,validate,validated_order
from haiku_pilot_support import as_permutation_response


class Top30Checks(unittest.TestCase):
    def response(self,rank,stop='end_turn'):
        return as_permutation_response(dict(stop_reason=stop,content=[dict(type='text',text=json.dumps({'ranking':rank}))]))

    def test_only_count_and_additional_identifiers_change(self):
        self.assertEqual(SYSTEM,TOP20_SYSTEM.replace('Rank all20 supplied identifiers','Rank all30 supplied identifiers'))
        for q in range(1,51):
            first=[f'D{i:03}' for i in range(1,21)];random.Random(20261126+q).shuffle(first)
            labels=labels_for(q);self.assertEqual(labels[:20],first);self.assertEqual(len(set(labels)),30)
        s=schema(labels);self.assertNotIn('minItems',s['properties']['ranking'])
        with self.assertRaises(ValueError):schema(labels[:20])

    def test_missing_duplicate_unknown_and_truncation_rejected(self):
        ids=labels_for(1)
        for rank,stop in [(ids[:-1],'end_turn'),(ids[:-1]+[ids[0]],'end_turn'),(ids[:-1]+['unknown'],'end_turn'),(ids,'max_tokens')]:
            with self.assertRaises(ValueError):validate(self.response(rank,stop),ids)
        self.assertEqual(validate(self.response(ids[::-1]),ids),ids[::-1])

    def test_one_corrective_retry_then_success_or_full_fallback(self):
        ids=labels_for(1);calls=[]
        def send(messages,attempt):
            calls.append(attempt);return self.response(ids[:-1] if attempt==1 else ids[::-1])
        r=validated_order([],ids,send);self.assertTrue(r['valid']);self.assertTrue(r['retried']);self.assertEqual(calls,[1,2])
        r=validated_order([],ids,lambda *_:self.response(ids[:-1]))
        self.assertFalse(r['valid']);self.assertEqual(len(r['attempts']),2)


if __name__=='__main__':unittest.main()
