import unittest

from tinybert_reranker import rank_from_scores


class RerankerChecks(unittest.TestCase):
    def test_negative_logits_ties_and_candidate_conservation(self):
        docs=[dict(_id=d,title=d,text='',rank=i) for i,d in enumerate(['B','A','C'],1)]
        rows=rank_from_scores(docs,[-2.,-2.,0.])
        self.assertEqual([r['document_id'] for r in rows],['C','A','B'])
        self.assertEqual([r['score'] for r in rows],[0.,-2.,-2.])
        self.assertEqual({r['document_id'] for r in rows},{d['_id'] for d in docs})
        self.assertEqual([r['hybrid_rank'] for r in rows],[3,2,1])
        self.assertEqual([d['_id'] for d in docs],['B','A','C'])

    def test_missing_duplicate_and_invalid_scores_rejected(self):
        doc=dict(document_id='A',title=None,text=None)
        self.assertEqual(rank_from_scores([doc],[-1])[0]['title'],'')
        self.assertEqual(rank_from_scores([],[]),[])
        for docs,scores in [([doc],[]),([doc],[float('nan')]),([doc],[float('inf')]),
                            ([doc,doc],[1,2]),([{}],[1])]:
            with self.assertRaises(ValueError): rank_from_scores(docs,scores)


if __name__=='__main__':unittest.main()
