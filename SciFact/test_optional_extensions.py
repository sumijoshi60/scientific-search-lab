import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent/'TREC-COVID'))
from semantic_core import rrf,dense_rank
from tinybert_reranker import rank_from_scores


class ExtensionChecks(unittest.TestCase):
    def test_fusion_uses_ranks_and_keeps_distinct_paper_ids(self):
        rows=rrf([['A','B'],['B','C']],k=60,top_k=100)
        self.assertEqual([d for d,_ in rows],['B','A','C'])
        self.assertAlmostEqual(rows[0][1],1/62+1/61)

    def test_reranking_keeps_negative_candidates_and_original_positions(self):
        docs=[dict(_id=d,rank=i,title=d,text='') for i,d in enumerate(['B','A','C'],1)]
        rows=rank_from_scores(docs,[-2,-2,0])
        self.assertEqual([r['document_id'] for r in rows],['C','A','B'])
        self.assertEqual({r['document_id'] for r in rows},set('ABC'))
        self.assertEqual([r['hybrid_rank'] for r in rows],[3,2,1])

    def test_dense_row_order_and_ties(self):
        rows=dense_rank(np.array([[1,0],[0,1],[1,0]],dtype=np.float32),np.array([1,0],dtype=np.float32),['B','C','A'],3)
        self.assertEqual(rows,[('A',1.),('B',1.),('C',0.)])


if __name__=='__main__':unittest.main()
