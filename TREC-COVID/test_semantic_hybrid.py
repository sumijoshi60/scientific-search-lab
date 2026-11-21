import unittest

import numpy as np

from semantic_core import dense_rank, rrf


class SemanticHybridChecks(unittest.TestCase):
    def test_cosine_order_ties_empty_rows_and_negative_scores(self):
        matrix = np.array([[1,0],[0,1],[1,0],[0,0],[-1,0]],dtype=np.float32)
        self.assertEqual(dense_rank(matrix,np.array([1,0],dtype=np.float32),["B","C","A","D","E"],5),
                         [("A",1.0),("B",1.0),("C",0.0),("E",-1.0)])
        self.assertEqual(dense_rank(matrix,np.zeros(2,dtype=np.float32),list("ABCDE")),[])

    def test_hand_computed_rrf_missing_component_and_ties(self):
        rows = rrf([["A","B"],["B","C"]],k=60)
        self.assertEqual([d for d,_ in rows],["B","A","C"])
        self.assertAlmostEqual(rows[0][1],1/62+1/61)
        self.assertAlmostEqual(rows[2][1],1/62)
        self.assertEqual(rrf([[],["B","A"]],k=0),[("B",1.0),("A",.5)])
        self.assertEqual(rrf([["B"],["A"]]),[("A",1/61),("B",1/61)])
        with self.assertRaises(ValueError): rrf([["A","A"]])


if __name__ == "__main__":
    unittest.main()
